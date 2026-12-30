"""Evaluate known valid/invalid inputs across three local SQLite write designs."""
from architecture import Actor, Order, ScatteredWrites, OrderWriter, connect
import argparse
import ast
import csv
import inspect
import json
import sqlite3
import textwrap
from pathlib import Path

ROUTES = ("http", "batch_import", "retry")
ACTOR = Actor("tenant-a")
CASES = (
    ("valid", Order("tenant-a", 500, "USD"), True),
    ("wrong_tenant", Order("tenant-b", 500, "USD"), False),
    ("negative_amount", Order("tenant-a", -1, "USD"), False),
    ("over_limit", Order("tenant-a", 100_001, "USD"), False),
    ("bad_currency", Order("tenant-a", 500, "GBP"), False),
    ("boolean_amount", Order("tenant-a", True, "USD"), False),
)
DESIGNS = (
    ("scattered", ScatteredWrites, False),
    ("centralized", OrderWriter, False),
    ("centralized_with_constraints", OrderWriter, True),
)

def count_insert_sites(cls):
    root = ast.parse(textwrap.dedent(inspect.getsource(cls)))
    return sum(isinstance(n, ast.Constant) and isinstance(n.value, str)
               and n.value.startswith("INSERT INTO orders") for n in ast.walk(root))

def evaluate():
    rows = []
    summary = {}
    for name, cls, constraints in DESIGNS:
        for route in ROUTES:
            for case, order, expected in CASES:
                db = connect(constraints)
                writer = cls(db)
                error = ""
                try:
                    getattr(writer, route)(ACTOR, order)
                except (PermissionError, ValueError, sqlite3.IntegrityError) as e:
                    error = type(e).__name__
                stored = db.execute("SELECT tenant, amount_cents, currency FROM orders").fetchall()
                db.close()
                expected_rows = [(order.tenant, order.amount_cents, order.currency)] if expected else []
                passed = stored == expected_rows and (not error if expected else bool(error))
                rows.append(dict(design=name, route=route, case=case, expected_write=expected,
                                 persisted=bool(stored), passed=passed, error=error))
        sub = [r for r in rows if r["design"] == name]
        summary[name] = dict(cases=len(sub), passed=sum(r["passed"] for r in sub),
                             valid_cases=sum(r["expected_write"] for r in sub),
                             valid_written=sum(r["expected_write"] and r["persisted"] for r in sub),
                             invalid_cases=sum(not r["expected_write"] for r in sub),
                             invalid_persisted=sum(not r["expected_write"] and r["persisted"] for r in sub),
                             insert_sites=count_insert_sites(cls))
    return rows, summary

def storage_layer_checks():
    """Local fault injection: simulate a coding mistake bypassing the gateway.
    Storage constraints cannot enforce caller identity on their own.
    """
    rows = []
    for constraints in (False, True):
        for name, order, expected in CASES:
            db = connect(constraints)
            try:
                with db:
                    db.execute("INSERT INTO orders VALUES (?, ?, ?)",
                               (order.tenant, order.amount_cents, order.currency))
                stored = True
            except sqlite3.IntegrityError:
                stored = False
            db.close()
            rows.append(dict(db_constraints=constraints, case=name, persisted=stored))
    return rows

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    rows, summary = evaluate()
    layer = storage_layer_checks()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    (args.out/"storage_layer_checks.json").write_text(json.dumps(layer, indent=2)+"\n")
    with (args.out/"outcomes.csv").open("w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
