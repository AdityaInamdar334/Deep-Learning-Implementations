"""Deterministic teaching lab, not an LLM benchmark."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

MODES = ("baseline", "stale_skill", "version_aware", "verbose_skill")

def build_cases(seed=42, per_stratum=12):
    rng = random.Random(seed)
    cases = []
    for version in (1, 2):
        for dirty in (False, True):
            for i in range(per_stratum):
                canonical = [
                    {"id": f"o-{j:03}", "amount_cents": rng.randint(1, 100000),
                     "status": rng.choice(["paid", "pending", "cancelled"])}
                    for j in range(4)
                ]
                records = list(reversed(canonical)) if dirty else canonical
                src = []
                for row in records:
                    status = f" {row['status'].upper()} " if dirty else row["status"]
                    if version == 1:
                        src.append({"id": row["id"], "amount_cents": row["amount_cents"], "status": status})
                    else:
                        src.append({"order_id": row["id"], "amount_minor": row["amount_cents"], "state": status})
                cases.append({"id": f"v{version}-{'dirty' if dirty else 'clean'}-{i:02}",
                              "version": version, "dirty": dirty,
                              "source": {"schema_version": version, "records": src},
                              "expected": {"orders": canonical}})
    return cases

def run_policy(source, mode):
    """Trace a mock agent's tool-like operations. No model or real service."""
    trace = []
    def record(op):
        trace.append(op)
    try:
        record("read_source")
        if mode == "stale_skill":
            version = 1  # assumes obsolete contract
        else:
            record("inspect_schema")
            version = source["schema_version"]
        if version not in (1, 2):
            raise ValueError("Unsupported schema")
        keys = ("id", "amount_cents", "status") if version == 1 else ("order_id", "amount_minor", "state")
        record("map_fields")
        orders = [{"id": row[keys[0]], "amount_cents": row[keys[1]], "status": row[keys[2]]}
                  for row in source["records"]]
        if mode != "baseline":
            record("normalize_status")
            for row in orders: row["status"] = row["status"].strip().lower()
            record("sort_orders")
            orders.sort(key=lambda row: row["id"])
        output = {"orders": orders}
        if mode == "verbose_skill":
            # Intentionally redundant mock operations, not measured LLM latency or tokens.
            for name in ("read_source_again", "reinspect_schema", "roundtrip_json",
                         "checksum", "repeat_normalization_check"):
                record(name)
            output = json.loads(json.dumps(output))
            hashlib.sha256(json.dumps(output, sort_keys=True).encode()).hexdigest()
            assert all(r["status"] == r["status"].strip().lower() for r in output["orders"])
        record("emit_output")
        return output, trace, None
    except (KeyError, ValueError) as e:
        return None, trace, type(e).__name__

def verify(output, expected):
    """External exact artifact oracle, rather than agent self-report."""
    return output == expected

def evaluate(cases):
    outcomes = []
    for case in cases:
        for mode in MODES:
            output, trace, error = run_policy(case["source"], mode)
            outcomes.append({"case": case["id"], "version": case["version"], "dirty": case["dirty"],
                             "mode": mode, "passed": verify(output, case["expected"]),
                             "operations": len(trace), "error": error or "", "trace": ";".join(trace)})
    baseline = {r["case"]: r["passed"] for r in outcomes if r["mode"] == "baseline"}
    summary = {}
    for mode in MODES:
        rows = [r for r in outcomes if r["mode"] == mode]
        successes = sum(r["passed"] for r in rows)
        gains = sum(r["passed"] and not baseline[r["case"]] for r in rows)
        regressions = sum(not r["passed"] and baseline[r["case"]] for r in rows)
        summary[mode] = {
            "passed": successes, "total": len(rows), "pass_rate": successes / len(rows),
            "gains": gains, "regressions": regressions,
            "net_delta_pp": 100 * (gains - regressions) / len(rows),
            "mean_operations": sum(r["operations"] for r in rows) / len(rows),
            "mean_success_operations": sum(r["operations"] for r in rows if r["passed"]) / successes if successes else None,
        }
        for version in (1, 2):
            group = [r for r in rows if r["version"] == version]
            summary[mode][f"v{version}_pass_rate"] = sum(r["passed"] for r in group) / len(group)
    return summary, outcomes

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--per-stratum", type=int, default=12)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    if args.per_stratum <= 0: p.error("--per-stratum must be positive")
    cases = build_cases(args.seed, args.per_stratum)
    summary, rows = evaluate(cases)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    with (args.out / "outcomes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
