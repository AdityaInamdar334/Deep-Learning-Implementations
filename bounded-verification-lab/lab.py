"""Toy exhaustive input-domain validation of four integer reductions.

Not Alive2, not LLVM, and not an LLM experiment. Python integers do not overflow.
"""
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

@dataclass(frozen=True)
class Task:
    name: str
    term: Callable[[int], int]
    formula: Callable[[int], int]

TASKS = (
    Task("sum", lambda i:i, lambda n:n*(n+1)//2),
    Task("squares", lambda i:i*i, lambda n:n*(n+1)*(2*n+1)//6),
    Task("odd", lambda i:2*i-1, lambda n:n*n),
    Task("powers_of_two", lambda i:2**(i-1), lambda n:2**n-1),
)
CAPS = (1,2,4,8,16)
HORIZONS = (1,2,4,8,16,32)

@dataclass(frozen=True)
class Candidate:
    task: Task
    cap: int | None
    def label(self):
        return self.task.name + ("_exact" if self.cap is None else f"_cap{self.cap}")
    def run(self,n):
        if self.cap is None:
            return self.task.formula(n)
        return sum(self.task.term(i) for i in range(1, min(n,self.cap)+1))

def reference(task,n):
    return sum(task.term(i) for i in range(1,n+1))

def first_mismatch(candidate,horizon):
    for n in range(horizon+1):
        original=reference(candidate.task,n)
        rewritten=candidate.run(n)
        if original != rewritten:
            return (n,original,rewritten)
    return None

def candidates():
    return [Candidate(task,cap) for task in TASKS for cap in (None,*CAPS)]

def run():
    rows=[]; witness=[]
    for candidate in candidates():
        full=first_mismatch(candidate,32)
        witness.append(dict(candidate=candidate.label(),
            first_counterexample="" if full is None else full[0],
            source="" if full is None else full[1],
            candidate_output="" if full is None else full[2],
            valid_within_0_to_32=full is None))
    for horizon in HORIZONS:
        approved=[c for c in candidates() if first_mismatch(c,horizon) is None]
        false=[c for c in approved if first_mismatch(c,32) is not None]
        rows.append(dict(horizon=horizon,total=len(candidates()),accepted=len(approved),
                         incorrect_among_accepted=len(false),
                         valid_accepted=len(approved)-len(false),
                         incorrect_acceptance_pct=100*len(false)/len(approved) if approved else 0))
    return rows,witness

def write_csv(path,rows):
    with open(path,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",default="results")
    args=parser.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    rows,witness=run()
    write_csv(out/"summary.csv",rows)
    write_csv(out/"witnesses.csv",witness)
    for r in rows:
        print(f'B={r["horizon"]:2d}: {r["accepted"]:2d}/24 accepted; '
              f'{r["incorrect_among_accepted"]:2d} wrong within 0..32; '
              f'{r["incorrect_acceptance_pct"]:5.1f}% of approvals')

if __name__=="__main__": main()
