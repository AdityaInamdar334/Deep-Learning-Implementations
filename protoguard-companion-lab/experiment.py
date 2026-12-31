"""Exhaustive, CPU-only toy release-gate experiment, not ProtoGuard itself."""
from dataclasses import dataclass, field
from itertools import permutations, product
from pathlib import Path
import argparse
import csv
import json

REVIEWERS = ("quality", "security", "architecture", "documentation")
DECISIONS = ("DEPLOY", "REVISE", "HOLD")

def policy(verdicts):
    objections = sum(not v for v in verdicts)
    return "DEPLOY" if objections == 0 else "REVISE" if objections == 1 else "HOLD"

class Rejected(ValueError):
    pass

@dataclass
class ReleaseGate:
    round_id: int = 1
    votes: dict = field(default_factory=dict)
    decision: str | None = None

    def receive(self, reviewer, round_id, approval):
        if self.decision is not None:
            raise Rejected("Round already closed")
        if reviewer not in REVIEWERS:
            raise Rejected("Unknown reviewer")
        if round_id != self.round_id:
            raise Rejected("Wrong review round")
        if type(approval) is not bool:
            raise Rejected("Expected explicit boolean verdict")
        if reviewer in self.votes:
            raise Rejected("Duplicate reviewer")
        self.votes[reviewer] = approval

    @property
    def ready(self):
        return self.decision is None and set(self.votes) == set(REVIEWERS)

    def propose(self, sender, round_id, choice):
        # Validate BEFORE mutating committed state.
        if sender != "merger" or round_id != self.round_id:
            raise Rejected("Incorrect sender or review round")
        if not self.ready:
            raise Rejected("Round not ready")
        if choice not in DECISIONS or choice != policy(self.votes.values()):
            raise Rejected("Decision contradicts current-round votes")
        self.decision = choice
        return choice

    def new_round(self):
        if self.decision != "REVISE":
            raise Rejected("New round requires revision")
        self.round_id += 1
        self.votes.clear()
        self.decision = None

def run(out):
    out.mkdir(parents=True, exist_ok=True)
    rows=[]
    for values in product((False,True), repeat=len(REVIEWERS)):
        votes=dict(zip(REVIEWERS,values))
        expected=policy(values)
        for order in permutations(REVIEWERS):
            early=policy(votes[r] for r in order[:2])
            gate=ReleaseGate()
            blocked=0
            for reviewer in order:
                # Try to decide prematurely before each incoming verdict.
                try:
                    gate.propose("merger",1,policy(gate.votes.values()))
                except Rejected:
                    blocked+=1
                gate.receive(reviewer,1,votes[reviewer])
            correct=gate.propose("merger",1,policy(gate.votes.values()))
            rows.append({"verdicts":"".join("Y" if v else "N" for v in values),
                         "arrival_order":"|".join(order),"expected":expected,
                         "early_decision":early,"gated_decision":correct,
                         "early_correct":early==expected,"gated_correct":correct==expected,
                         "early_unsafe_deploy":early=="DEPLOY" and expected!="DEPLOY",
                         "gated_unsafe_deploy":correct=="DEPLOY" and expected!="DEPLOY",
                         "premature_attempts_blocked":blocked})
    with (out/"cases.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={"cases":len(rows),"verdict_assignments":16,"arrival_orders":24,
             "early_correct":sum(r["early_correct"] for r in rows),
             "gated_correct":sum(r["gated_correct"] for r in rows),
             "early_unsafe_deploy":sum(r["early_unsafe_deploy"] for r in rows),
             "gated_unsafe_deploy":sum(r["gated_unsafe_deploy"] for r in rows),
             "premature_attempts_blocked":sum(r["premature_attempts_blocked"] for r in rows)}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="results")
    run(Path(p.parse_args().out))
