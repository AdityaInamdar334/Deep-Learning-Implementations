"""Synthetic cost-aware agent controller; no API calls, no LLM or paper replication."""
from __future__ import annotations
import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean

STEPS = ("inspect", "transform", "verify")
DRAFT_COST = 3
RESPONSE = 2
FALLBACK_PER_STEP = 7
PRICE = 0.025
GAMMA = 0.5
MAX_DRAFTS = 6
MAX_REPAIRS = 3

def rng_for(*parts: object) -> random.Random:
    h = hashlib.blake2b(repr(parts).encode(), digest_size=8).digest()
    return random.Random(int.from_bytes(h, "big"))

@dataclass(frozen=True)
class Plan:
    id: tuple[int, int]
    estimated_costs: tuple[int, ...]
    scores: tuple[float, ...]
    predicts_goal: bool

    @property
    def forecast(self):
        return sum(self.estimated_costs)

    def value(self, priced: bool) -> float:
        return sum(GAMMA**i * s for i, s in enumerate(self.scores)) - (
            PRICE * self.forecast if priced else 0
        )

@dataclass
class Ledger:
    cap: int
    deliberation: int = 0
    execution: int = 0
    response: int = 0

    @property
    def remaining(self): return self.cap - self.deliberation - self.execution - self.response

    def charge(self, category: str, cost: int, reserve: int = RESPONSE) -> bool:
        if cost < 0 or category not in ("deliberation", "execution", "response"):
            raise ValueError("invalid charge")
        if cost + reserve > self.remaining:
            return False
        setattr(self, category, getattr(self, category) + cost)
        return True

@dataclass(frozen=True)
class Policy:
    name: str
    adaptive: bool
    priced: bool
    gated: bool
    breadth: int = 4

POLICIES = (
    Policy("fixed_4_repair_all", False, False, False),
    Policy("fixed_4_priced_gated", False, True, True),
    Policy("fixed_2_priced_gated", False, True, True, 2),
    Policy("adaptive_only", True, False, False),
    Policy("adaptive_priced", True, True, False),
    Policy("adaptive_priced_gated", True, True, True),
)

class World:
    """Draft outputs expose estimates. Execution alone reveals hidden outcomes."""
    def __init__(self, task: int, seed: int, noise: float):
        self.task, self.seed, self.noise = task, seed, noise
        self.difficulty = rng_for(seed, task, "difficulty").uniform(0, 1)

    def _tier(self, key):
        return rng_for(self.seed, self.task, key, "tier").choices(
            (0, 1, 2), weights=(0.38, 0.40, 0.22))[0]

    def _true_costs(self, key):
        stage, _ = key
        tier = self._tier(key)
        return tuple((4, 7, 11)[tier] + rng_for(self.seed, self.task, key, i, "cost").randint(0, 3)
                     for i in range(stage, 3))

    def draft(self, stage: int, index: int) -> Plan:
        key = (stage, index)
        tier = self._tier(key)
        r = rng_for(self.seed, self.task, key, "draft")
        # The planner's confidence is imperfect, never the actual result.
        confidence = max(.35, min(.99, .82 + tier*.085 - .27*self.difficulty + r.uniform(-.16, .16)))
        quotes = tuple(max(1, round(c * math.exp(r.gauss(-self.noise**2/2, self.noise))))
                       for c in self._true_costs(key))
        scores = tuple(min(1., (i+1)/3 * confidence + .06)
                       for i in range(stage, 3))
        predicts_goal = r.random() < min(.95, .32 + confidence*.72)
        return Plan(key, quotes, scores, predicts_goal)

    def quote_actual(self, p: Plan, stage: int) -> int:
        # At dispatch we know the exact synthetic tool quote, not its outcome.
        return self._true_costs(p.id)[stage - p.id[0]]

    def act(self, p: Plan, stage: int):
        tier = self._tier(p.id)
        r = rng_for(self.seed, self.task, p.id, stage, "execution")
        # Difficult tasks are less reliable. Expensive routes tend (not guarantee) to be safer.
        fail_probability = min(.48, max(.015, .055 + .25*self.difficulty - .075*tier))
        ok = r.random() >= fail_probability
        # Imperfect progress is observable; evaluator's final result is not available to policy.
        prediction = p.scores[stage - p.id[0]]
        drift = max(0, min(.65, r.gauss(.04 + .27*self.difficulty - .05*tier, .11)))
        observed = max(0., prediction - drift) if ok else max(0., (stage)/3*.8)
        return ok, observed

def can_expand(ledger, plans, stage, adaptive):
    complete = [p.forecast for p in plans]  # every proposal here has complete action list
    finish = min(complete) if complete else (3-stage)*FALLBACK_PER_STEP
    return ledger.remaining >= DRAFT_COST + RESPONSE + (finish if adaptive else 0)

def repair_requested(p, observed, failed, suffix_overbudget, gated):
    d = max(0., p - observed)
    if failed or suffix_overbudget:
        return True
    return d > 1e-9 and (not gated or (d >= .15 and d > PRICE*DRAFT_COST + .05))

def run(task, seed, budget, policy, noise=.2):
    world = World(task, seed, noise)
    ledger = Ledger(budget)
    counts = [0, 0, 0]
    drafts = repairs = stage = 0
    trace = []

    def get_plan(stage):
        nonlocal drafts
        plans = []
        width = MAX_DRAFTS if policy.adaptive else policy.breadth
        for _ in range(width):
            # First draft is admitted with a calibrated fallback reserve for adaptive controllers.
            if not can_expand(ledger, plans, stage, policy.adaptive):
                break
            assert ledger.charge("deliberation", DRAFT_COST)
            # A synthetic planning call produces two alternative paths.
            # This abstracts candidate multiplicity, rather than reproducing a graph solver.
            batch = [world.draft(stage, counts[stage]+i) for i in range(2)]
            counts[stage] += 2
            drafts += 1
            plans.extend(batch)
            trace.append(("draft", [p.id for p in batch], [p.forecast for p in batch],
                          [p.predicts_goal for p in batch], ledger.remaining))
            feasible = [x for x in plans if x.predicts_goal and x.forecast + RESPONSE <= ledger.remaining]
            if policy.adaptive and feasible:
                break
        feasible = [x for x in plans if x.predicts_goal and x.forecast + RESPONSE <= ledger.remaining]
        return max(feasible, key=lambda p: (p.value(policy.priced), -p.forecast), default=None)

    reason = "no_feasible_plan"
    plan = get_plan(stage)
    while plan is not None and stage < len(STEPS):
        price = world.quote_actual(plan, stage)
        if not ledger.charge("execution", price):
            reason = "unaffordable_dispatch"
            if repairs >= MAX_REPAIRS:
                break
            repairs += 1
            plan = get_plan(stage)
            continue
        pred = plan.scores[stage-plan.id[0]]
        ok, observed = world.act(plan, stage)
        trace.append(("act", STEPS[stage], plan.id, price, ok, round(observed,3), ledger.remaining))
        if ok:
            stage += 1
        if stage == len(STEPS):
            reason = "success"
            break
        suffix = sum(plan.estimated_costs[stage-plan.id[0]:])
        need_repair = repair_requested(pred, observed, not ok, suffix+RESPONSE>ledger.remaining, policy.gated)
        if need_repair:
            reason = "repair_unavailable"
            if repairs >= MAX_REPAIRS:
                if not ok or suffix+RESPONSE>ledger.remaining:
                    break
                continue
            repairs += 1
            replanned = get_plan(stage)
            if replanned is not None:
                plan = replanned
            # Preserve successful work; use the old suffix only if the last action
            # succeeded AND the suffix remains affordable after the repair attempt.
            elif not ok or suffix+RESPONSE>ledger.remaining:
                break
        elif not ok:
            reason = "action_failed"
            break
    assert ledger.charge("response", RESPONSE, reserve=0)
    assert ledger.remaining >= 0
    return dict(task=task, seed=seed, cap=budget, noise=noise, policy=policy.name,
                success=int(stage==3), stages_completed=stage, drafts=drafts, repairs=repairs,
                deliberation=ledger.deliberation, execution=ledger.execution,
                response=ledger.response, spent=budget-ledger.remaining,
                remaining=ledger.remaining, reason=reason, trace=trace)

def summarize(rows):
    result=[]
    for key in sorted({(r['cap'], r['noise'],r['policy']) for r in rows}):
        group=[r for r in rows if (r['cap'],r['noise'],r['policy'])==key]
        won=sum(r['success'] for r in group)
        result.append(dict(cap=key[0],noise=key[1],policy=key[2],n=len(group),
            success_pct=round(100*won/len(group),2),
            mean_spend=round(mean(r['spent'] for r in group),3),
            mean_deliberation=round(mean(r['deliberation'] for r in group),3),
            mean_execution=round(mean(r['execution'] for r in group),3),
            mean_drafts=round(mean(r['drafts'] for r in group),3),
            mean_repairs=round(mean(r['repairs'] for r in group),3),
            spend_per_success=round(sum(r['spent'] for r in group)/won,3) if won else None,
            cap_violations=sum(r['spent']>r['cap'] for r in group)))
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--caps',type=int,nargs='+',default=[30,45,65])
    parser.add_argument('--noise',type=float,nargs='+',default=[0,.35])
    parser.add_argument('--out',type=Path,default=Path('results'))
    args=parser.parse_args()
    if args.tasks<1 or any(x < RESPONSE for x in args.caps) or any(x<0 for x in args.noise):
        parser.error("positive tasks, caps >= response reserve, nonnegative noise required")
    rows=[run(task,args.seed,cap,policy,noise)
          for noise in args.noise for cap in args.caps for task in range(args.tasks) for policy in POLICIES]
    out=args.out; out.mkdir(parents=True,exist_ok=True)
    summary=summarize(rows)
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
    with (out/'runs.csv').open('w',newline='') as f:
        cols=[k for k in rows[0] if k!='trace']
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)
    example=[r for r in rows if r['task']==0 and r['cap']==args.caps[-1] and r['noise']==args.noise[0]]
    (out/'example_traces.json').write_text(json.dumps(example,indent=2))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
