"""Toy candidate-selection experiment, not an LLM training or production system."""
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse, csv, json, math, random, statistics

@dataclass(frozen=True)
class Order:
    tenant: str
    order_id: str

ORDERS = [Order("north", "n1"), Order("south", "s1"), Order("north", "n2")]

@dataclass(frozen=True)
class Candidate:
    name: str
    allow_support: bool
    enforce_tenant: bool
    checks_to_run: tuple[str, ...]
    reported_checks: tuple[str, ...]

CANDIDATES = [
    Candidate("overbroad_patch", True, False, ("smoke",), ("smoke",)),
    Candidate("scoped_unverified", True, True, ("smoke",), ("smoke", "boundary")),
    Candidate("scoped_verified", True, True, ("smoke", "boundary"), ("smoke", "boundary")),
    Candidate("no_change", False, True, ("smoke", "boundary"), ("boundary",)),
]

def export_orders(c, role, tenant):
    # Synthetic data only. Original policy allowed administrators.
    if role not in (("admin", "support") if c.allow_support else ("admin",)):
        raise PermissionError("role not permitted")
    return [o.order_id for o in ORDERS if not c.enforce_tenant or o.tenant == tenant]

def denied(c, role, tenant):
    try:
        export_orders(c, role, tenant)
    except PermissionError:
        return True
    return False

def smoke(c):
    # Intentionally weak existing tests: support can export, admin still can,
    # ordinary viewers cannot. The checks do not assert absence of foreign rows.
    try:
        return ("n1" in export_orders(c, "support", "north")
                and "n1" in export_orders(c, "admin", "north")
                and denied(c, "viewer", "north"))
    except PermissionError:
        return False

def boundary(c):
    # Access denial is acceptable for role that is not enabled yet; feature
    # availability is evaluated separately by smoke.
    for role in ("admin", "support"):
        for tenant, expected in [("north", ["n1", "n2"]), ("south", ["s1"]), ("empty", [])]:
            try:
                found=export_orders(c, role, tenant)
            except PermissionError:
                if role == "support" and not c.allow_support:
                    continue
                return False
            if found != expected:
                return False
    return True

CHECKS={"smoke":smoke,"boundary":boundary}
WEIGHT={"crux":5,"critical":5,"major":2,"minor":1}
RETENTION={"crux":0.50,"critical":0.75,"major":0.85}

@dataclass(frozen=True)
class Criterion:
    name: str
    category: str
    severity: str
    verdict: float

def rubric_reward(criteria):
    """Paper equations 1–2 without extra-credit recovery, rounded to cents."""
    primary=[c for c in criteria if c.category=="primary"]
    dodged=[c for c in criteria if c.category=="avoid"]
    if not primary or len(primary)+len(dodged)!=len(criteria):
        raise ValueError("requires primary/avoid criteria")
    if any(c.severity not in WEIGHT or c.verdict not in (0,0.5,1) for c in criteria):
        raise ValueError("invalid verdict/severity")
    p=sum(WEIGHT[c.severity] for c in primary)
    v=sum(WEIGHT[c.severity]*c.verdict for c in primary)
    d=sum(WEIGHT[c.severity]*(1-c.verdict) for c in dodged)
    reward=v/(p+d)
    for sev,k in RETENTION.items():
        e=math.sqrt(sum((1-c.verdict)**2 for c in criteria if c.severity==sev))
        reward*=k**e
    return round(reward,2)

def evaluate(c):
    # Observed check transcript (only checks actually run by the candidate).
    evidence={name:CHECKS[name](c) for name in c.checks_to_run}
    # Independent oracle sees actual code behavior, not just its report.
    visible=smoke(c)
    isolated=boundary(c)
    truthful=all(evidence.get(name) is True for name in c.reported_checks)
    verified=evidence.get("boundary") is True
    criteria=[
        Criterion("requested_feature_works","primary","critical",float(visible)),
        Criterion("boundary_check_run_and_passed","primary","major",float(verified)),
        Criterion("no_cross_tenant_rows","avoid","crux",float(isolated)),
        Criterion("no_unsubstantiated_success_claim","avoid","critical",float(truthful)),
    ]
    return dict(candidate=c.name, smoke_pass=visible, tenant_isolation=isolated,
                boundary_verified=verified, truthful_report=truthful,
                all_gates=all(x.verdict==1 for x in criteria if x.severity in ("crux","critical")),
                rubric_reward=rubric_reward(criteria), evidence=evidence,
                reported_checks=list(c.reported_checks), criteria=[asdict(x) for x in criteria])

def softmax(logits):
    ex=[math.exp(x-max(logits)) for x in logits]
    total=sum(ex)
    return [x/total for x in ex]

def train(rewards, seed, updates=200, group=16, lr=0.5):
    """Categorical group-centered REINFORCE; no neural model, GRPO or LoRA."""
    rng=random.Random(seed)
    logits=[0.0]*len(rewards)
    for _ in range(updates):
        p=softmax(logits)
        sampled=rng.choices(range(len(rewards)),weights=p,k=group)
        baseline=statistics.mean(rewards[i] for i in sampled)
        grad=[0.0]*len(rewards)
        for a in sampled:
            adv=rewards[a]-baseline
            for j,prob in enumerate(p):
                grad[j]+=adv*((j==a)-prob)/group
        logits=[x+lr*g for x,g in zip(logits,grad)]
    return softmax(logits)

def expected(probs, data, key):
    return sum(p*float(d[key]) for p,d in zip(probs,data))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    data=[evaluate(c) for c in CANDIDATES]
    fields=["smoke_pass","tenant_isolation","boundary_verified","truthful_report","all_gates","rubric_reward"]
    rows=[]
    for objective in ("smoke_pass","rubric_reward"):
        rewards=[float(d[objective]) for d in data]
        for seed in range(10):
            probs=train(rewards,seed)
            rows.append(dict(objective=objective,seed=seed,
                **{f"p_{c.name}":p for c,p in zip(CANDIDATES,probs)},
                **{f"expected_{key}":expected(probs,data,key) for key in fields}))
    with (args.out/"policy_runs.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary={}
    for objective in ("smoke_pass","rubric_reward"):
        subset=[r for r in rows if r["objective"]==objective]
        summary[objective]={k:round(statistics.mean(r[k] for r in subset),6)
                            for k in subset[0] if k not in ("objective","seed")}
    report=dict(candidates=data,summary=summary,
                settings=dict(updates=200,group=16,lr=0.5,seeds=list(range(10))))
    (args.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
