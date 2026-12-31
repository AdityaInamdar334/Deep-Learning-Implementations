"""Toy harness evolution around an immutable, deterministic executor.
No LLM calls, no credentials, no model training.
"""
from dataclasses import dataclass
from pathlib import Path
from collections import defaultdict
import argparse,csv,json,random,hashlib,inspect

EDITS=("normalize_currency","deduplicate","filter_inactive")
DOMAINS=("billing","inventory","support")
BASE=frozenset()

@dataclass(frozen=True)
class Record:
    id: str
    raw: str
    active: bool

def make_tasks(seed, familiar=60, shifted=30):
    rng=random.Random(seed)
    tasks=[]
    for phase,n in (("familiar",familiar),("shifted",shifted)):
        for j in range(n):
            domain=DOMAINS[j%len(DOMAINS)]
            index=DOMAINS.index(domain)
            issue=EDITS[(index+(phase=="shifted"))%len(EDITS)]
            values=[rng.randint(10,50)*100+rng.randint(0,99) for _ in range(8)]
            rows=[Record(str(i),str(v),True) for i,v in enumerate(values)]
            expected=sum(values)
            if issue=="normalize_currency":
                # Raw normally stores integer cents. Here it contains formatted dollars.
                i=rng.randrange(8); v=values[i]
                rows[i]=Record(str(i),f"${v//100}.{v%100:02d}",True)
            elif issue=="deduplicate":
                rows.append(rows[rng.randrange(8)])
            else:
                i=rng.randrange(8); rows[i]=Record(str(i),str(values[i]),False)
                expected-=values[i]
            ids=frozenset(row.id for row in rows if row.active)
            order=list(EDITS); rng.shuffle(order)
            tasks.append((phase,domain,tuple(rows),expected,ids,tuple(order)))
    return tasks

def execute(rows,harness=BASE):
    """Frozen program. The harness controls optional, existing tool behaviors."""
    included=[]; errors=0; seen=set()
    for row in rows:
        if "filter_inactive" in harness and not row.active: continue
        if "deduplicate" in harness and row.id in seen: continue
        try:
            raw=row.raw
            if "normalize_currency" in harness and raw.startswith("$"):
                dollars,cents=raw[1:].split(".")
                amount=100*int(dollars)+int(cents)
            else: amount=int(raw)
        except ValueError:
            errors+=1; continue
        seen.add(row.id)
        included.append((row.id,amount,row.active))
    ids=[x[0] for x in included]
    trace={"normalize_currency":errors,
           "deduplicate":len(ids)-len(set(ids)),
           "filter_inactive":sum(not x[2] for x in included)}
    return {"total":sum(x[1] for x in included),"ids":ids,"trace":trace}

def proxy(output):
    # Uses visible behavior, not the hidden expected total.
    return sum(output["trace"].values())

def grade(output, expected, ids):
    return output["total"]==expected and frozenset(output["ids"])==ids and len(output["ids"])==len(ids)

def refine(rows,domain,order,policy,library):
    reference=execute(rows)
    if policy=="static": return reference,"none",False,1
    if policy=="trace_router":
        candidate=max(order,key=lambda e:reference["trace"][e])
    elif policy=="persistent" and domain in library:
        candidate=library[domain]
    else:
        candidate=order[0]
    proposal=frozenset((candidate,))
    probe=execute(rows,proposal)
    adopted=proxy(probe)<proxy(reference)
    successor=proposal if adopted else BASE
    result=execute(rows,successor)
    if policy=="persistent":
        if adopted: library[domain]=candidate
        elif library.get(domain)==candidate: library.pop(domain)
    return result,candidate,adopted,3

def trial(seed):
    tasks=make_tasks(seed)
    records=[]; states={}
    for policy in ("static","task_only","persistent","trace_router"):
        library={}
        for index,(phase,domain,rows,expected,ids,order) in enumerate(tasks):
            # Sealed grade is calculated strictly after refinement and state update.
            out,edit,adopted,calls=refine(rows,domain,order,policy,library)
            records.append(dict(seed=seed,policy=policy,task=index,phase=phase,domain=domain,
                                candidate=edit,adopted=adopted,proxy=proxy(out),
                                correct=grade(out,expected,ids),executions=calls))
        states[policy]=dict(library)
    return records,states

def summarize(records):
    groups=defaultdict(list)
    for row in records:
        groups[(row["policy"],row["phase"])].append(row)
        groups[(row["policy"],"all")].append(row)
    return {p:{phase:{"tasks":len(rows),"accuracy":sum(r["correct"] for r in rows)/len(rows),
                       "mean_executions":sum(r["executions"] for r in rows)/len(rows)}
               for (policy,phase),rows in groups.items() if policy==p}
            for p in dict.fromkeys(k[0] for k in groups)}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,default=30)
    parser.add_argument("--out",type=Path,default=Path("results"))
    args=parser.parse_args()
    if args.seeds<1:parser.error("positive seed count required")
    records=[];states={}
    for seed in range(args.seeds):
        rr,ss=trial(seed);records+=rr;states[str(seed)]=ss
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/"trials.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    report={"seeds":args.seeds,"tasks_per_seed":90,"executor_sha256":hashlib.sha256(inspect.getsource(execute).encode()).hexdigest(),"results":summarize(records)}
    (args.out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    (args.out/"final_states.json").write_text(json.dumps(states,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__":main()
