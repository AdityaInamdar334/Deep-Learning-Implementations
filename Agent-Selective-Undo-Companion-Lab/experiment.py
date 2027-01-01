"""Hand-designed synthetic families with randomized numeric instances."""
import argparse, csv, json, random
from collections import defaultdict, Counter
from pathlib import Path
from undo import Op, Edit, state, record, decide, target

def fixed(kind, cell="", value=0):
    op = Op(kind, cell, value)
    return Edit((op,), (op,))

def example(family, rng):
    x = rng.randint(20, 100)
    d, k = rng.randint(3, 9), rng.randint(2, 8)
    a = state(A=x, B=3, C=0)
    first = fixed("add","A",d)
    assign = Op("set","A",x+d+k)
    inc = Op("add","A",k)
    options = (assign, inc)  # intentional fixed order, not an LLM ranking
    last = fixed("set","C",42)
    if family in ("relative","absolute","ambiguous","overwritten"):
        allowed = {"relative":(inc,), "absolute":(assign,),
                   "ambiguous":options, "overwritten":options}[family]
        if family == "overwritten":
            last = fixed("set","A",99)
        return a, [first, Edit(options,allowed), last]
    if family == "equivalent":
        first = fixed("add","B",d)
        assign = Op("set","A",x+k)
        return a, [first, Edit((assign,inc),(assign,inc)),last]
    if family == "undefined":
        a = state(A=x,C=0)
        first = fixed("set","B",x+d)
        copy = Op("copy","A","B")
        assign = Op("set","A",x+d)
        return a, [first,Edit((assign,copy),(copy,)),fixed("set","A",99)]
    if family == "silent_cap":
        a = state(A=x+d,B=3,C=0)
        first = fixed("set","A",x-1)
        cap = Op("cap","A",x)
        return a,[first,Edit((Op("identity"),cap),(cap,)),last]
    if family == "copy":
        copy = Op("copy","C","A")
        set_c = Op("set","C",x+d)
        return a,[first,Edit((set_c,copy),(copy,)),fixed("set","B",42)]
    raise ValueError(family)

FAMILIES=("relative","absolute","ambiguous","overwritten","equivalent",
          "undefined","silent_cap","copy")

def score(result, truth):
    if result is None: return "deferred"
    return "exact" if truth is not None and result == truth else "wrong"

def run(seed=42, per_family=25):
    rng=random.Random(seed)
    rows=[]
    for family in FAMILIES:
        for instance in range(per_family):
            initial,edits=example(family,rng)
            states, bare, _, _ = record(edits,initial,clarify=False)
            _, confirmed, questions, _ = record(edits,initial)
            _, missing, _, _ = record(edits,initial,clarify=False,omit=("copy",))
            truth=target(states,edits,0)
            strategies = [
                ("literal writes",bare,"literal",0),
                ("first compatible",bare,"first",0),
                ("unique operation + reply",confirmed,"unique_operation",questions),
                ("each-step agreement + reply",confirmed,"each_step",questions),
                ("final agreement, no reply",bare,"final",0),
                ("final agreement + reply",confirmed,"final",questions),
                ("final agreement, copy omitted",missing,"final",0),
            ]
            for name,menu,policy,q in strategies:
                ans=decide(states,menu,0,policy)
                rows.append(dict(family=family,instance=instance,policy=name,
                      truth_defined=truth is not None,status=score(ans,truth),
                      questions=q))
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--per-family",type=int,default=25)
    p.add_argument("--out",type=Path,default=Path("results"))
    args=p.parse_args()
    if args.per_family < 1: p.error("--per-family must be positive")
    rows=run(args.seed,args.per_family)
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/"cases.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    totals=defaultdict(Counter)
    for row in rows:
        totals[row["policy"]][row["status"]]+=1
        totals[row["policy"]]["questions"]+=row["questions"]
    obj={"seed":args.seed,"histories":len(FAMILIES)*args.per_family,
         "policies":{k:dict(v) for k,v in totals.items()}}
    (args.out/"summary.json").write_text(json.dumps(obj,indent=2)+"\n")
    print(json.dumps(obj,indent=2))
if __name__=="__main__": main()
