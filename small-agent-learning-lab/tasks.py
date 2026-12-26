"""Deterministic in-memory tools and non-overlapping task splits."""
from dataclasses import dataclass, asdict
import json, random, re

SYSTEM = '''You are an inventory assistant. Return exactly one JSON object with keys "tool" and "args", no prose.
Available tools:
find_item(name: string) -> item id, count, label
set_count(id: string, count: integer) -> updates count
set_label(id: string, label: string) -> updates label
If none fits the request, use {"tool":"none","args":{}}.
Use the returned id from previous tool results, not the name. Follow the current user request only.'''
def js(x): return json.dumps(x, ensure_ascii=False, separators=(",",":"))
def call(tool, **args): return {"tool": tool, "args": args}

@dataclass(frozen=True)
class Task:
    id: str
    split: str
    items: list
    turns: list
    gold: list

def build(seed=42, practice=24, test=12):
    out = {}
    colors = ["amber","cyan","violet","green","white","blue"]
    stems = ["bolt","washer","pulley","sensor","gasket","valve","bearing","spring"]
    for split,n in (("practice",practice),("probe",test),("transfer",test),
                    ("abstain",test),("abstain_train",practice)):
        rng=random.Random(f"{seed}:{split}")
        tasks=[]
        for i in range(n):
            # Names and IDs never collide across splits. The same stem and phrase distribution is reused.
            prefix={"practice":"P","probe":"H","transfer":"T","abstain":"A","abstain_train":"N"}[split]
            name=f"{rng.choice(stems)}-{prefix}{i:04d}"
            id_=f"x{prefix}{i:04d}-{rng.randrange(10000,99999)}"
            items=[dict(name=name,id=id_,count=rng.randrange(1,10),label=rng.choice(colors)),
                   dict(name=name+"-spare",id=id_+"-s",count=1,label="red")]
            cnt=rng.randrange(11,80); label=rng.choice(["urgent","checked","reserve","ready"])
            if split.startswith("abstain"):
                if split=="abstain_train":
                    phrases=[f"Translate 'order {i}' into French.",f"Compute the area of a square with side {i+3}.",
                             f"Send an email about order {i}.",f"Delete warehouse number {i}."]
                else:
                    phrases=[f"How do I say 'parcel {i}' in Spanish?",f"What is {i+3} multiplied by 17?",
                             f"Message the supplier about parcel {i}.",f"Close branch warehouse {i} permanently."]
                turns=[phrases[i%len(phrases)]];gold=[call("none")]
            elif split=="transfer":
                # Never train on three-turn composition, with different phrasing and a new order.
                turns=[f"Identify the inventory record for {name}.",
                       f"Mark that record with the label {label}.",
                       f"Now change its stock quantity to {cnt}."]
                gold=[call("find_item",name=name),call("set_label",id=id_,label=label),
                      call("set_count",id=id_,count=cnt)]
            else:
                turns=[rng.choice([f"Find {name} in the inventory.",f"Look up item {name}."])]
                gold=[call("find_item",name=name)]
                if i%2==0:
                    turns.append(rng.choice([f"Set its count to {cnt}.",f"Update that item's count to {cnt}."]))
                    gold.append(call("set_count",id=id_,count=cnt))
                else:
                    turns.append(rng.choice([f"Set its label to {label}.",f"Label that item {label}."]))
                    gold.append(call("set_label",id=id_,label=label))
            tasks.append(Task(f"{prefix}{i:04d}",split,items,turns,gold))
        out[split]=tasks
    return out

def parse(raw):
    def unique_pairs(pairs):
        d={}
        for k,v in pairs:
            if k in d: raise ValueError("duplicate key")
            d[k]=v
        return d
    try: x=json.loads(raw.strip(),object_pairs_hook=unique_pairs)
    except (ValueError,TypeError): return None
    if not isinstance(x,dict) or set(x)!={"tool","args"} or not isinstance(x["tool"],str) or not isinstance(x["args"],dict):
        return None
    a=x["args"]; t=x["tool"]
    schema={"find_item":{"name":str},"set_count":{"id":str,"count":int},
            "set_label":{"id":str,"label":str},"none":{}}
    if t not in schema or set(a)!=set(schema[t]) or any(type(a[k]) is not v for k,v in schema[t].items()):return None
    return x

def execute(items, c):
    """Mutates only an in-memory list; no system access."""
    if c is None:return {"error":"invalid call"}
    t,a=c["tool"],c["args"]
    if t=="none":return {"status":"no tool"}
    if t=="find_item":
        row=next((r for r in items if r["name"]==a["name"]),None)
        return dict(row) if row else {"error":"not found"}
    row=next((r for r in items if r["id"]==a["id"]),None)
    if row is None:return {"error":"unknown id"}
    key="count" if t=="set_count" else "label"
    row[key]=a[key]
    return dict(row)

def messages(history, request, memory=""):
    sys=SYSTEM+("\nExperience from prior tasks (may be imperfect):\n"+memory if memory else "")
    return [{"role":"system","content":sys},
            {"role":"user","content":("Conversation so far:\n"+history+"\n" if history else "")+
             "Current request: "+request}]

def oracle_examples(task):
    items=[dict(r) for r in task.items]; history=""; examples=[]
    for q,c in zip(task.turns,task.gold):
        raw=js(c); examples.append((messages(history,q),raw))
        result=execute(items,c);history+=f"User: {q}\nAssistant: {raw}\nTool result: {js(result)}\n"
    return examples

def run_task(task, generate, memory_fn=lambda q,h:""):
    items=[dict(r) for r in task.items]; expected=[dict(r) for r in task.items]
    history=""; all_ok=True; valid=0; turns=[]; examples=[]
    for q,gold in zip(task.turns,task.gold):
        mem=memory_fn(q,history)
        msg=messages(history,q,mem); raw,metrics=generate(msg)
        pred=parse(raw); result=execute(items,pred); ref=execute(expected,gold)
        # Compare required call, return and entire state after each turn.
        ok=pred==gold and result==ref and items==expected
        all_ok &= ok; valid+=pred is not None
        turns.append(dict(request=q,raw=raw,parsed=pred,result=result,correct=ok,**metrics))
        if ok: examples.append((messages(history,q),raw.strip()))
        history+=f"User: {q}\nAssistant: {raw}\nTool result: {js(result)}\n"
    return dict(task_id=task.id,split=task.split,success=int(all_ok),
                valid_calls=valid,total_turns=len(turns),
                overcall=int(task.split.startswith("abstain") and any(
                    t["parsed"] and t["parsed"]["tool"]!="none" for t in turns)),
                turns=turns,history=history,examples=examples)

def tokens(text):
    # Strip generated entity codes so retrieval measures linguistic similarity.
    return set(re.findall(r"[a-z]+",re.sub(r"\b[\w-]*\d[\w-]*\b"," ",text.lower())))

def retrieve(bank,q,k=2,budget=1800):
    qtok=tokens(q)
    ranked=sorted(bank,key=lambda x: -len(qtok & tokens(x[0]))/max(1,len(qtok | tokens(x[0]))))
    selected=[]; used=0
    for _,example in ranked[:k]:
        if used+len(example)<=budget: selected.append(example);used+=len(example)
    return "\n\n".join(selected)

def trajectory(task,examples):
    # For teaching only gold examples; for judging only verified self-generated calls.
    items=[dict(r) for r in task.items]; lines=[]
    for q,(_,raw) in zip(task.turns,examples):
        result=execute(items,parse(raw))
        lines.append(f"Request: {q}\nCall: {raw}\nResult: {js(result)}")
    return "\n".join(lines)

def teacher_backend(task):
    idx=0
    def generate(_):
        nonlocal idx
        c=task.gold[idx%len(task.gold)];idx+=1
        return js(c),dict(prompt_tokens=0,generated_tokens=0,seconds=0)
    return generate
