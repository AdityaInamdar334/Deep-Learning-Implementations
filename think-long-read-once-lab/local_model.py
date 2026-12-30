"""Optional local Ollama evaluation: paired length/competition controls."""
import argparse
import csv
import json
import random
import time
from pathlib import Path
from urllib.request import Request, urlopen

def make_case(seed, n, total=128):
    if not 3 <= n <= total or total < 3:
        raise ValueError("require 3 <= n <= total")
    rng=random.Random(seed)
    entities=rng.sample(range(10000,99999), 2*total+4)
    labels=[f"ID{v}" for v in entities]
    chain=[f"{labels[i]} -> {labels[i+1]}" for i in range(3)]
    other=[f"{labels[4+2*i]} -> {labels[5+2*i]}" for i in range(total-3)]
    # Fix target positions across all long prompts; randomize the order of the chain.
    locs=sorted(rng.sample(range(total),3))
    rng.shuffle(chain)
    target=dict(zip(locs,chain))
    unique=[]; padded=[]; repeated=[]
    j=0
    for i in range(total):
        if i in target:
            unique.append(target[i]);padded.append(target[i]);repeated.append(target[i])
        else:
            unique.append(other[j])
            padded.append(other[j] if j<n-3 else "NOTE: filler text")
            repeated.append(other[j % (n-3)] if n>3 else "NOTE: filler text")
            j+=1
    short=[*chain,*other[:n-3]]
    rng.shuffle(short)
    question=(f"Starting at {labels[0]}, follow the directed arrows exactly three times. "
              "Return only the final identifier. NOTE lines are not edges.")
    return {"short":short,"long_unique":unique,"long_padding":padded,"long_repetition":repeated},question,labels[3]

def ask(model,prompt,ctx,predict,seed):
    body={"model":model,"prompt":prompt,"stream":False,"think":True,
          "options":{"temperature":0,"num_ctx":ctx,"num_predict":predict,"seed":seed}}
    req=Request("http://127.0.0.1:11434/api/generate",json.dumps(body).encode(),
                {"Content-Type":"application/json"})
    t=time.perf_counter()
    with urlopen(req,timeout=900) as response:
        result=json.load(response)
    return result,time.perf_counter()-t

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default="qwen3:4b-thinking")
    p.add_argument("--cases",type=int,default=12);p.add_argument("--low",type=int,default=16)
    p.add_argument("--total",type=int,default=128);p.add_argument("--ctx",type=int,default=4096)
    p.add_argument("--predict",type=int,default=768);p.add_argument("--out",type=Path,default=Path("results/local.csv"))
    a=p.parse_args()
    if a.cases<1 or not 4<=a.low<=a.total or a.predict<1 or a.ctx<=a.predict:
        p.error("invalid case count, row count, or context budget")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    fields=["case","mode","model","unique_edges","rows","chars","prompt_tokens","output_tokens",
            "done_reason","answer","gold","correct","wall_seconds","context_risk","thinking"]
    with a.out.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for i in range(a.cases):
            variants,question,gold=make_case(42+i,a.low,a.total)
            order=list(variants);random.Random(99+i).shuffle(order)
            for mode in order:
                lines=variants[mode]
                prompt="Use only these directed relationships.\n"+"\n".join(lines)+"\n\n"+question
                result,wall=ask(a.model,prompt,a.ctx,a.predict,42+i)
                answer=result.get("response","").strip()
                prompt_tokens=result.get("prompt_eval_count",0)
                output_tokens=result.get("eval_count",0)
                risk=prompt_tokens+output_tokens>=a.ctx-8 or not prompt_tokens
                row=dict(case=i,mode=mode,model=a.model,unique_edges=len(set(x for x in lines if " -> " in x)),
                         rows=len(lines),chars=len(prompt),prompt_tokens=prompt_tokens,output_tokens=output_tokens,
                         done_reason=result.get("done_reason",""),answer=answer,gold=gold,
                         correct=int(answer.strip(" .`")==gold),wall_seconds=round(wall,4),context_risk=int(risk),
                         thinking=result.get("thinking",""))
                w.writerow(row);f.flush();print(mode,i,row["correct"],prompt_tokens,flush=True)
    print("Saved",a.out,". Audit token counts and truncation before comparing conditions.")

if __name__=="__main__":
    main()
