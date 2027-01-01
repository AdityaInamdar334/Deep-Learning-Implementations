"""Discrete-event teaching model of frame scheduling, NOT measured GPU performance."""
from dataclasses import dataclass, field
import argparse, csv, heapq, json, math, random
from pathlib import Path

FRAME_MS=40.0
FIRST_FRAMES=4
CHUNK=4
PREFILL_MS=25.0
DETOKEN_MS=12.0
HANDOFF_MS=8.0
TTFA_SLO=200.0
STALL_SLO=10.0
N_GPU=2

@dataclass
class Job:
    id: int
    arrival: float
    total: int
    done: int=0
    first: float | None=None
    stall: float=0.0
    delivered: int=0

@dataclass
class Worker:
    cap: int
    jobs: dict=field(default_factory=dict)
    busy: bool=False

def step_ms(batch):
    # Illustrative concave speedup: shares fixed weight-read overhead.
    return 6.0 + 1.4*batch

def workload(rate,seconds,seed):
    rng=random.Random(seed)
    t=0.0
    out=[]
    while True:
        t+=rng.expovariate(rate)*1000
        if t>=seconds*1000: break
        # Chunk-aligned short/medium/long, intentionally synthetic.
        chunks=rng.choices([8,20,50],[.60,.30,.10])[0]
        out.append((t,chunks*CHUNK))
    return out

def priority(j):
    if j.first is None:
        return (0,j.arrival,j.id)
    deadline=j.first+j.delivered*FRAME_MS
    return (1,deadline,j.id)

def simulate(trace, mode, cap=24, handoff=HANDOFF_MS, gpus=2):
    if mode not in ("shared","split"): raise ValueError(mode)
    if gpus<2: raise ValueError("need at least two simulated GPUs")
    workers=[Worker(cap) for _ in range(gpus)] if mode=="shared" else [Worker(8)]+[Worker(cap) for _ in range(gpus-1)]
    def least_loaded(indices):
        return min(indices, key=lambda i:sum(x.total-x.done for x in workers[i].jobs.values()))
    jobs=[Job(i,t,n) for i,(t,n) in enumerate(trace)]
    events=[]; serial=0; steps=0; sizes=[]
    def push(t,kind,payload):
        nonlocal serial
        serial+=1; heapq.heappush(events,(t,serial,kind,payload))
    for j in jobs: push(j.arrival+PREFILL_MS,"arrival",j)
    def dispatch(t):
        nonlocal steps
        for wid,w in enumerate(workers):
            if not w.busy and w.jobs:
                batch=sorted(w.jobs.values(),key=priority)[:w.cap]
                w.busy=True
                steps+=1; sizes.append(len(batch))
                push(t+step_ms(len(batch)),"done",(wid,batch))
    while events:
        t,_,kind,payload=heapq.heappop(events)
        # Process all events at this timestamp before dispatching.
        same=[(kind,payload)]
        while events and events[0][0]==t:
            _,_,k,p=heapq.heappop(events);same.append((k,p))
        for kind,payload in same:
            if kind=="arrival":
                j=payload
                wid=0 if mode=="split" else least_loaded(range(gpus))
                workers[wid].jobs[j.id]=j
            elif kind=="handoff":
                j=payload; workers[least_loaded(range(1,gpus))].jobs[j.id]=j
            else:
                wid,batch=payload;w=workers[wid];w.busy=False
                for j in batch:
                    j.done+=1
                    if j.done==FIRST_FRAMES:
                        j.first=t+DETOKEN_MS
                        j.delivered=j.done
                        if mode=="split" and j.done<j.total:
                            del w.jobs[j.id]
                            push(t+handoff,"handoff",j)
                    elif j.done%CHUNK==0 or j.done==j.total:
                        # Absolute ideal deadline uses already delivered audio duration.
                        deadline=j.first+j.delivered*FRAME_MS
                        j.stall=max(j.stall,t+DETOKEN_MS-deadline)
                        j.delivered=j.done
                    if j.done==j.total:
                        del w.jobs[j.id]
        dispatch(t)
    assert all(j.done==j.total and j.first is not None for j in jobs)
    return jobs, sizes

def pctl(vals,p):
    if not vals:return float("nan")
    a=sorted(vals)
    return a[max(0,math.ceil(len(a)*p)-1)]

def metrics(jobs,sizes,ttfa_slo=TTFA_SLO):
    n=len(jobs)
    if not n: return dict(n=0,passed=0,pass_fraction=0,p99_ttfa_ms=0,p99_stall_ms=0,mean_batch=0)
    ttfa=[j.first-j.arrival for j in jobs]
    stall=[j.stall for j in jobs]
    passed=sum(a<=ttfa_slo and b<STALL_SLO for a,b in zip(ttfa,stall))
    return dict(n=n,passed=passed,pass_fraction=passed/n,p99_ttfa_ms=pctl(ttfa,.99),
                p99_stall_ms=pctl(stall,.99),mean_batch=sum(sizes)/len(sizes))

def run(seconds=30,seeds=(42,43,44),rates=None,gpus=2,ttfa_slo=TTFA_SLO):
    if rates is None: rates=tuple(r*gpus/2 for r in (2,4,6,8,10,12,14,16,18,20))
    rows=[]
    for rate in rates:
        traces=[workload(rate,seconds,s) for s in seeds]
        for name,mode,cap in [("shared small","shared",8),("shared large","shared",24),("split","split",24)]:
            combined=[];sizes=[]
            for trace in traces:
                j,b=simulate(trace,mode,cap,gpus=gpus);combined+=j;sizes+=b
            m=metrics(combined,sizes,ttfa_slo)
            rows.append(dict(policy=name,offered_rps=rate,**m))
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seconds",type=float,default=30)
    p.add_argument("--out",type=Path,default=Path("results"))
    p.add_argument("--gpus",type=int,default=2)
    p.add_argument("--ttfa-ms",type=float,default=TTFA_SLO)
    args=p.parse_args()
    rows=run(args.seconds,gpus=args.gpus,ttfa_slo=args.ttfa_ms)
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/"sweep.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    summary={}
    for mode in ("shared small","shared large","split"):
        passing=[r for r in rows if r["policy"]==mode and r["pass_fraction"]>=.99]
        summary[mode]=max(passing,key=lambda r:r["offered_rps"],default=None)
    (args.out/"summary.json").write_text(json.dumps({"seconds_per_seed":args.seconds,"seeds":[42,43,44],"gpus":args.gpus,"ttfa_slo_ms":args.ttfa_ms,"highest_tested_passing":summary},indent=2)+"\n")
    print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
