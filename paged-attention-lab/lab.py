"""Fixed-footprint KV allocator simulation, not a vLLM or GPU benchmark."""
import argparse
import csv
import heapq
import json
import math
import platform
import random
import statistics
from dataclasses import dataclass
from pathlib import Path


class Allocator:
    """A pool of equal blocks with contiguous first/best fit or arbitrary pages."""
    def __init__(self, capacity_tokens, block_size, policy):
        if capacity_tokens<1 or block_size<1 or capacity_tokens%block_size:
            raise ValueError("positive capacity must be divisible by block size")
        if policy not in ("first_fit","best_fit","paged"):
            raise ValueError("unknown policy")
        self.block_size=block_size
        self.policy=policy
        self.owner=[None]*(capacity_tokens//block_size)
        self.mapping={}

    def holes(self):
        holes=[]
        i=0
        while i<len(self.owner):
            if self.owner[i] is not None:
                i+=1
                continue
            j=i+1
            while j<len(self.owner) and self.owner[j] is None:
                j+=1
            holes.append((i,j-i))
            i=j
        return holes

    def stats(self):
        holes=self.holes()
        free=sum(n for _,n in holes)
        return {"free_blocks":free,"largest_hole_blocks":max((n for _,n in holes),default=0),
                "holes":len(holes),"reserved_blocks":len(self.owner)-free}

    def allocate(self, req, tokens):
        if req in self.mapping or tokens<1:
            raise ValueError("duplicate request or nonpositive token count")
        n=(tokens+self.block_size-1)//self.block_size
        holes=self.holes()
        free=sum(length for _,length in holes)
        if free<n:
            return {"admitted":False,"reason":"capacity","pages_needed":n}
        if self.policy=="paged":
            pages=[i for i,v in enumerate(self.owner) if v is None][:n]
        else:
            candidates=[(start,length) for start,length in holes if length>=n]
            if not candidates:
                return {"admitted":False,"reason":"external_fragmentation","pages_needed":n}
            start,length=min(candidates,key=(lambda h:(h[1],h[0])) if self.policy=="best_fit" else (lambda h:h[0]))
            pages=list(range(start,start+n))
        for page in pages:
            assert self.owner[page] is None
            self.owner[page]=req
        self.mapping[req]={"pages":pages,"tokens":tokens}
        return {"admitted":True,"reason":"admitted","pages_needed":n,"pages":pages}

    def free(self,req):
        entry=self.mapping.pop(req)
        for page in entry["pages"]:
            assert self.owner[page]==req
            self.owner[page]=None

    def internal_waste(self):
        return sum(len(e["pages"])*self.block_size-e["tokens"] for e in self.mapping.values())


def crafted():
    result={}
    for policy in ("first_fit","best_fit","paged"):
        a=Allocator(4096,16,policy)
        for name in "ABCD": assert a.allocate(name,1024)["admitted"]
        a.free("B");a.free("D")
        before=a.stats()
        state_before=a.owner.copy()
        incoming=a.allocate("E",1536)
        result[policy]={"before":before,"owner_before":state_before,"incoming":incoming,
                        "after":a.stats(),"owner_after":a.owner.copy()}
    return result


@dataclass(frozen=True)
class Request:
    id:int
    arrival:int
    length:int
    lifetime:int


def trace(seed,n):
    """Three-size heterogeneous fixed-footprint workload with random lifetimes."""
    rng=random.Random(seed)
    t=0
    out=[]
    for i in range(n):
        t+=rng.randint(1,4)
        u=rng.random()
        if u<.45: size=rng.randint(32,192)
        elif u<.80:size=rng.randint(193,640)
        else:size=rng.randint(641,1536)
        out.append(Request(i,t,size,rng.randint(5,60)))
    return out


def replay(requests,capacity,block,policy,include_rows=False):
    a=Allocator(capacity,block,policy)
    expirations=[]
    admitted=0
    admitted_tokens=0
    class_counts={k:{"offered":0,"admitted":0} for k in ("short","medium","long")}
    failures={"capacity":0,"external_fragmentation":0}
    padding_sum=reserved_sum=0
    free_sum=0
    rows=[]
    for r in requests:
        while expirations and expirations[0][0]<=r.arrival:
            end,req=heapq.heappop(expirations)
            a.free(req)
        before=a.stats()
        category="short" if r.length<=192 else ("medium" if r.length<=640 else "long")
        class_counts[category]["offered"]+=1
        outcome=a.allocate(r.id,r.length)
        if outcome["admitted"]:
            admitted+=1
            admitted_tokens+=r.length
            class_counts[category]["admitted"]+=1
            heapq.heappush(expirations,(r.arrival+r.lifetime,r.id))
        else:failures[outcome["reason"]]+=1
        # Arrival-epoch snapshots after admission attempt; not time-weighted.
        after=a.stats()
        padding_sum+=a.internal_waste()
        reserved_sum+=after["reserved_blocks"]*block
        free_sum+=after["free_blocks"]*block
        if include_rows:
            rows.append({"request_id":r.id,"arrival_tick":r.arrival,"tokens":r.length,"lifetime":r.lifetime,
                         "free_tokens_before":before["free_blocks"]*block,
                         "largest_hole_tokens_before":before["largest_hole_blocks"]*block,
                         "outcome":outcome["reason"]})
    result={"policy":policy,"requests":len(requests),"admitted":admitted,"admission_fraction":admitted/len(requests),
            "admitted_token_positions":admitted_tokens,
            "long_requests_offered":class_counts["long"]["offered"],"long_requests_admitted":class_counts["long"]["admitted"],
            "capacity_rejections":failures["capacity"],"fragmentation_rejections":failures["external_fragmentation"],
            "mean_reserved_tokens_at_arrivals":reserved_sum/len(requests),
            "mean_padding_tokens_at_arrivals":padding_sum/len(requests),
            "mean_free_tokens_at_arrivals":free_sum/len(requests)}
    if include_rows:result["rows"]=rows
    return result



def toy_attention(seed=42):
    """One-head decode with an explicit logical-to-physical translation."""
    rng=random.Random(seed)
    length,block,dim=19,4,8
    table=[6,0,5,2,8]
    q=[rng.uniform(-1,1) for _ in range(dim)]
    k=[[rng.uniform(-1,1) for _ in range(dim)] for _ in range(length)]
    v=[[rng.uniform(-1,1) for _ in range(dim)] for _ in range(length)]
    # Unused pool slots have sentinel data. Only valid token positions are read.
    pk=[[[999.0]*dim for _ in range(block)] for _ in range(10)]
    pv=[[[999.0]*dim for _ in range(block)] for _ in range(10)]
    for t in range(length):
        physical=table[t//block];offset=t%block
        pk[physical][offset]=k[t][:];pv[physical][offset]=v[t][:]
    def attend(keys,values):
        scores=[sum(a*b for a,b in zip(q,row))/math.sqrt(dim) for row in keys]
        terms=[math.exp(s-max(scores)) for s in scores]
        weights=[e/sum(terms) for e in terms]
        return [sum(w*row[j] for w,row in zip(weights,values)) for j in range(dim)]
    actual=attend([pk[table[t//block]][t%block] for t in range(length)],
                  [pv[table[t//block]][t%block] for t in range(length)])
    baseline=attend(k,v)
    return {"seed":seed,"length":length,"block_size":block,"head_dim":dim,
            "block_table":table,"reference":baseline,"gathered":actual,
            "max_abs_error":max(abs(a-b) for a,b in zip(actual,baseline))}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--requests",type=int,default=2000)
    p.add_argument("--seeds",type=int,nargs="+",default=list(range(42,52)))
    p.add_argument("--capacity",type=int,default=4096)
    p.add_argument("--block-size",type=int,default=16)
    p.add_argument("--out",type=Path,default=Path("results"))
    x=p.parse_args()
    if x.requests<1 or x.capacity<1 or x.block_size<1 or x.capacity%x.block_size:
        p.error("positive request count and capacity divisible by block size required")
    x.out.mkdir(parents=True,exist_ok=True)
    policies=("first_fit","best_fit","paged")
    runs=[]
    traces={s:trace(s,x.requests) for s in x.seeds}
    for seed,requests in traces.items():
        for policy in policies:
            runs.append({"seed":seed,**replay(requests,x.capacity,x.block_size,policy)})
    summary=[]
    for policy in policies:
        group=[r for r in runs if r["policy"]==policy]
        fractions=[r["admission_fraction"] for r in group]
        summary.append({"policy":policy,"total_requests":sum(r["requests"] for r in group),
                        "total_admitted":sum(r["admitted"] for r in group),
                        "mean_admission_fraction":statistics.mean(fractions),
                        "std_admission_fraction":statistics.stdev(fractions) if len(fractions)>1 else 0,
                        "min_admission_fraction":min(fractions),"max_admission_fraction":max(fractions),
                        "admitted_token_positions":sum(r["admitted_token_positions"] for r in group),
                        "long_requests_offered":sum(r["long_requests_offered"] for r in group),
                        "long_requests_admitted":sum(r["long_requests_admitted"] for r in group),
                        "capacity_rejections":sum(r["capacity_rejections"] for r in group),
                        "fragmentation_rejections":sum(r["fragmentation_rejections"] for r in group),
                        "mean_padding_tokens_at_arrivals":statistics.mean(r["mean_padding_tokens_at_arrivals"] for r in group)})
    sweeps=[]
    # Same trace seed for capacity sweep; retain the user's block-size granularity.
    for cap in (2048,4096,8192):
        if cap%x.block_size:continue
        for policy in policies:
            sweeps.append({"capacity_tokens":cap,**replay(traces[x.seeds[0]],cap,x.block_size,policy)})
    data={"environment":{"python":platform.python_version(),"platform":platform.platform()},
          "settings":{"requests_per_seed":x.requests,"seeds":x.seeds,"capacity_tokens":x.capacity,"block_size":x.block_size},
          "crafted":crafted(),"toy_attention":toy_attention(),"summary":summary,"runs":runs,"capacity_sweep":sweeps,
          "warning":"Fixed-footprint sequential admission simulation; no real KV tensors, GPU inference, or vLLM scheduler."}
    (x.out/"results.json").write_text(json.dumps(data,indent=2)+"\n")
    for name,records in (("runs",runs),("summary",summary),("capacity_sweep",sweeps)):
        if not records:continue
        with (x.out/(name+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    # Exact trace for first seed and outcomes of each allocator, enabling independent replay.
    first=traces[x.seeds[0]]
    with (x.out/"trace-first-seed.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["id","arrival","length","lifetime"]);w.writeheader();w.writerows(r.__dict__ for r in first)
    print(json.dumps({"environment":data["environment"],"settings":data["settings"],"summary":summary,"capacity_sweep":sweeps},indent=2))


if __name__=="__main__":
    main()
