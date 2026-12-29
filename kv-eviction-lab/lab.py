"""Controlled synthetic experiments on attention sinks and cache retention."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import argparse
import csv
import json
import platform
from pathlib import Path
import numpy as np


def softmax(x):
    y=np.exp(x-x.max(axis=-1,keepdims=True))
    return y/y.sum(axis=-1,keepdims=True)


def probs(q,k):
    return softmax(q@k.T/np.sqrt(k.shape[1]))


def relative_l2(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-12))


def fixed_sets(tokens,budget,sink_count=4):
    if not 0<sink_count<budget<tokens:
        raise ValueError("invalid cache sizes")
    recent=np.arange(tokens-budget,tokens)
    sink=np.concatenate((np.arange(sink_count),np.arange(tokens-budget+sink_count,tokens)))
    return {"recent":recent,"sink_recent":sink}


def sink_experiment(seed,tokens=2048,budget=128,dim=64,queries=32):
    """Construct a head with initial mass sinks and low-scoring old history."""
    rng=np.random.default_rng(seed)
    q=rng.standard_normal((queries,dim)).astype(np.float32)
    k=(rng.standard_normal((tokens,dim))*.5).astype(np.float32)
    v=rng.standard_normal((tokens,dim)).astype(np.float32)
    # The first dimension induces explicit synthetic logit offsets.
    q[:,0]=np.sqrt(dim)
    k[:,0]=-8.
    k[:4,0]=5.2
    k[-(budget-4):,0]=0.
    v[:4]=0.
    v[-(budget-4):]+=1.
    p0=probs(q,k); y0=p0@v
    rows=[]
    policies={"full":np.arange(tokens),**fixed_sets(tokens,budget)}
    for policy,idx in policies.items():
        p=probs(q,k[idx]);out=p@v[idx]
        rows.append({"seed":seed,"experiment":"sink_normalization","policy":policy,
                     "stored_positions":len(idx),"output_relative_l2":relative_l2(out,y0),
                     "mean_full_attention_mass_retained":float(p0[:,idx].sum(axis=1).mean()),
                     "mean_initial_4_full_attention_mass":float(p0[:,:4].sum(axis=1).mean())})
    return rows


def normalized(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def make_queries(rng,k,targets,score_scale=32):
    # A separate noise vector is sampled for each observation/evaluation query.
    x=k[targets]+rng.normal(0,.025,size=(len(targets),k.shape[1])).astype(np.float32)
    return (normalized(x)*score_scale*np.sqrt(k.shape[1])).astype(np.float32)


def retrieval_experiment(seed,tokens=2048,budget=128,dim=64,eval_per_class=96):
    """Static prefill-compression proxy. Selection sees observation queries only."""
    rng=np.random.default_rng(seed+1000)
    k=normalized(rng.standard_normal((tokens,dim)).astype(np.float32))
    recent_count=budget//2
    history_budget=budget-recent_count
    old_pool=np.arange(4,tokens-budget)
    hot=rng.choice(old_pool,size=max(1,history_budget*3//4),replace=False)
    cold=np.setdiff1d(old_pool,hot)
    # Observe known historical accesses twice, then freeze the selected cache.
    observations=make_queries(rng,k,np.tile(hot,2))
    importance=probs(observations,k).sum(axis=0)
    old_end=tokens-recent_count
    selected=np.argsort(-importance[:old_end],kind="stable")[:history_budget]
    last=np.arange(old_end,tokens)
    uniform=np.linspace(0,old_end-1,history_budget,dtype=int)
    policies={"full":np.arange(tokens),**fixed_sets(tokens,budget),
              "uniform_recent":np.sort(np.concatenate((uniform,last))),
              "observed_recent":np.sort(np.concatenate((selected,last)))}
    rows=[]
    for category,pool in (("recurrent_old",hot),("unseen_old",cold),("recent",last)):
        target=rng.choice(pool,size=eval_per_class,replace=True)
        q=make_queries(rng,k,target)
        full_p=probs(q,k)
        for policy,idx in policies.items():
            p=probs(q,k[idx])
            found=idx[p.argmax(axis=-1)]==target
            retained=np.isin(target,idx)
            rows.append({"seed":seed,"experiment":"associative_lookup","category":category,
                         "policy":policy,"stored_positions":len(idx),
                         "target_retained_fraction":float(retained.mean()),
                         "top1_target_fraction":float(found.mean()),
                         "mean_full_attention_mass_retained":float(full_p[:,idx].sum(axis=1).mean())})
    return rows


def summarize(rows,groups,fields):
    out=[]
    for keys in sorted({tuple(r[k] for k in groups) for r in rows}):
        match=[r for r in rows if tuple(r[k] for k in groups)==keys]
        s=dict(zip(groups,keys));s["seeds"]=len(match)
        s["stored_positions"]=match[0]["stored_positions"]
        for field in fields:
            xs=np.array([r[field] for r in match]);s["mean_"+field]=float(xs.mean())
            s["sd_"+field]=float(xs.std(ddof=1)) if len(xs)>1 else 0.
        out.append(s)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens",type=int,default=2048)
    p.add_argument("--budget",type=int,default=128)
    p.add_argument("--head-dim",type=int,default=64)
    p.add_argument("--seeds",type=int,nargs="+",default=list(range(42,52)))
    p.add_argument("--queries",type=int,default=32)
    p.add_argument("--eval-per-class",type=int,default=96)
    p.add_argument("--out",type=Path,default=Path("results"))
    a=p.parse_args()
    if a.budget<16 or a.tokens<2*a.budget or min(a.head_dim,a.queries,a.eval_per_class)<2:
        p.error("require budget >=16, tokens >=2*budget, positive query settings and head dimension >=2")
    sink=[];retrieval=[]
    for seed in a.seeds:
        sink+=sink_experiment(seed,a.tokens,a.budget,a.head_dim,a.queries)
        retrieval+=retrieval_experiment(seed,a.tokens,a.budget,a.head_dim,a.eval_per_class)
    ss=summarize(sink,["policy"],["output_relative_l2","mean_full_attention_mass_retained","mean_initial_4_full_attention_mass"])
    rs=summarize(retrieval,["category","policy"],["target_retained_fraction","top1_target_fraction","mean_full_attention_mass_retained"])
    a.out.mkdir(parents=True,exist_ok=True)
    data={"environment":{"python":platform.python_version(),"numpy":np.__version__,"platform":platform.platform()},
          "settings":{"seeds":a.seeds,"tokens":a.tokens,"budget":a.budget,"head_dim":a.head_dim,
                      "sink_queries_per_seed":a.queries,"retrieval_queries_per_class_per_seed":a.eval_per_class},
          "sink_summary":ss,"retrieval_summary":rs,"sink_per_seed":sink,"retrieval_per_seed":retrieval,
          "note":"Synthetic single-head tensors and static retention; not real-model generation or hardware performance."}
    (a.out/"results.json").write_text(json.dumps(data,indent=2)+"\n")
    for name,rows in (("sink_summary",ss),("retrieval_summary",rs),("sink_per_seed",sink),("retrieval_per_seed",retrieval)):
        with (a.out/(name+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps({"environment":data["environment"],"settings":data["settings"],"sink_summary":ss,"retrieval_summary":rs},indent=2))


if __name__=="__main__":
    main()
