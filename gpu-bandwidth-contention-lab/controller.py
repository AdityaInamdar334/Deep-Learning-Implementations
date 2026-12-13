import numpy as np
import json
from pathlib import Path

def demand_trace(seed=42):
    t=np.arange(1000); return np.clip(45+25*np.sin(2*np.pi*t/120)+np.random.default_rng(seed).normal(0,5,len(t)),5,90)
def adaptive(demand,period,margin):
    return np.array([max(0,100-demand[(i//period)*period-1]-margin) if i>=period else 0 for i in range(len(demand))])
def evaluate(d,b):
    served=np.minimum(b,100-d); overload=np.maximum(d+b-100,0)
    return dict(mean_background=float(served.mean()),contention_rate=float(np.mean(overload>0)),p99_overload=float(np.percentile(overload,99)),unused=float(np.mean(100-d-served)))
def run():
    d=demand_trace(); static=np.full(len(d),100-d.max()); rows=[dict(policy='static',**evaluate(d,static))]
    for p in [1,5,10,25,50,100]:
        for m in [10,20,30]: rows.append(dict(policy='adaptive',period=p,margin=m,**evaluate(d,adaptive(d,p,m))))
    return rows
if __name__=='__main__':
    Path('results').mkdir(exist_ok=True); Path('results/controller.json').write_text(json.dumps(run(),indent=2)); print(json.dumps(run(),indent=2))
