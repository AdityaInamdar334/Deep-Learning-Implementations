"""Synthetic, paired Monte Carlo simulation, not an LLM benchmark."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
NAMES=['simple','parallel','sequential']
# Assumptions, NOT estimated model capabilities. Direct accuracy, repair, damage.
PARAMS=np.array([[.92,.20,.12],[.40,.70,.05],[.65,.20,.18]])
COST={'direct':1,'pipeline':3,'vote':3}
def simulate(seed,n=3000):
    rng=np.random.default_rng(seed)
    kind=np.tile(np.arange(3),n//3)
    rng.shuffle(kind)
    p,r,d=PARAMS[kind].T
    direct=rng.random(len(kind))<p
    # Pipeline starts with same candidate; external-feedback repair or regression.
    pipeline=np.where(direct,rng.random(len(kind))>=d,rng.random(len(kind))<r)
    # Independent samples are an optimistic simplified voting control.
    vote=(direct.astype(int)+(rng.random(len(kind))<p)+(rng.random(len(kind))<p))>=2
    # Fallible observable task-type feature, 85% correct; wrong labels uniformly distributed.
    observed=np.where(rng.random(len(kind))<.85,kind,(kind+rng.integers(1,3,len(kind)))%3)
    return kind,observed,np.column_stack([direct,pipeline,vote])
def stats(y,c):
    return {'accuracy':float(y.mean()),'mean_calls':float(np.mean(c)), 'calls_per_success':float(np.sum(c)/np.sum(y)) if y.any() else None}
def route(obs, scores, policy):
    a=np.array(policy)[obs]; return scores[np.arange(len(a)),a],np.array([1,3,3])[a]
def train_policy(obs,scores,lam=.04):
    return [int(np.argmax(scores[obs==k].mean(axis=0)-lam*np.array([1,3,3]))) for k in range(3)]
def main():
    # Tune once on independent validation seed; freeze routing for test.
    _,v,s=simulate(123,6000); policy=train_policy(v,s)
    k,o,y=simulate(999,12000)
    preds={name:(y[:,i],np.full(len(k),c)) for i,(name,c) in enumerate(COST.items())}
    preds['routed']=route(o,y,policy)
    out={'assumptions':PARAMS.tolist(),'validation_seed':123,'test_seed':999,'n':len(k),'lambda_per_call':.04,'policy':dict(zip(NAMES,[list(COST)[i] for i in policy])),'metrics':{m:stats(a,c) for m,(a,c) in preds.items()},'by_type':{name:{m:stats(a[k==i],c[k==i]) for m,(a,c) in preds.items()} for i,name in enumerate(NAMES)}}
    rng=np.random.default_rng(42); delta=preds['routed'][0].astype(float)-preds['pipeline'][0]; boot=[]
    for _ in range(2000): boot.append(delta[rng.integers(0,len(delta),len(delta))].mean())
    out['routed_minus_pipeline_ci']=np.quantile(boot,[.025,.975]).tolist()
    (ROOT/'results.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
    fig,ax=plt.subplots(figsize=(9,4.8)); x=np.arange(3); w=.19
    for i,m in enumerate(preds): ax.bar(x+(i-1.5)*w,[out['by_type'][t][m]['accuracy'] for t in NAMES],w,label=m)
    ax.set(xticks=x,xticklabels=NAMES,ylim=(0,1.05),ylabel='Simulated success probability',title='Architecture depends on task structure'); ax.legend(ncol=2); fig.text(.5,.01,'Synthetic assumptions; not measured language-model performance',ha='center',fontsize=9); fig.tight_layout(rect=[0,.04,1,1]); fig.savefig(ROOT/'figures/quality_by_type.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for m,v in out['metrics'].items():
        ax.scatter(v['mean_calls'],v['accuracy'],s=80); ax.annotate(m,(v['mean_calls'],v['accuracy']),xytext=(6,5),textcoords='offset points')
    ax.set(xlim=(.8,3.5),ylim=(.5,1),xlabel='Mean simulated model calls',ylabel='Success rate',title='Quality versus call budget'); fig.text(.5,.01,'Controlled simulation, not GPU or LLM measurements',ha='center',fontsize=9); fig.tight_layout(rect=[0,.04,1,1]); fig.savefig(ROOT/'figures/cost_quality.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.8)); p=np.linspace(0,1,301)
    for r,d in [(.2,.12),(.7,.05),(.2,.18)]:ax.plot(p,(1-p)*r-p*d,label=f'repair={r}, damage={d}')
    ax.axhline(0,color='gray',ls='--'); ax.set(xlabel='Initial correctness probability',ylabel='Expected gain from revision',title='Revision can harm correct answers'); ax.legend(); fig.tight_layout(); fig.savefig(ROOT/'figures/revision.png',dpi=180); plt.close(fig)
if __name__=='__main__':main()
