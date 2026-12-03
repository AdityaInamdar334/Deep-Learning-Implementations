import itertools,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parent
P=np.array([[.75,.20,.05],[.15,.65,.20],[.30,.10,.60]])
Q=np.array([[.90,.08,.02],[.35,.45,.20],[.05,.80,.15]])
def sample(p,rng):
    return min(len(p)-1,int(np.searchsorted(np.cumsum(p),rng.random(),side='right')))
def round_step(state,k,rng,p=P,q=Q,naive=False):
    proposals=[]; s=state
    for _ in range(k):
        t=sample(q[s],rng); proposals.append((s,t)); s=t
    # All target rows correspond to the proposed prefix, including bonus.
    rows=[p[s0] for s0,t in proposals]+[p[s]]
    out=[]
    for i,(s0,t) in enumerate(proposals):
        if rng.random()<min(1,rows[i][t]/q[s0,t]):out.append(t)
        else:
            residual=np.maximum(rows[i]-q[s0],0)
            out.append(sample(rows[i] if naive else residual/residual.sum(),rng))
            return out,i
    return out+[sample(rows[-1],rng)],k

def sequence(state,n,k,rng,naive=False):
    out=[]
    while len(out)<n:
        block,_=round_step(state,min(k,n-len(out)-1),rng,naive=naive)
        out.extend(block);state=block[-1]
    return tuple(out)
def exact_paths(n=4):
    result=[]
    for path in itertools.product(range(3),repeat=n):
        pr=1.;s=0
        for t in path:pr*=P[s,t];s=t
        result.append(pr)
    return np.array(result)
def path_experiment(n=60000):
    truth=exact_paths(); results={}
    for label,k,naive in [('baseline',0,False),('exact',3,False),('incorrect',3,True)]:
        rng=np.random.default_rng(127);count=np.zeros(81,dtype=int)
        for _ in range(n):
            seq=sequence(0,4,k,rng,naive);idx=sum(t*3**(3-i) for i,t in enumerate(seq));count[idx]+=1
        freq=count/n
        results[label]={'tv':float(abs(freq-truth).sum()/2),'freq':freq.tolist()}
    return {'n_per_method':n,'truth':truth.tolist(),'methods':results}
def cost(k):return 1 if k==0 else 1+.15*k+.025*k*k

def expected(a,k):return sum(a**i for i in range(k+1))
def choose(a):return max(range(13),key=lambda k:expected(a,k)/cost(k))
def routing_experiment(n=120000):
    rng=np.random.default_rng(42);regime=rng.integers(0,3,n);a=np.array([.12,.60,.92])[regime];u=rng.random((n,12));prefix=np.cumprod(u<a[:,None],axis=1); noisy=np.clip(a+rng.normal(0,.13,n),0,1)
    ks={f'fixed_{k}':np.full(n,k) for k in range(13)};ks['adaptive']=np.array([choose(x) for x in noisy]);ks['oracle']=np.array([choose(x) for x in a]);res={}
    for label,k in ks.items():
        accepted=(prefix*(np.arange(12)[None,:]<k[:,None])).sum(axis=1);c=np.array([cost(int(x)) for x in k]);res[label]={'speedup':float((accepted+1).sum()/c.sum()),'mean_k':float(k.mean()),'accepted_per_proposed':float(accepted.sum()/max(k.sum(),1))}
    return {'n_rounds':n,'regime_acceptance':[.12,.60,.92],'proxy_noise_sd':.13,'methods':res}
def main():
    r={'paths':path_experiment(),'routing':routing_experiment()};(ROOT/'results.json').write_text(json.dumps(r,indent=2));print(json.dumps({'paths':{k:v['tv'] for k,v in r['paths']['methods'].items()},'routing':r['routing']},indent=2))
if __name__=='__main__':main()
