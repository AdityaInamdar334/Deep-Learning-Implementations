import numpy as np
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).parent

def fit(x,y):
    a,b=x.mean(0),y.mean(0)
    xc,yc=x-a,y-b
    u,_,vt=np.linalg.svd(xc.T@yc,full_matrices=False)
    return a,b,u@vt,np.linalg.norm(yc)/np.linalg.norm(xc)

def apply(x,m):
    a,b,r,s=m
    return (x-a)@r*s+b

def run(seed=42):
    rng=np.random.default_rng(seed); d=16; n=1200
    z=rng.normal(size=(n,d)); Q=[np.linalg.qr(rng.normal(size=(d,d)))[0] for _ in range(3)]
    W=rng.normal(size=(d,8)); labels=(z@W).argmax(1)
    X=[z@q*s+rng.normal(size=d) for q,s in zip(Q,[1.,1.7,.7])]
    train=slice(0,800); test=slice(800,None)
    ab=fit(X[0][train],X[1][train]); bc=fit(X[1][train],X[2][train]); ac=fit(X[0][train],X[2][train]); sh=fit(X[0][train],rng.permutation(X[1][train]));
    def score(y,k):
        s=[1.,1.7,.7][k]; center=(X[k]-z@Q[k]*s).mean(0)
        return float(np.mean(((y-center)@Q[k].T/s@W).argmax(1)==labels[test]))
    out={'seed':seed,'test_count':400,'native':score(X[1][test],1),'raw':score(X[0][test],1),'aligned':score(apply(X[0][test],ab),1),'shuffled':score(apply(X[0][test],sh),1),'direct':score(apply(X[0][test],ac),2),'chained':score(apply(apply(X[0][test],ab),bc),2),'aligned_rmse':float(np.sqrt(np.mean((apply(X[0][test],ab)-X[1][test])**2)))}
    # Mismatch: recipient uses a feature absent from donor.
    hidden=rng.normal(size=n); out['missing_feature_native']=float(np.mean((hidden[test]>0)==(hidden[test]>0)))
    out['missing_feature_transfer']=float(np.mean((z[test,0]>0)==(hidden[test]>0)))
    return out

if __name__=='__main__':
    results=[run(s) for s in [11,22,33,42,55]]
    mean={k:float(np.mean([r[k] for r in results])) for k in results[0] if k not in ['seed','test_count']}
    (ROOT/'results.json').write_text(json.dumps({'runs':results,'mean':mean},indent=2))
    keys=['native','raw','aligned','shuffled','direct','chained','missing_feature_transfer']; plt.figure(figsize=(10,4.8)); plt.bar(keys,[mean[k]*100 for k in keys]); plt.ylabel('Held-out accuracy (%)'); plt.ylim(0,105); plt.xticks(rotation=25,ha='right'); plt.title('Synthetic coordinate-alignment experiment (5 seeds)'); plt.tight_layout(); plt.savefig(ROOT/'figures'/'transfer.png',dpi=180); plt.close()
    print(json.dumps(mean,indent=2))
