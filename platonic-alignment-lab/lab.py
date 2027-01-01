"""Synthetic representation agreement: independent Gaussian null and shared class/private detail."""
import json, platform
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def gram(x):
    z=x-x.mean(axis=0)
    return z@z.T

def cka(k,l):
    return float(np.sum(k*l)/(np.linalg.norm(k)*np.linalg.norm(l)))

def neighbors(x,k):
    d=((x[:,None,:]-x[None,:,:])**2).sum(-1)
    np.fill_diagonal(d,np.inf)
    return np.argsort(d,axis=1)[:,:k]

def overlap(a,b):
    return np.mean([len(set(x)&set(y))/len(x) for x,y in zip(a,b)])

def procrustes(x,y):
    mx,my=x.mean(0),y.mean(0)
    u,_,vt=np.linalg.svd((x-mx).T@(y-my),full_matrices=False)
    return u@vt,mx,my

def null_trial(seed,width,n=128,perms=40):
    rng=np.random.default_rng(seed)
    k,l=gram(rng.normal(size=(n,width))),gram(rng.normal(size=(n,width)))
    observed=cka(k,l)
    shuffled=[]
    for _ in range(perms):
        p=rng.permutation(n)
        shuffled.append(cka(k,l[np.ix_(p,p)]))
    null=float(np.mean(shuffled))
    return [observed,null,observed-null]

def cluster_trial(seed,shared):
    rng=np.random.default_rng(seed)
    classes=8; m=64; n=classes*m
    labels=np.repeat(np.arange(classes),m)
    # Common discrete class signal, with either shared or independent continuous detail.
    centers=4*np.eye(classes)
    detail=rng.normal(size=(n,8))
    x=np.c_[centers[labels],detail]
    y0=np.c_[centers[labels],detail if shared else rng.normal(size=(n,8))]
    q,_=np.linalg.qr(rng.normal(size=(16,16)))
    y=y0@q
    train=np.concatenate([rng.permutation(np.where(labels==j)[0])[:32] for j in range(classes)])
    test=np.setdiff1d(np.arange(n),train)
    xx,yy=x[test],y[test]; lab=labels[test]
    a,b=neighbors(xx,5),neighbors(yy,5)
    r,mx,my=procrustes(x[train],y[train])
    mapped=(xx-mx)@r+my
    pred=((mapped[:,None,:]-yy[None,:,:])**2).sum(-1).argmin(1)
    return [cka(gram(xx),gram(yy)), overlap(a,b),float((lab[pred]==lab).mean()),float((pred==np.arange(len(test))).mean())]

def main():
    seeds=[42,43,44]; widths=[8,32,128,512,2048]
    null={str(d):[null_trial(s,d) for s in seeds] for d in widths}
    clusters={str(shared):[cluster_trial(s,shared) for s in seeds] for shared in [True,False]}
    results={"seeds":seeds,"null_n":128,"permutations":40,"null_metrics":["raw_cka","mean_permuted_cka","difference"],"null":null,"cluster_n_train":256,"cluster_n_test":256,"cluster_k":5,"cluster_metrics":["cka","neighbor_overlap","class_retrieval","exact_retrieval"],"clusters":clusters,"environment":{"python":platform.python_version(),"numpy":np.__version__,"matplotlib":matplotlib.__version__}}
    out=Path("results"); out.mkdir(exist_ok=True); (out/"results.json").write_text(json.dumps(results,indent=2))
    for key,c in [("null",null),("clusters",clusters)]:
        for name,value in c.items(): print(key,name,"mean",np.mean(value,0).round(5),"SD",np.std(value,0,ddof=1).round(5))
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    means=np.array([np.mean(null[str(d)],0) for d in widths])
    axes[0].plot(widths,means[:,0],'-o',label="Observed CKA")
    axes[0].plot(widths,means[:,1],'--s',label="Permutation null")
    axes[0].set_xscale('log',base=2); axes[0].set_xticks(widths,widths)
    axes[0].set(xlabel="Embedding width",ylabel="Centered kernel alignment",ylim=(0,1.02),title="Independent random features")
    axes[0].legend(); axes[0].grid(alpha=.2)
    pos=np.arange(4)
    for j,shared in enumerate([True,False]):
        vals=np.array(clusters[str(shared)])
        axes[1].bar(pos+(j-.5)*.35,vals.mean(0),.35,yerr=vals.std(0,ddof=1),label="Shared detail" if shared else "Private detail")
    axes[1].set_xticks(pos,["CKA","kNN overlap","Class retrieval","Exact retrieval"],rotation=15)
    axes[1].set(ylim=(0,1.08),title="Common classes, different instance details")
    axes[1].legend(); fig.tight_layout(); fig.savefig(out/"alignment.png",dpi=180)
if __name__=="__main__":main()
