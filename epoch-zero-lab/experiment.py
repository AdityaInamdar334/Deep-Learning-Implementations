"""A deliberately small, exact view-invariance experiment. No GPU or models."""
import argparse, csv, json, platform
from pathlib import Path
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression

D, K = 8, 4

def make_views(rng, n, keep):
    """Gaussian examples with two independent augmented views of selected coordinates."""
    x = rng.normal(size=(n,D))
    a, b = x.copy(), x.copy()
    drop = sorted(set(range(D))-set(keep))
    a[:,drop] = rng.normal(size=(n,len(drop)))
    b[:,drop] = rng.normal(size=(n,len(drop)))
    # Tiny measurement noise avoids a perfectly singular difference matrix.
    a += rng.normal(0,.03,a.shape)
    b += rng.normal(0,.03,b.shape)
    return a, b

def invariant_projection(a,b,k=K):
    """Exact minimizer of mean ||(a-b) W||² subject to W.T W=I."""
    delta = a-b
    C = delta.T @ delta / len(delta)
    eigenvalues, eigenvectors = np.linalg.eigh(C)
    return eigenvectors[:,:k], eigenvalues[:k]

def accuracy(xtrain, ytrain, xtest, ytest, W):
    clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
    clf.fit(xtrain @ W,ytrain)
    return float(clf.score(xtest @ W,ytest))

def run(seed, n_pairs, n_train, n_test):
    rng=np.random.default_rng(seed)
    a,b=make_views(rng,n_pairs,[0,1,2,3])
    c,d=make_views(rng,n_pairs,[0,1,4,5])
    Wdrop,_=invariant_projection(a,b)
    Wkeep,_=invariant_projection(c,d)
    W0,_=np.linalg.qr(rng.normal(size=(D,K)),mode="reduced")
    xtrain=rng.normal(size=(n_train,D))
    xtest=rng.normal(size=(n_test,D))
    rows=[]
    for name,W in [('raw',np.eye(D)),('random',W0),('learned_drop_detail',Wdrop),('learned_keep_detail',Wkeep)]:
        acc_signal=accuracy(xtrain,xtrain[:,0]>0,xtest,xtest[:,0]>0,W)
        acc_detail=accuracy(xtrain,xtrain[:,4]>0,xtest,xtest[:,4]>0,W)
        # Row-norm squared equals ||projection of the coordinate basis vector||².
        rows.append(dict(seed=seed,method=name,features=W.shape[1],signal_acc=acc_signal,detail_acc=acc_detail,detail_retained=float(np.sum(W[4]**2)),drop_view_loss=float(np.mean(np.sum(((a-b)@W)**2,axis=1))),keep_view_loss=float(np.mean(np.sum(((c-d)@W)**2,axis=1)))))
    return rows

def main(args):
    rows=[r for seed in args.seeds for r in run(seed,args.pairs,args.train,args.test)]
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    with (out/'per_seed.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    metrics=['signal_acc','detail_acc','detail_retained','drop_view_loss','keep_view_loss']
    summary=[]
    for name in dict.fromkeys(r['method'] for r in rows):
        group=[r for r in rows if r['method']==name]
        entry={'method':name,'features':group[0]['features']}
        for key in metrics:
            vals=np.array([r[key] for r in group]);entry[key+'_mean']=float(vals.mean())
            entry[key+'_sd']=float(vals.std(ddof=1)) if len(vals)>1 else 0.
        summary.append(entry)
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    meta={'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__,'platform':platform.platform(),'seeds':args.seeds,'pairs_per_seed_per_augmentation':args.pairs,'probe_train':args.train,'probe_test':args.test,'embedding_width':K,'input_width':D}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    for r in summary: print(r['method'],f"signal {100*r['signal_acc_mean']:.2f}% ± {100*r['signal_acc_sd']:.2f}", f"detail {100*r['detail_acc_mean']:.2f}% ± {100*r['detail_acc_sd']:.2f}",f"drop loss {r['drop_view_loss_mean']:.5f}",f"detail energy {r['detail_retained_mean']:.5f}")

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44,45,46])
    p.add_argument('--pairs',type=int,default=8000)
    p.add_argument('--train',type=int,default=2000)
    p.add_argument('--test',type=int,default=2000)
    p.add_argument('--out',default='results')
    main(p.parse_args())
