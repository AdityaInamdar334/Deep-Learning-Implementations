"""CPU tutorial: compare objectives with identical encoders and frozen probes."""
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def data():
    X,y=load_digits(return_X_y=True); X=X.astype('float32')/16
    return train_test_split(X,y,test_size=.25,random_state=42,stratify=y)

def encoder():
    return nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Linear(128,16))

def augment(x):
    return (x+0.18*torch.randn_like(x)).clamp(0,1)

def contrastive(a,b,t=.2):
    z=F.normalize(torch.cat([a,b]),dim=1); n=len(a)
    logits=z@z.T/t
    logits=logits.masked_fill(torch.eye(2*n,dtype=torch.bool,device=z.device),float('-inf'))
    target=(torch.arange(2*n,device=z.device)+n)%(2*n)
    return F.cross_entropy(logits,target)

def vicreg(a,b):
    def regularize(z):
        z=z-z.mean(0); std=(z.var(0,unbiased=True)+1e-4).sqrt()
        cov=z.T@z/(len(z)-1)
        off=cov-torch.diag(torch.diag(cov))
        return F.relu(1-std).mean(),off.square().sum()/z.shape[1]
    va,ca=regularize(a); vb,cb=regularize(b)
    return 25*F.mse_loss(a,b)+25*(va+vb)/2+(ca+cb)

def train(X,kind,seed,epochs):
    seed_all(seed); enc=encoder(); dec=nn.Sequential(nn.Linear(16,128),nn.ReLU(),nn.Linear(128,64),nn.Sigmoid())
    opt=torch.optim.Adam(list(enc.parameters())+list(dec.parameters()),lr=.002)
    X=torch.tensor(X); history=[]
    for _ in range(epochs):
        losses=[]
        for ix in torch.randperm(len(X)).split(128):
            if len(ix)<2: continue
            x=X[ix]; opt.zero_grad()
            if kind=='ae': loss=F.mse_loss(dec(enc(x)),x)
            else:
                a,b=enc(augment(x)),enc(augment(x))
                if kind=='match': loss=F.mse_loss(a,b)
                elif kind=='contrastive': loss=contrastive(a,b)
                elif kind=='vicreg': loss=vicreg(a,b)
                else: raise ValueError(kind)
            loss.backward();opt.step();losses.append(loss.item())
        history.append(float(np.mean(losses)))
    return enc.eval(),history

def features(enc,X):
    with torch.no_grad(): return enc(torch.tensor(X)).numpy()

def effective_rank(z):
    s=np.linalg.svd(z-z.mean(0),compute_uv=False)**2
    if s.sum()<1e-20: return 0.
    p=s/s.sum();p=p[p>0];return float(np.exp(-(p*np.log(p)).sum()))

def label_subset(y,k,seed):
    rng=np.random.default_rng(seed)
    return np.concatenate([rng.choice(np.flatnonzero(y==c),k,replace=False) for c in np.unique(y)])

def evaluate(ztr,zte,ytr,yte,seed):
    out={}
    for k in [1,5,20,100]:
        ix=label_subset(ytr,k,1000+seed)
        clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,C=1))
        clf.fit(ztr[ix],ytr[ix]);out[str(k)]={name:float(clf.score(z,yte)) for name,z in zte.items()}
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=50);p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);a=p.parse_args();torch.set_num_threads(1)
    X,T,y,t=data();noise=np.random.default_rng(77).normal(size=T.shape).astype('float32'); tests={'clean':T,'noise':np.clip(T+.35*noise,0,1)}
    results=[]; kinds=['pixels','pca','random','ae','match','contrastive','vicreg']
    for seed in a.seeds:
        for kind in kinds:
            history=[]
            if kind=='pixels': tr=X;te=tests
            elif kind=='pca':
                model=PCA(16).fit(X);tr=model.transform(X);te={n:model.transform(x) for n,x in tests.items()}
            else:
                seed_all(seed)
                enc=encoder().eval()
                if kind!='random':enc,history=train(X,kind,seed,a.epochs)
                tr=features(enc,X);te={n:features(enc,x) for n,x in tests.items()}
            row={'seed':seed,'method':kind,'rank':effective_rank(tr),'std':float(tr.std(0).mean()),'accuracy':evaluate(tr,te,y,t,seed),'loss':history};results.append(row)
            print(seed,kind,'rank',round(row['rank'],2),'5-shot',row['accuracy']['5'],flush=True)
    out=Path('outputs');out.mkdir(exist_ok=True);(out/'results.json').write_text(json.dumps(results,indent=2))
    for condition in tests:
        fig,ax=plt.subplots(figsize=(9,5))
        for kind in kinds:
            vals=np.array([[r['accuracy'][str(k)][condition] for k in [1,5,20,100]] for r in results if r['method']==kind]);ax.plot([1,5,20,100],100*vals.mean(0),marker='o',label=kind);ax.fill_between([1,5,20,100],100*(vals.mean(0)-vals.std(0)),100*(vals.mean(0)+vals.std(0)),alpha=.09)
        ax.set(xscale='log',xlabel='Labeled examples per class',ylabel='Held-out accuracy (%)',title=f'Frozen linear probes: {condition}');ax.legend(ncol=2);fig.tight_layout();fig.savefig(out/f'{condition}.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4));ax.bar(kinds,[np.mean([r['std'] for r in results if r['method']==k]) for k in kinds]);ax.set(ylabel='Mean feature standard deviation',title='Collapse diagnostic (scale dependent)');fig.tight_layout();fig.savefig(out/'collapse.png',dpi=170);plt.close(fig)
if __name__=='__main__': main()
