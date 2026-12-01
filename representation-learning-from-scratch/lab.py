import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).parent

def augment(x):
    return (x*(.7+.6*torch.rand(len(x),1))+.12*torch.randn_like(x)).clamp(0,1)

def contrastive(a,b,tau=.2):
    z=F.normalize(torch.cat([a,b]),dim=1); n=len(a)
    logits=(z@z.T/tau).masked_fill(torch.eye(2*n,dtype=torch.bool),float('-inf'))
    return F.cross_entropy(logits,(torch.arange(2*n)+n)%(2*n))

def probe(a,b,y,t,idx):
    return float(LogisticRegression(max_iter=1000,C=10).fit(a[idx],y[idx]).score(b,t))

def run(seed):
    rng=np.random.default_rng(seed); torch.manual_seed(seed)
    X,y=load_digits(return_X_y=True); X=X.astype('float32')/16
    a,b,y,t=train_test_split(X,y,test_size=.3,stratify=y,random_state=42)
    x,xt=map(torch.from_numpy,(a,b)); features={'pixels':(a,b)}
    p=PCA(32).fit(a); features['pca']=(p.transform(a),p.transform(b))
    for name in ['random','autoencoder','denoising','contrastive']:
        torch.manual_seed(seed)
        enc=nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Linear(128,32))
        dec=nn.Sequential(nn.Linear(32,128),nn.ReLU(),nn.Linear(128,64),nn.Sigmoid())
        head=nn.Sequential(nn.Linear(32,64),nn.ReLU(),nn.Linear(64,32))
        opt=torch.optim.Adam(list(enc.parameters())+list(dec.parameters())+list(head.parameters()),lr=.002)
        if name!='random':
            for epoch in range(35):
                for ids in torch.randperm(len(x)).split(128):
                    v=x[ids]
                    if name=='contrastive': loss=contrastive(head(enc(augment(v))),head(enc(augment(v))))
                    else: loss=F.mse_loss(dec(enc(augment(v) if name=='denoising' else v)),v)
                    opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): features[name]=(enc(x).numpy(),enc(xt).numpy())
    pools=[rng.permutation(np.flatnonzero(y==c)) for c in range(10)]
    scores={m:{str(k):probe(u,v,y,t,np.concatenate([p[:k] for p in pools])) for k in [1,5,20,80]} for m,(u,v) in features.items()}
    n=6000; nuisance=rng.uniform(0,1,(n,1)); labels=rng.integers(0,2,n)
    image=np.concatenate([np.repeat(nuisance,63,axis=1),.2*labels[:,None]],axis=1)
    sal={}
    for name,w in [('ordinary',1),('weighted',30)]:
        weights=np.ones(64); weights[-1]=w; p=PCA(1).fit(image[:4000]*weights); z=p.transform(image*weights); rec=p.inverse_transform(z[4000:])/weights
        sal[name]={'accuracy':probe(z[:4000],z[4000:],labels[:4000],labels[4000:],np.arange(4000)),'mse':float(np.mean((rec-image[4000:])**2)),'marker_mse':float(np.mean((rec[:,-1]-image[4000:,-1])**2)),'variance':float(p.explained_variance_ratio_[0])}
    def data(n,match):
        yy=rng.integers(0,2,n); shape=2*yy-1+rng.normal(0,1.1,n); color=np.where(rng.random(n)<match,2*yy-1,1-2*yy); return np.column_stack([shape,color]),yy
    u,l=data(3000,.98); v,r=data(3000,.02); iid,li=data(3000,.98)
    clf=LogisticRegression().fit(u,l); inv=LogisticRegression().fit(u[:,:1],l); aug=LogisticRegression().fit(np.concatenate([u,u*[1,-1]]),np.tile(l,2))
    shift={'shortcut_iid':clf.score(iid,li),'shortcut_shift':clf.score(v,r),'shape_shift':inv.score(v[:,:1],r),'augmented_shift':aug.score(v,r)}
    return {'seed':seed,'scores':scores,'salience':sal,'shift':shift},features,t

def main():
    torch.set_num_threads(1); runs=[]
    for s in [11,22,33]:
        r,features,t=run(s); runs.append(r); print('finished seed',s,flush=True)
    avg={m:{k:float(np.mean([r['scores'][m][k] for r in runs])) for k in ['1','5','20','80']} for m in runs[0]['scores']}
    sal={m:{k:float(np.mean([r['salience'][m][k] for r in runs])) for k in runs[0]['salience'][m]} for m in ['ordinary','weighted']}
    shift={k:float(np.mean([r['shift'][k] for r in runs])) for k in runs[0]['shift']}
    x=np.array([[a,b,c,d] for a in range(2) for b in range(2) for c in range(2) for d in range(2)]); y=x@[2,3,5,7]; tr=~((x[:,0]==1)&(x[:,1]==1)); o=np.eye(16)
    composition={m:float(np.abs(LinearRegression().fit(z[tr],y[tr]).predict(z[~tr])-y[~tr]).mean()) for m,z in [('attributes',x),('onehot',o)]}
    out={'runs':runs,'mean_probe':avg,'salience':sal,'shift':shift,'composition_mae':composition}; (R/'results/results.json').write_text(json.dumps(out,indent=2))
    def save(n): plt.tight_layout(); plt.savefig(R/'figures'/n,dpi=200); plt.close()
    plt.figure(figsize=(8,4.5))
    for m,v in avg.items(): plt.plot([1,5,20,80],list(v.values()),marker='o',label=m)
    plt.xscale('log'); plt.xlabel('Labels per class'); plt.ylabel('Held-out accuracy'); plt.legend(ncol=2); plt.title('Frozen representations: three-seed mean'); save('label_efficiency.png')
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,m in zip(axes,['pixels','autoencoder','contrastive']):
        u,v=features[m]; p=PCA(2).fit(u); z=p.transform(v); ax.scatter(z[:,0],z[:,1],c=t,s=8,cmap='tab10'); ax.set_title(m); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle('Held-out digits: train-fitted PCA (seed 33)'); save('embedding_geometry.png')
    plt.figure(figsize=(7,4)); plt.bar(['Ordinary PCA','Weighted PCA'],[sal[m]['accuracy'] for m in sal]); plt.ylim(0,1.05); plt.ylabel('Marker classification accuracy'); plt.title('Reconstruction objective selects what matters'); save('salience.png')
    plt.figure(figsize=(8,4)); plt.bar(['Shortcut IID','Shortcut shift','Shape shift','Augmented shift'],list(shift.values())); plt.ylim(0,1.05); plt.ylabel('Accuracy'); plt.title('A label-preserving intervention changes transfer'); save('shortcut.png')
    x=np.linspace(0,1,1000); z=x.copy(); plt.figure(figsize=(8,4))
    for i in range(1,5):
        z=2*np.maximum(z,0)-4*np.maximum(z-.5,0)+2*np.maximum(z-1,0); plt.plot(x,z+i*1.2,label=f'{i} compositions')
    plt.yticks([]); plt.xlabel('Input'); plt.legend(); plt.title('Depth creates repeated piecewise-linear structure'); save('depth.png')
    print(json.dumps({k:v for k,v in out.items() if k!='runs'},indent=2))
if __name__=='__main__': main()
