"""Matched bottleneck comparison, frozen linear probes, noise sweep."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).parent

def run():
    torch.set_num_threads(1)
    X,y=load_digits(return_X_y=True); X=X.astype('float32')/16
    a,b,ya,yb=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    A,B=map(torch.from_numpy,(a,b)); levels=[0,.15,.3,.5]; rng=torch.Generator().manual_seed(99); noise=torch.randn(B.shape,generator=rng)
    inputs=[(B+s*noise).clamp(0,1) for s in levels]; rows=[]
    def evaluate(name,seed,encode,decode):
        z=encode(A); probe=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000)).fit(z,ya)
        rows.append(dict(model=name,seed=seed,mse=[float(np.mean((decode(encode(u))-b)**2)) for u in inputs],accuracy=[float(probe.score(encode(u),yb)) for u in inputs]))
    p=PCA(n_components=8).fit(a); evaluate('PCA',42,lambda x:p.transform(x.numpy()),p.inverse_transform)
    evaluate('Pixels',42,lambda x:x.numpy(),lambda x:x)
    for seed in range(3):
        for name in ['Clean AE','Denoising AE','Sparse AE (8)','Masked AE']:
            torch.manual_seed(seed)
            enc=nn.Sequential(nn.Linear(64,64),nn.Tanh(),nn.Linear(64,8),nn.ReLU()); dec=nn.Sequential(nn.Linear(8,64),nn.ReLU(),nn.Linear(64,64),nn.Sigmoid()); opt=torch.optim.Adam(list(enc.parameters())+list(dec.parameters()),lr=.003)
            for epoch in range(65):
                for idx in torch.randperm(len(A)).split(128):
                    x=A[idx]; u=x
                    if name=='Denoising AE': u=(x+.3*torch.randn_like(x)).clamp(0,1)
                    if name=='Masked AE': u=x*(torch.rand_like(x)>.3)
                    z=enc(u); loss=(dec(z)-x).square().mean()
                    if name=='Sparse AE (8)': loss=loss+.005*z.abs().mean()
                    opt.zero_grad(); loss.backward(); opt.step()
            evaluate(name,seed,lambda x:enc(x).detach().numpy(),lambda z:dec(torch.from_numpy(z)).detach().numpy())
    means={n:{k:np.mean([r[k] for r in rows if r['model']==n],axis=0).tolist() for k in ['mse','accuracy']} for n in dict.fromkeys(r['model'] for r in rows)}
    (ROOT/'probe_results.json').write_text(json.dumps(dict(noise=levels,runs=rows,means=means),indent=2)); print(json.dumps(means,indent=2))
    for k in ['mse','accuracy']:
        fig,ax=plt.subplots(figsize=(8,4.5))
        for n,v in means.items(): ax.plot(levels,v[k],marker='o',label=n)
        ax.set(xlabel='Gaussian noise standard deviation (before clipping)',ylabel='Pixel MSE' if k=='mse' else 'Frozen linear probe accuracy'); ax.legend(); fig.tight_layout(); fig.savefig(ROOT/'figures'/f'probe_{k}.png',dpi=180); plt.close(fig)
if __name__=='__main__': run()
