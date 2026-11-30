import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).parent

def run():
    torch.set_num_threads(1)
    X=load_digits().data.astype('float32')/16
    train,test=train_test_split(X,test_size=.25,random_state=42)
    a,b=map(torch.from_numpy,(train,test))
    noisy=(b+torch.randn(b.shape,generator=torch.Generator().manual_seed(99))*.3).clamp(0,1)
    pca=PCA(n_components=8).fit(train)
    def mse(x,y): return float(np.mean((np.asarray(x)-np.asarray(y))**2))
    results={'PCA':[{'clean':mse(pca.inverse_transform(pca.transform(test)),test),'noisy':mse(pca.inverse_transform(pca.transform(noisy.numpy())),test)}], 'Identity':[{'clean':0.,'noisy':mse(noisy,b)}]}
    examples={}
    for name in ['Bottleneck','Denoising','Sparse','Contractive']:
        results[name]=[]
        for seed in [0,1,2]:
            torch.manual_seed(seed)
            k=96 if name=='Sparse' else 8
            enc=nn.Sequential(nn.Linear(64,64),nn.Tanh(),nn.Linear(64,k),nn.ReLU())
            dec=nn.Sequential(nn.Linear(k,64),nn.ReLU(),nn.Linear(64,64),nn.Sigmoid())
            opt=torch.optim.Adam(list(enc.parameters())+list(dec.parameters()),lr=.003)
            for epoch in range(65):
                for idx in torch.randperm(len(a)).split(128):
                    x=a[idx]; u=(x+torch.randn_like(x)*.3).clamp(0,1) if name=='Denoising' else x
                    u=u.detach().requires_grad_(name=='Contractive'); h=enc(u); loss=(dec(h)-x).square().mean()
                    if name=='Sparse': loss=loss+.005*h.abs().mean()
                    if name=='Contractive':
                        v=torch.randint(0,2,h.shape).float()*2-1
                        jv=torch.autograd.grad((h*v).sum(),u,create_graph=True)[0]
                        loss=loss+.001*jv.square().sum(1).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                r=dec(enc(b)); rn=dec(enc(noisy)); results[name].append({'clean':mse(r,b),'noisy':mse(rn,b),'zero_fraction':float((enc(b)==0).float().mean())})
                if seed==0: examples[name]=rn.numpy()[:8]
    summary={k:{m:float(np.mean([r[m] for r in v])) for m in v[0]} for k,v in results.items()}
    (ROOT/'results.json').write_text(json.dumps({'runs':results,'means':summary,'torch':torch.__version__},indent=2)); print(json.dumps(summary,indent=2))
    (ROOT/'figures').mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(9,4)); names=list(summary); x=np.arange(len(names)); ax.bar(x-.18,[summary[n]['clean'] for n in names],.36,label='Clean'); ax.bar(x+.18,[summary[n]['noisy'] for n in names],.36,label='Corrupted'); ax.set_xticks(x,names,rotation=20); ax.set_ylabel('Test pixel MSE'); ax.legend(); fig.tight_layout(); fig.savefig(ROOT/'figures/errors.png',dpi=180); plt.close(fig)
    rows={'Clean target':test[:8],'Corrupted input':noisy.numpy()[:8],**examples}; fig,axs=plt.subplots(len(rows),8,figsize=(9,6));
    for i,(name,arr) in enumerate(rows.items()):
        for j,im in enumerate(arr):
            axs[i,j].imshow(im.reshape(8,8),cmap='gray',vmin=0,vmax=1); axs[i,j].set_xticks([]); axs[i,j].set_yticks([])
            if j==0: axs[i,j].set_ylabel(name,rotation=0,ha='right',va='center',fontsize=8)
    fig.subplots_adjust(left=.22,wspace=.08,hspace=.08); fig.savefig(ROOT/'figures/reconstructions.png',dpi=180); plt.close(fig)
if __name__=='__main__': run()
