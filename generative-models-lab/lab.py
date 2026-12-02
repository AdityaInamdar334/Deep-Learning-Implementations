"""Five generative models on an identical eight-component Gaussian mixture."""
import math,json,argparse
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).parent
C=torch.tensor([[2*math.cos(i*math.pi/4),2*math.sin(i*math.pi/4)] for i in range(8)])
def data(n): return C[torch.randint(8,(n,))]+.12*torch.randn(n,2)
def net(a,b): return nn.Sequential(nn.Linear(a,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,b))
class VAE(nn.Module):
    def __init__(self):
        super().__init__(); self.enc=net(2,4); self.dec=net(2,2)
    def loss(self,x):
        mu,lv=self.enc(x).chunk(2,1); lv=lv.clamp(-8,4)
        z=mu+torch.exp(lv/2)*torch.randn_like(mu)
        return ((self.dec(z)-x).square().sum(1)/(2*.15**2)+.5*(mu.square()+lv.exp()-1-lv).sum(1)).mean()
    def sample(self,n): return self.dec(torch.randn(n,2))+.15*torch.randn(n,2)
class Flow(nn.Module):
    def __init__(self): super().__init__(); self.v=net(3,2)
    def loss(self,x):
        z=torch.randn_like(x); t=torch.rand(len(x),1); xt=(1-t)*z+t*x
        return F.mse_loss(self.v(torch.cat([xt,t],1)),x-z)
    def sample(self,n,steps=40):
        x=torch.randn(n,2)
        for i in range(steps):
            t=torch.full((n,1),i/steps); x=x+self.v(torch.cat([x,t],1))/steps
        return x
class Diffusion(nn.Module):
    def __init__(self):
        super().__init__(); self.eps=net(3,2); self.T=100
        self.register_buffer('beta',torch.linspace(.001,.1,self.T)); self.register_buffer('abar',(1-self.beta).cumprod(0))
    def loss(self,x):
        i=torch.randint(self.T,(len(x),)); a=self.abar[i,None]; e=torch.randn_like(x)
        xt=a.sqrt()*x+(1-a).sqrt()*e
        return F.mse_loss(self.eps(torch.cat([xt,i[:,None]/(self.T-1)],1)),e)
    def sample(self,n):
        x=torch.randn(n,2)
        for i in reversed(range(self.T)):
            b=self.beta[i]; a=self.abar[i]; e=self.eps(torch.cat([x,torch.full((n,1),i/(self.T-1))],1))
            x=(x-b/(1-a).sqrt()*e)/(1-b).sqrt()
            if i: x=x+(b*(1-self.abar[i-1])/(1-a)).sqrt()*torch.randn_like(x)
        return x
class GAN(nn.Module):
    def __init__(self): super().__init__(); self.g=net(2,2); self.d=net(2,1)
    def sample(self,n): return self.g(torch.randn(n,2))
class Coupling(nn.Module):
    def __init__(self): super().__init__(); self.st=net(1,2)
    def forward(self,x,reverse=False):
        a,b=x.chunk(2,1); s,t=self.st(a).chunk(2,1); s=1.5*torch.tanh(s)
        if reverse: return torch.cat([a,(b-t)*torch.exp(-s)],1),-s[:,0]
        return torch.cat([a,b*torch.exp(s)+t],1),s[:,0]
class RealNVP(nn.Module):
    def __init__(self): super().__init__(); self.blocks=nn.ModuleList([Coupling() for _ in range(6)])
    def transform(self,x,reverse=False):
        ld=torch.zeros(len(x))
        if reverse:
            for b in reversed(self.blocks): x,d=b(x.flip(1),True); ld+=d
        else:
            for b in self.blocks: x,d=b(x); x=x.flip(1); ld+=d
        return x,ld
    def loss(self,x):
        z,ld=self.transform(x,True); return (.5*z.square().sum(1)+math.log(2*math.pi)-ld).mean()
    def sample(self,n): return self.transform(torch.randn(n,2))[0]
def metrics(x,ref):
    dist=torch.cdist(x,C); d,i=dist.min(1); counts=torch.bincount(i,minlength=8).float()/len(x)
    good=d<.36; hits=torch.bincount(i[good],minlength=8)
    angles=torch.arange(64)*math.pi/64; dirs=torch.stack([angles.cos(),angles.sin()]);
    sw=((x@dirs).sort(0).values-(ref@dirs).sort(0).values).abs().mean()
    return dict(near=float(good.float().mean()),coverage=int((hits>=10).sum()),mode_tv=float((counts-.125).abs().sum()/2),sliced_w1=float(sw),mode_counts=counts.tolist())
def run(steps,seeds):
    torch.set_num_threads(1); results=[]; samples={}; curves={}; (ROOT/'figures').mkdir(exist_ok=True)
    for seed in seeds:
        torch.manual_seed(seed+1000); train=data(12000); ref=data(2048)
        if seed==seeds[0]: first_ref=ref.numpy()
        for cls in [VAE,GAN,RealNVP,Diffusion,Flow]:
            torch.manual_seed(seed); m=cls(); opt=torch.optim.Adam(m.parameters(),lr=.001); history=[]
            if cls==GAN: go=torch.optim.Adam(m.g.parameters(),lr=.001); do=torch.optim.Adam(m.d.parameters(),lr=.001)
            for j in range(steps):
                x=train[torch.randint(len(train),(128,))]
                if cls==GAN:
                    do.zero_grad(); dl=F.softplus(-m.d(x)).mean()+F.softplus(m.d(m.sample(len(x)).detach())).mean(); dl.backward(); do.step()
                    go.zero_grad(); loss=F.softplus(-m.d(m.sample(len(x)))).mean(); loss.backward(); go.step()
                else:
                    opt.zero_grad(); loss=m.loss(x); loss.backward(); opt.step()
                if j%50==0: history.append(float(loss.detach()))
            with torch.no_grad():
                torch.manual_seed(seed+9000); y=m.sample(len(ref)); r=metrics(y,ref); r.update(model=cls.__name__,seed=seed); results.append(r)
                if seed==seeds[0]: samples[cls.__name__]=y.numpy(); curves[cls.__name__]=history
                if cls==Flow:
                    for n in [1,4,10,40]:
                        torch.manual_seed(seed+9000); q=metrics(m.sample(len(ref),n),ref); q.update(model='Flow steps '+str(n),seed=seed); results.append(q)
            print(cls.__name__,seed,r,flush=True)
    (ROOT/'results.json').write_text(json.dumps(results,indent=2))
    fig,axs=plt.subplots(2,3,figsize=(12,8));
    for ax,(name,points) in zip(axs.flat,[('Target',first_ref)]+list(samples.items())):
        ax.scatter(*points.T,s=4,alpha=.35); ax.set(title=name,xlim=(-3.3,3.3),ylim=(-3.3,3.3),aspect='equal')
    fig.tight_layout(); fig.savefig(ROOT/'figures/samples.png',dpi=170); plt.close(fig)
    names=list(samples); fig,axs=plt.subplots(1,3,figsize=(13,4))
    for ax,k in zip(axs,['near','mode_tv','sliced_w1']):
        a=[[r[k] for r in results if r['model']==n] for n in names]; ax.bar(names,np.mean(a,1),yerr=np.std(a,1)); ax.set_title(k); ax.tick_params(axis='x',rotation=35)
    fig.tight_layout(); fig.savefig(ROOT/'figures/metrics.png',dpi=170); plt.close(fig)
    fig,ax=plt.subplots(); ns=[1,4,10,40]; a=[[r['sliced_w1'] for r in results if r['model']==f'Flow steps {n}'] for n in ns]; ax.errorbar(ns,np.mean(a,1),yerr=np.std(a,1),marker='o'); ax.set(xlabel='Euler steps',ylabel='Sliced W1',title='Same trained flow, different solver budgets'); fig.tight_layout(); fig.savefig(ROOT/'figures/solver.png',dpi=170); plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(12,7));
    for ax,(n,h) in zip(axs.flat,curves.items()): ax.plot(np.arange(len(h))*50,h); ax.set_title(n); ax.set_xlabel('Update'); ax.set_ylabel('Own objective')
    axs.flat[-1].axis('off'); fig.tight_layout(); fig.savefig(ROOT/'figures/losses.png',dpi=170); plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--steps',type=int,default=1000); p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); a=p.parse_args(); run(a.steps,a.seeds)
