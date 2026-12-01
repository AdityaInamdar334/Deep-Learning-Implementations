import itertools, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).parent

def states(n): return np.array(list(itertools.product([0,1],repeat=n)))
def collider():
    s=states(3); a,b,c=s.T
    pc=np.where((a+b)>0,.95,.01)
    p=np.where(a,.1,.9)*np.where(b,.1,.9)*np.where(c,pc,1-pc)
    def q(mask): return float(p[mask & (a==1)].sum()/p[mask].sum())
    return {'prior':q(np.ones(len(s),bool)), 'alarm':q(c==1), 'alarm_other_cause':q((c==1)&(b==1))}
def chain(n, evidence):
    # symmetric binary transition, uniform initial distribution
    T=np.array([[.9,.1],[.1,.9]])
    m=np.ones(2)*.5
    for i in range(n):
        if i: m=m@T
        if i in evidence: m=m*np.eye(2)[evidence[i]]
    return m/m.sum()
def ising(beta,steps=2500,seed=42):
    rng=np.random.default_rng(seed); n=8; s=2*states(n)-1
    energy=-beta*(s*np.roll(s,-1,axis=1)).sum(1)
    p=np.exp(-energy); p/=p.sum()
    x=np.ones(n,dtype=int); hist=[]; mags=[]
    for t in range(steps):
        for i in rng.permutation(n):
            prob=1/(1+np.exp(-2*beta*(x[(i-1)%n]+x[(i+1)%n])))
            x[i]=1 if rng.random()<prob else -1
        mags.append(x.mean())
        if t>=500: hist.append(int(((x+1)//2)@ (2**np.arange(n-1,-1,-1))))
    empirical=np.bincount(hist,minlength=len(s))/len(hist)
    return {'tv':float(abs(empirical-p).sum()/2),'exact_magnetization':float(p@s.mean(1)), 'sample_magnetization':float(np.mean(mags[500:])), 'trace':mags}
def rbm(seed=42):
    torch.manual_seed(seed); torch.set_num_threads(1)
    # two binary modes, with independent bit corruption
    base=torch.tensor([[1.,1.,1.,0.,0.,0.],[0.,0.,0.,1.,1.,1.]])
    def data(n):
        x=base[torch.randint(2,(n,))]; return torch.where(torch.rand_like(x)<.08,1-x,x)
    train,test=data(4000),data(1000)
    W=nn.Parameter(.1*torch.randn(6,4)); b=nn.Parameter(torch.zeros(6)); c=nn.Parameter(torch.zeros(4))
    opt=torch.optim.Adam([W,b,c],lr=.03); allv=torch.tensor(states(6),dtype=torch.float32)
    def free(v): return -(v@b)-F.softplus(v@W+c).sum(1)
    def nll(v): return (free(v)+torch.logsumexp(-free(allv),0)).mean()
    initial=nll(test).item(); losses=[]
    for _ in range(160):
        loss=nll(train); opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
    with torch.no_grad():
        p=torch.softmax(-free(allv),0); x=torch.bernoulli(torch.full((1024,6),.5));
        for _ in range(100):
            h=torch.bernoulli(torch.sigmoid(x@W+c)); x=torch.bernoulli(torch.sigmoid(h@W.T+b))
        idx=(x@torch.tensor([32.,16.,8.,4.,2.,1.])).long(); emp=torch.bincount(idx,minlength=64)/len(x)
        independent= train.mean(0).clamp(.001,.999); baseline=F.binary_cross_entropy(independent.expand_as(test),test,reduction='sum').item()/len(test)
        return {'initial_nll':initial,'test_nll':nll(test).item(),'independent_nll':baseline,'gibbs_tv':(p-emp).abs().sum().item()/2,'loss':losses,'probabilities':p.tolist(),'samples':x[:24].tolist()}
def mixture():
    # common hidden cause, two conditionally independent sensors
    p=.2; a=.9; b=.1
    def evidence(x,y): return p*(a if x else 1-a)*(a if y else 1-a)+(1-p)*(b if x else 1-b)*(b if y else 1-b)
    return {'p_both':evidence(1,1),'p_one':p*a+(1-p)*b,'posterior_both':p*a*a/evidence(1,1)}
def save(name): plt.tight_layout(); plt.savefig(ROOT/'figures'/f'{name}.png',dpi=180); plt.close()
def main():
    r={'collider':collider(),'chain_100':chain(100,{0:1}).tolist(),'chain_5':chain(5,{0:1}).tolist(),'ising':{str(b):ising(b) for b in [.3,1.5,3.]},'rbm':rbm(),'mixture':mixture()}
    (ROOT/'results'/'results.json').write_text(json.dumps(r,indent=2)); print(json.dumps({**r,'ising':{k:{a:b for a,b in v.items() if a!='trace'} for k,v in r['ising'].items()},'rbm':{k:v for k,v in r['rbm'].items() if k not in ['loss','probabilities','samples']}},indent=2))
    n=np.arange(2,101); plt.plot(n,np.log2(2.**n-1),label='Full joint'); plt.plot(n,np.log2(1+2*(n-1)),label='Binary chain'); plt.xlabel('Variables');plt.ylabel('log2 free parameters');plt.legend();plt.title('The price of ignoring structure');save('scaling')
    plt.bar(['Prior','Alarm','Alarm + other cause'],list(r['collider'].values()));plt.ylabel('P(cause A)');plt.title('Explaining away');save('collider')
    for k,v in r['ising'].items(): plt.plot(v['trace'],label=f'beta={k}',alpha=.7)
    plt.xlabel('Gibbs sweep');plt.ylabel('Mean spin');plt.legend();plt.title('Mixing can become difficult');save('gibbs')
    plt.plot(r['rbm']['loss']);plt.xlabel('Optimization step');plt.ylabel('Train NLL (nats/example)');plt.title('Exact maximum likelihood: tiny RBM');save('rbm_loss')
    plt.imshow(r['rbm']['samples'],aspect='auto',cmap='gray',vmin=0,vmax=1);plt.xlabel('Visible bit');plt.ylabel('Generated example');plt.title('RBM block Gibbs samples');save('rbm_samples')
    plt.plot(range(1,101),[chain(i,{0:1})[1] for i in range(1,101)]);plt.xlabel('Chain length');plt.ylabel('P(last=1 | first=1)');plt.title('Evidence weakens along a Markov chain');save('chain')
if __name__=='__main__': main()
