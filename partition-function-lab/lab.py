import numpy as np
from scipy.special import logsumexp, expit
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
from pathlib import Path
ROOT=Path(__file__).parent
N=12
STATES=2*((np.arange(2**N)[:,None]>>np.arange(N))&1)-1

def stats(x): return (x*np.roll(x,1,axis=-1)).sum(-1)
S=stats(STATES)
def logz(beta): return logsumexp(beta*S)
def gibbs(x,beta,rng):
    x=x.copy()
    for i in rng.permutation(x.shape[1]):
        h=x[:,(i-1)%x.shape[1]]+x[:,(i+1)%x.shape[1]]
        x[:,i]=2*(rng.random(len(x))<expit(2*beta*h))-1
    return x

def ais(beta,chains,steps,rng):
    x=rng.choice([-1,1],(chains,N)); w=np.zeros(chains)
    for a,b in zip(np.linspace(0,beta,steps+1)[:-1],np.linspace(0,beta,steps+1)[1:]):
        w+=(b-a)*stats(x)
        x=gibbs(x,b,rng)
    return N*np.log(2)+logsumexp(w)-np.log(chains)
def bridge(beta,x0,x1):
    a=beta*stats(x0); b=beta*stats(x1); r=0.
    for _ in range(200):
        new=logsumexp(a-np.logaddexp(r,a))-np.log(len(a))-logsumexp(-np.logaddexp(r,b))+np.log(len(b))
        if abs(new-r)<1e-10: break
        r=new
    return N*np.log(2)+new

def fit(data,method,rng):
    target=stats(data).mean(); b=.1; persistent=rng.choice([-1,1],(128,N)); trace=[]
    for t in range(400):
        batch=data[rng.integers(len(data),size=128)]
        if method=='exact': neg=np.dot(S,np.exp(b*S-logz(b)))
        else:
            x=batch if method=='CD1' else persistent
            x=gibbs(x,b,rng); neg=stats(x).mean(); persistent=x
        b+=.015*(stats(batch).mean()-neg); trace.append(float(b))
    return b,trace

def main():
    rng=np.random.default_rng(42); beta=1.2; true=logz(beta); p=np.exp(beta*S-true)
    data=STATES[rng.choice(len(S),4000,p=p)]; test=STATES[rng.choice(len(S),2000,p=p)]
    results={'beta':beta,'true_logz':float(true),'training':{},'normalizers':{}}
    traces={}
    for method in ['exact','CD1','PCD1']:
        vals=[]
        for seed in range(5):
            b,tr=fit(data,method,np.random.default_rng(seed)); vals.append([float(b),float(logz(b)-b*stats(test).mean())]); traces[method]=tr
        results['training'][method]=vals
    # local conditional objectives
    h=np.roll(data,1,axis=1)+np.roll(data,-1,axis=1); margin=2*data*h
    for method in ['pseudo','ratio']:
        fun=lambda z: np.logaddexp(0,-z[0]*margin).mean() if method=='pseudo' else expit(-z[0]*margin).var()+expit(-z[0]*margin).mean()**2
        b=float(minimize(fun,[.5],bounds=[(0,4)]).x[0]); results['training'][method]=[[b,float(logz(b)-b*stats(test).mean())]]
    for method in ['IS','AIS','bridge']:
        vals=[]
        for seed in range(30):
            r=np.random.default_rng(seed+100); x0=r.choice([-1,1],(256,N))
            if method=='IS': z=N*np.log(2)+logsumexp(beta*stats(x0))-np.log(len(x0))
            elif method=='AIS': z=ais(beta,256,64,r)
            else: z=bridge(beta,x0,STATES[r.choice(len(S),256,p=p)])
            vals.append(float(z))
        results['normalizers'][method]={'estimates':vals,'logz_rmse':float(np.sqrt(np.mean((np.array(vals)-true)**2)))}
    # NCE learns a Gaussian precision and normalization using noise N(0,3^2)
    x=rng.normal(1.5,.8,12000); noise=rng.normal(0,3,12000); v=np.r_[x,noise]; labels=np.r_[np.ones(len(x)),np.zeros(len(noise))]; logq=-.5*(v/3)**2-np.log(3*np.sqrt(2*np.pi))
    def loss(t):
        mu,ls,c=t; logits=-.5*((v-mu)/np.exp(ls))**2+c-logq
        return np.mean(np.logaddexp(0,logits)-labels*logits)
    mu,ls,c=minimize(loss,[0,0,-1],method='BFGS').x
    results['nce']={'mu':float(mu),'sigma':float(np.exp(ls)),'logz':float(-c),'true_logz':float(np.log(.8*np.sqrt(2*np.pi)))}
    # score matching for Gaussian, DSM for noisy Gaussian
    noisy=x+rng.normal(0,.6,len(x)); results['score_matching']={'mu':float(x.mean()),'sigma':float(x.std()),'dsm_noisy_sigma':float(noisy.std()),'true_noisy_sigma':1.0}
    (ROOT/'results/results.json').write_text(json.dumps(results,indent=2))
    def save(name): plt.tight_layout(); plt.savefig(ROOT/'figures'/f'{name}.png',dpi=160); plt.close()
    for method,tr in traces.items(): plt.plot(tr,label=method)
    plt.axhline(beta,ls='--',label='true coupling'); plt.xlabel('Update'); plt.ylabel('Coupling'); plt.legend(); save('training')
    plt.boxplot([results['normalizers'][m]['estimates'] for m in ['IS','AIS','bridge']],labels=['IS','AIS','Bridge']); plt.axhline(true,ls='--',label='Exact log Z'); plt.legend(); plt.ylabel('Estimated log Z'); save('normalizers')
    grid=np.linspace(-4,6,300); plt.plot(grid,-(grid-1.5)/.8**2,label='Clean score'); plt.plot(grid,-(grid-1.5),label='Noisy score'); plt.legend(); plt.xlabel('x'); plt.ylabel('Score'); save('score')
    plt.plot(grid,.5*((grid-1.5)/.8)**2); plt.xlabel('x'); plt.ylabel('Energy'); save('energy')
    plt.plot(grid, np.exp(-.5*((grid-1.5)/.8)**2)/(.8*np.sqrt(2*np.pi)),label='Data'); plt.plot(grid,np.exp(-.5*(grid/3)**2)/(3*np.sqrt(2*np.pi)),label='Noise'); plt.legend(); save('nce')
    plt.plot(np.arange(1,65),np.arange(1,65)*np.log10(2)); plt.xlabel('Binary variables'); plt.ylabel('log10(number of states)'); save('scaling')
    plt.bar(['Exact','CD1','PCD1','Pseudo','Ratio'],[np.mean(np.array(results['training'][m])[:,1]) for m in ['exact','CD1','PCD1','pseudo','ratio']]); plt.ylabel('Test NLL (nats)'); save('likelihood')
    print(json.dumps({k:v for k,v in results.items() if k!='normalizers'},indent=2)); print({k:v['logz_rmse'] for k,v in results['normalizers'].items()})
if __name__=='__main__': main()
