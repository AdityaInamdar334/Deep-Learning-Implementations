"""CPU experiments: exact posterior, mean field, EM, sparse coding, amortization."""
import numpy as np
from scipy.special import logsumexp, expit, xlogy
from scipy.optimize import minimize
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).parent

def gaussian_vi(rho):
    C=np.array([[1.,rho],[rho,1.]])
    P=np.linalg.inv(C)
    Q=np.diag(1/np.diag(P))
    kl=.5*(np.trace(P@Q)-2+np.linalg.slogdet(C)[1]-np.linalg.slogdet(Q)[1])
    return C,Q,kl

def binary_posterior(x,W,b,sigma):
    m=len(b); h=((np.arange(2**m)[:,None]>>np.arange(m))&1).astype(float)
    logj=h@b-np.logaddexp(0,b).sum()-.5*((x-h@W.T)**2).sum(1)/sigma**2-len(x)*np.log(sigma*np.sqrt(2*np.pi))
    logz=logsumexp(logj)
    return h,np.exp(logj-logz),logz,logj

def mean_field(x,W,b,sigma,init,sweeps=100):
    r=init.copy(); G=W.T@W/sigma**2; a=b+W.T@x/sigma**2-.5*np.diag(G); np.fill_diagonal(G,0)
    for _ in range(sweeps):
        for i in range(len(r)): r[i]=expit(a[i]-G[i]@r)
    return r

def product_mass(h,r):
    return np.prod(np.where(h==1,r,1-r),axis=1)

def em(x,steps=50):
    mu=np.array([-1.,1.]); var=np.ones(2); pi=np.ones(2)/2; history=[]
    for _ in range(steps):
        logp=np.log(pi)-.5*(np.log(2*np.pi*var)+(x[:,None]-mu)**2/var)
        norm=logsumexp(logp,axis=1); history.append(norm.sum()); r=np.exp(logp-norm[:,None]); n=r.sum(0)
        pi=n/len(x); mu=r.T@x/n; var=(r*(x[:,None]-mu)**2).sum(0)/n
    return mu,var,pi,np.array(history)

def ista(x,W,lam,steps=100):
    h=np.zeros(W.shape[1]); L=np.linalg.norm(W,2)**2; hist=[]
    for _ in range(steps):
        z=h-W.T@(W@h-x)/L; h=np.sign(z)*np.maximum(abs(z)-lam/L,0)
        hist.append(.5*np.linalg.norm(W@h-x)**2+lam*abs(h).sum())
    return h,np.array(hist)

def main():
    rng=np.random.default_rng(42); out={}; (ROOT/'figures').mkdir(exist_ok=True)
    C,Q,kl=gaussian_vi(.99); out['gaussian']={'true_cov':C.tolist(),'mean_field_cov':Q.tolist(),'kl':kl,'variance_ratio':Q[0,0]/C[0,0]}
    t=np.linspace(-3,3,250); X,Y=np.meshgrid(t,t); grid=np.stack([X,Y],-1)
    fig,ax=plt.subplots(figsize=(7,5));
    for cov,label,color in [(C,'Exact posterior','C0'),(Q,'Mean field','C1')]:
        d=np.einsum('...i,ij,...j->...',grid,np.linalg.inv(cov),grid); ax.contour(X,Y,d,levels=[2.3,6.18,11.83],colors=color); ax.plot([],[],color=color,label=label)
    ax.set(xlabel='z1',ylabel='z2',title='Correct mean, incorrect uncertainty'); ax.legend(); ax.set_aspect('equal'); fig.tight_layout(); fig.savefig(ROOT/'figures/gaussian.png',dpi=180); plt.close(fig)
    W=np.ones((1,2)); b=np.zeros(2); x=np.array([1.]); sigma=.2; h,p,logz,logj=binary_posterior(x,W,b,sigma)
    rs=[mean_field(x,W,b,sigma,np.array(a)) for a in [[.9,.1],[.1,.9],[.5,.5]]]; masses=[product_mass(h,r) for r in rs]; out['binary']={'states':h.tolist(),'exact':p.tolist(),'means':(p@h).tolist(),'approximations':[{'r':r.tolist(),'mass':q.tolist(),'kl':float(np.sum(xlogy(q,q)-q*np.log(p))),'elbo':float(q@logj-np.sum(xlogy(q,q)))} for r,q in zip(rs,masses)],'log_evidence':float(logz)}
    fig,ax=plt.subplots(figsize=(8,4)); j=np.arange(4); ax.bar(j-.2,p,.2,label='Exact'); ax.bar(j,masses[0],.2,label='Mean field A'); ax.bar(j+.2,masses[1],.2,label='Mean field B'); ax.set(xticks=j,xticklabels=['00','10','01','11'],ylabel='Probability',title='Explaining away: two competing explanations'); ax.legend(); fig.tight_layout(); fig.savefig(ROOT/'figures/explaining_away.png',dpi=180); plt.close(fig)
    data=np.r_[rng.normal(-2,.7,700),rng.normal(3,1.1,300)]; mu,var,pi,history=em(data); out['em']={'means':mu.tolist(),'std':np.sqrt(var).tolist(),'weights':pi.tolist(),'initial_ll':history[0],'final_ll':history[-1]}; fig,ax=plt.subplots(); ax.plot(history); ax.set(xlabel='Iteration',ylabel='Log likelihood',title='EM improves observed-data likelihood'); fig.tight_layout(); fig.savefig(ROOT/'figures/em.png',dpi=180); plt.close(fig)
    W=rng.normal(size=(16,32)); W/=np.linalg.norm(W,axis=0); truth=np.zeros(32); truth[[1,9,21]]=[2,-1.5,1]; x=W@truth+.03*rng.normal(size=16); code,hist=ista(x,W,.12,300); out['ista']={'initial_objective':hist[0],'final_objective':hist[-1],'nonzero':int((abs(code)>1e-6).sum())}; fig,ax=plt.subplots(); ax.plot(hist); ax.set(xlabel='Iteration',ylabel='Objective',title='ISTA sparse-code optimization'); fig.tight_layout(); fig.savefig(ROOT/'figures/ista.png',dpi=180); plt.close(fig)
    # A discrete binary latent model has exact nonlinear posterior sigmoid(4*x).
    x=rng.normal(size=4000); p=expit(4*x); A=np.c_[np.ones(len(x)),x]; coef=np.linalg.lstsq(A,p,rcond=None)[0]
    test=np.linspace(-3,3,501); exact=expit(4*test); pred=np.clip(coef[0]+coef[1]*test,1e-6,1-1e-6); refined=expit(4*test)
    klarr=xlogy(pred,pred/exact)+xlogy(1-pred,(1-pred)/(1-exact)); out['amortization']={'coefficients':coef.tolist(),'mean_kl':float(klarr.mean()),'refined_kl':0.0,'test_grid':'uniform [-3,3]'}
    fig,ax=plt.subplots(); ax.plot(test,exact,label='Exact / refined'); ax.plot(test,pred,'--',label='Learned linear approximation'); ax.set(xlabel='Observation',ylabel='Posterior probability',title='Restricted inference function'); ax.legend(); fig.tight_layout(); fig.savefig(ROOT/'figures/amortization.png',dpi=180); plt.close(fig)
    (ROOT/'results.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
