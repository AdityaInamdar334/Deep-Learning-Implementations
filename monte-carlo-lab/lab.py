"""Reproducible CPU experiments; all targets have known answers."""
from pathlib import Path
import json
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm, qmc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
SEEDS=[11,22,33,44,55,66,77,88,99,110]

def logtarget(x):
    return np.logaddexp(-.5*(x-6)**2,-.5*(x+6)**2)-np.log(2*np.sqrt(2*np.pi))

def mh(rng,n=6000,beta=1.,start=-6.,step=1.):
    x=float(start); out=[]; accepted=0
    for _ in range(n):
        y=x+rng.normal(scale=step)
        if np.log(rng.random())<beta*(logtarget(y)-logtarget(x)):
            x=y; accepted+=1
        out.append(x)
    return np.array(out),accepted/n

def temper(rng,n=6000):
    beta=np.array([1.,.5,.2,.08,.025]); x=np.full(len(beta),-6.); out=[]; a=0; attempts=0
    for t in range(n):
        y=x+rng.normal(size=len(beta))/np.sqrt(beta)
        ok=np.log(rng.random(len(beta)))<beta*(logtarget(y)-logtarget(x)); x[ok]=y[ok]
        for j in range(t%2,len(beta)-1,2):
            delta=(beta[j]-beta[j+1])*(logtarget(x[j+1])-logtarget(x[j]))
            attempts+=1
            if np.log(rng.random())<delta:
                x[j],x[j+1]=x[j+1],x[j]; a+=1
        out.append(x[0])
    return np.array(out),a/attempts

def importance(rng,n,mu=4.):
    x=rng.normal(mu,1,n); logw=norm.logpdf(x)-norm.logpdf(x,mu,1)
    w=np.exp(logw); return np.mean(w*(x>4)),float(np.exp(2*logsumexp(logw)-logsumexp(2*logw)))

def gibbs(rng,rho,n=6000):
    x=y=0.; out=[]
    for _ in range(n):
        x=rho*y+rng.normal(scale=np.sqrt(1-rho*rho)); y=rho*x+rng.normal(scale=np.sqrt(1-rho*rho)); out.append([x,y])
    return np.array(out)

def hmc(rng,rho,n=6000,eps=.05,L=20):
    precision=np.linalg.inv([[1,rho],[rho,1]]); x=np.zeros(2); out=[]; acc=0
    for _ in range(n):
        p=rng.normal(size=2); y=x.copy(); v=p.copy(); v-=.5*eps*(precision@y)
        for j in range(L):
            y+=eps*v; v-=eps*(.5 if j==L-1 else 1.)*(precision@y)
        delta=.5*(x@precision@x+p@p-y@precision@y-v@v)
        if np.log(rng.random())<delta: x=y; acc+=1
        out.append(x.copy())
    return np.array(out),acc/n

def ess(x):
    # illustrative initial-positive pair sequence, not rank-normalized bulk ESS
    x=np.asarray(x)-np.mean(x); n=len(x)
    if np.dot(x,x)==0:return 0.
    ac=np.fft.irfft(abs(np.fft.rfft(x,n=2*n))**2)[:n]; ac/=ac[0]; total=0.
    for i in range(1,n-1,2):
        pair=ac[i]+ac[i+1]
        if pair<=0:break
        total+=pair
    return n/(1+2*total)

def save(name):
    plt.tight_layout(); plt.savefig(ROOT/'figures'/f'{name}.png',dpi=180); plt.close()

def run():
    (ROOT/'figures').mkdir(exist_ok=True); (ROOT/'results').mkdir(exist_ok=True)
    result={}; ns=2**np.arange(5,15); truth=norm.sf(4); rr=np.random.default_rng(123)
    pi_errors=[]; mc=[]; qm=[]
    for n in ns:
        pi_errors.append(np.sqrt(np.mean([(4*np.mean(np.sum(rr.random((n,2))**2,axis=1)<=1)-np.pi)**2 for _ in range(100)])))
        mc.append(np.sqrt(np.mean([(np.exp(rr.random((n,2)).sum(1)).mean()-(np.e-1)**2)**2 for _ in range(32)])))
        qm.append(np.sqrt(np.mean([(np.exp(qmc.Sobol(2,scramble=True,seed=i).random_base2(int(np.log2(n))).sum(1)).mean()-(np.e-1)**2)**2 for i in range(32)])))
    result['integration']={'n':ns.tolist(),'pi_rmse':pi_errors,'iid_rmse':mc,'sobol_rmse':qm}
    plt.loglog(ns,pi_errors,'o-',label='Measured RMSE (100 runs)'); plt.loglog(ns,pi_errors[0]*np.sqrt(ns[0]/ns),'--',label='N^(-1/2)'); plt.xlabel('Samples');plt.ylabel('Pi RMSE');plt.legend();save('pi_convergence')
    pts=rr.random((1000,2)); inside=(pts**2).sum(1)<=1;plt.scatter(*pts[inside].T,s=5,label='Inside');plt.scatter(*pts[~inside].T,s=5,label='Outside');plt.axis('equal');plt.legend();save('pi_geometry')
    plt.loglog(ns,mc,'o-',label='IID');plt.loglog(ns,qm,'o-',label='Scrambled Sobol');plt.xlabel('Samples');plt.ylabel('RMSE (32 replicates)');plt.legend();save('qmc')
    n=10000; direct=[]; imp=[]; weights=[]
    for i in range(200):
        r=np.random.default_rng(i);direct.append(np.mean(r.normal(size=n)>4));v,e=importance(r,n);imp.append(v);weights.append(e)
    result['rare_event']={'truth':truth,'n':n,'replicates':200,'direct_zero_fraction':float(np.mean(np.array(direct)==0)),'direct_rmse':float(np.sqrt(np.mean((np.array(direct)-truth)**2))),'importance_rmse':float(np.sqrt(np.mean((np.array(imp)-truth)**2))),'importance_median_weight_ess':float(np.median(weights))}
    plt.hist(direct,bins=20,alpha=.6,label='Direct');plt.hist(imp,bins=20,alpha=.7,label='Importance');plt.axvline(truth,ls='--',label='Exact');plt.xlabel('Estimated P(Z > 4)');plt.legend();save('rare_event')
    g=[]; t=[]; m=[]; hs=[]
    for s in SEEDS:
        a,ar=mh(np.random.default_rng(s));b,br=temper(np.random.default_rng(s)); m.append([np.mean(a[1000:]>0),ar]);t.append([np.mean(b[1000:]>0),br]);
        c=gibbs(np.random.default_rng(s),.99);d,dr=hmc(np.random.default_rng(s),.99);g.append(ess(c[1000:,0]));hs.append([ess(d[1000:,0]),dr]);
        if s==11:
            plt.plot(a,label='Random walk MH',alpha=.8);plt.plot(b,label='Parallel tempering',alpha=.6);plt.xlabel('Sweep / proposal');plt.ylabel('Cold state');plt.legend();save('mixing');
            plt.plot(c[1000:2000,0],label='Gibbs');plt.plot(d[1000:2000,0],label='HMC',alpha=.7);plt.xlabel('Retained iteration');plt.ylabel('Coordinate');plt.legend();save('correlation')
    result['mixing']={'seeds':SEEDS,'mh':m,'tempering':t,'mh_mean_absolute_mode_error':float(np.mean(abs(np.array(m)[:,0]-.5))),'pt_mean_absolute_mode_error':float(np.mean(abs(np.array(t)[:,0]-.5)))}
    result['correlated_gaussian']={'rho':.99,'gibbs_ess':g,'hmc_ess_acceptance':hs,'median_gibbs_ess':float(np.median(g)),'median_hmc_ess':float(np.median(np.array(hs)[:,0]))}
    x=np.linspace(-12,12,500);plt.plot(x,np.exp(logtarget(x)),label='Target');plt.plot(x,np.exp(.08*logtarget(x))/np.trapezoid(np.exp(.08*logtarget(x)),x),label='Hot (normalized on plotted interval)');plt.xlabel('State');plt.ylabel('Density');plt.legend();save('tempering')
    plt.boxplot([np.array(m)[:,0],np.array(t)[:,0]],labels=['MH','Parallel tempering']);plt.axhline(.5,ls='--');plt.ylabel('Fraction of samples in right mode');save('mode_coverage')
    # analytic stationary distribution for row-stochastic matrix
    P=np.array([[.9,.1],[.3,.7]]);v=np.array([0.,1.]);path=[v.copy()]
    for _ in range(20):v=v@P;path.append(v.copy())
    result['markov']={'transition':P.tolist(),'stationary':[.75,.25],'after20':v.tolist()};plt.plot(path);plt.axhline(.75,ls='--');plt.axhline(.25,ls='--');plt.xlabel('Transition');plt.ylabel('State probability');save('stationarity')
    (ROOT/'results'/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':run()
