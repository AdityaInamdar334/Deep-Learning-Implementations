"""Toy prefix-decodable 2D trajectory codec; not PreMo itself or robot control."""
from pathlib import Path
import json, csv, argparse
import numpy as np

T=np.linspace(0,1,101)
# A clamped cubic B-spline with no interior knots is a cubic Bezier.
B=np.column_stack([(1-T)**3,3*(1-T)**2*T,3*(1-T)*T*T,T**3])

def coarse(curve):
    """Fit the two free interior controls; exact endpoints in this toy codec."""
    end=np.stack([curve[0],curve[-1]])
    fixed=B[:,[0,3]]@end
    internal=np.linalg.lstsq(B[:,1:3],curve-fixed,rcond=None)[0]
    return np.vstack([end[0],internal,end[1]])

def bump(center,width):
    """Compact C2 polynomial basis, exactly zero at t=0 and t=1."""
    z=(T-center)/width
    phi=np.maximum(0,1-z*z)**3
    phi[0]=phi[-1]=0
    return phi

# Fixed dictionary of local smooth functions. This is not PreMo's adaptive knot insertion.
DICT=[(float(c),float(w),bump(c,w)) for c in np.linspace(.1,.9,17) for w in [.08,.16,.24] if c-w>0 and c+w<1]
PHI=np.stack([p for _,_,p in DICT])
NORM=(PHI**2).sum(1)
def decode(ctrl,edits=()):
    curve=B@ctrl
    for idx,amplitude in edits:curve=curve+PHI[idx,:,None]*amplitude
    return curve

def encode(curve,limit=12,quant=.002,tol=0.005):
    """Greedy quantized residual edits; accept only updates reducing sampled squared error."""
    ctrl=coarse(curve);base=decode(ctrl);edits=[]
    for _ in range(limit):
        r=curve-base
        if np.max(np.linalg.norm(r,axis=1))<=tol:break
        amplitude=(PHI@r)/NORM[:,None]
        if quant is not None:amplitude=np.round(amplitude/quant)*quant
        # exact SSE reduction for every candidate
        gain=2*np.sum((PHI@r)*amplitude,axis=1)-NORM*np.sum(amplitude**2,axis=1)
        i=int(gain.argmax())
        if gain[i]<=1e-12:break
        edits.append((i,amplitude[i].copy()))
        base=base+PHI[i,:,None]*amplitude[i]
    return ctrl,edits

def make_curve(rng,kind):
    # normalized toy curves, no physical units, motion dynamics or collision model.
    ang=rng.uniform(-np.pi,np.pi)
    d=np.array([np.cos(ang),np.sin(ang)])
    n=np.array([-d[1],d[0]])
    start=rng.uniform(-.2,.2,size=2);dist=rng.uniform(.65,1.35)
    t=T; axial=dist*t
    if kind=='smooth':
        side=rng.uniform(-.2,.2)*np.sin(np.pi*t)
    elif kind=='detour':
        side=rng.choice([-1,1])*rng.uniform(.13,.35)*bump(rng.uniform(.38,.62),rng.uniform(.17,.27))
    elif kind=='fine':
        side=rng.uniform(-.18,.18)*np.sin(np.pi*t)
        for c in [.2,.48,.77]: side+=rng.uniform(-.15,.15)*bump(c,rng.uniform(.08,.13))
    else: raise ValueError(kind)
    return start+t[:,None]*dist*d+side[:,None]*n

def metrics(curve,recon):
    delta=curve-recon
    return {'rmse':float(np.sqrt(np.mean(np.sum(delta**2,axis=1)))),
            'max_error':float(np.max(np.linalg.norm(delta,axis=1))),
            'endpoint_error':float(np.linalg.norm(delta[-1])),
            'step_rmse':float(np.sqrt(np.mean(np.sum(np.diff(delta,axis=0)**2,axis=1))))}

def main(out,n=100):
    out.mkdir(parents=True,exist_ok=True);rows=[]
    for seed in [7,17,27]:
        rng=np.random.default_rng(seed)
        for kind in ['smooth','detour','fine']:
            for i in range(n):
                target=make_curve(rng,kind);ctrl,edits=encode(target)
                for cap in [0,1,2,4,8,12]:
                    rec=decode(ctrl,edits[:cap])
                    rows.append(dict(seed=seed,kind=kind,trial=i,budget=cap,used=min(cap,len(edits)),**metrics(target,rec)))
                if seed==7 and i==0:
                    np.savez(out/f'example-{kind}.npz',target=target,coarse=decode(ctrl),refined=decode(ctrl,edits))
    def aggregate(sel):
        return {k:float(np.mean([r[k] for r in sel])) for k in ['rmse','max_error','endpoint_error','step_rmse','used']}
    summary=[]
    for kind in ['all','smooth','detour','fine']:
        for cap in [0,1,2,4,8,12]:
            sel=[r for r in rows if r['budget']==cap and (kind=='all' or r['kind']==kind)]
            summary.append(dict(kind=kind,budget=cap,n=len(sel),**aggregate(sel)))
    for name,data in [('runs.csv',rows),('summary.csv',summary)]:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    print(json.dumps(summary[:6],indent=2))
    (out/'metadata.json').write_text(json.dumps(dict(seeds=[7,17,27],trials_per_family_per_seed=n,timesteps=len(T),basis_count=len(DICT),quantization_step=.002,stop_max_point_error=.005),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('results'));p.add_argument('--trials',type=int,default=100)
    a=p.parse_args();main(a.out,a.trials)
