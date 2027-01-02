"""Toy MoE dispatch and occupancy; not River-1-Base inference."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
import time,json,argparse
from pathlib import Path
import numpy as np
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--tokens',type=int,default=512);ap.add_argument('--experts',type=int,default=64);ap.add_argument('--topk',type=int,default=2);ap.add_argument('--repeats',type=int,default=9);ap.add_argument('--out',default='results.json');a=ap.parse_args()
    if not 0<a.topk<=a.experts or min(a.tokens,a.repeats)<1:ap.error('invalid dimensions')
    rng=np.random.default_rng(42); n,E,k=a.tokens,a.experts,a.topk;d,h=64,128
    x=rng.normal(size=(n,d)).astype('float32')
    w1=(rng.normal(size=(E,d,h))/np.sqrt(d)).astype('float32')
    w2=(rng.normal(size=(E,h,d))/np.sqrt(h)).astype('float32')
    scores=x@(rng.normal(size=(d,E))/np.sqrt(d)).astype('float32')
    ids=np.argsort(scores,axis=1)[:,-k:]
    g=np.take_along_axis(scores,ids,axis=1);g=np.exp(g-g.max(axis=1,keepdims=True));g/=g.sum(axis=1,keepdims=True)
    # Dense reference evaluates every expert, then combines only the router's selections.
    def dense():
        y=np.stack([np.maximum(x@w1[e],0)@w2[e] for e in range(E)],axis=1)
        return (y[np.arange(n)[:,None],ids]*g[:,:,None]).sum(axis=1)
    # Group by expert, evaluate only selected tokens, scatter weighted results.
    def sparse():
        out=np.zeros((n,d),dtype=np.float32)
        flat=ids.ravel();order=np.argsort(flat,kind='stable');counts=np.bincount(flat,minlength=E);offset=0
        for e,count in enumerate(counts):
            if count:
                pos=order[offset:offset+count];rows=pos//k;slots=pos%k
                y=np.maximum(x[rows]@w1[e],0)@w2[e]
                np.add.at(out, rows, y*g[rows,slots,None])
            offset+=count
        return out
    ref=dense();got=sparse();err=float(np.max(np.abs(ref-got)));np.testing.assert_allclose(ref,got,atol=1e-5,rtol=1e-5)
    times={'dense':[],'sparse':[]}
    for r in range(a.repeats):
        funcs=[('dense',dense),('sparse',sparse)]
        if r%2:funcs.reverse()
        for name,f in funcs:
            t=time.perf_counter();f();times[name].append((time.perf_counter()-t)*1000)
    med={k:float(np.median(v)) for k,v in times.items()}
    # Uniform independent top-k distinct expert choices per token, toy probability model.
    Es,ks=1536,16
    occupancy=[{'batch_tokens':b,'expected_distinct_experts':Es*(1-(1-ks/Es)**b)} for b in [1,16,64,256,512,1024]]
    payload={'tokens':n,'experts':E,'topk':k,'d':d,'hidden':h,'dense_expert_token_pairs':n*E,'sparse_expert_token_pairs':n*k,'median_ms':med,'speedup':med['dense']/med['sparse'],'max_abs_error':err,'occupancy_uniform_model':occupancy}
    Path(a.out).write_text(json.dumps(payload,indent=2)+'\n');print(json.dumps(payload,indent=2))
if __name__=='__main__':main()
