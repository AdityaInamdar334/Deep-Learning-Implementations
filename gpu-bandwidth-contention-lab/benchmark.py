import argparse,json,platform,time
from pathlib import Path
import numpy as np
import torch

def run(size=32,trials=50,repeats=10):
    device='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    torch.set_num_threads(2)
    a,b,c,d=[torch.empty(size*2**18,device=device).fill_(1) for _ in range(4)]
    def sync():
        if device=='cuda': torch.cuda.synchronize()
        elif device=='mps': torch.mps.synchronize()
    def measure(interleaved):
        sync(); start=time.perf_counter()
        for _ in range(repeats):
            b.copy_(a)
            if interleaved: d.copy_(c)
        sync(); return (time.perf_counter()-start)*1000
    for _ in range(5): measure(True)
    samples=[[],[]]
    for i in range(trials):
        for j in ([0,1] if i%2==0 else [1,0]): samples[j].append(measure(j))
    assert torch.equal(a,b) and torch.equal(c,d)
    return dict(device=device,platform=platform.platform(),torch=torch.__version__,threads=2,size_mib=size,repeats=repeats,trials=trials,mode='serial submission, combined completion time; not isolated concurrency',isolated_ms=samples[0],interleaved_ms=samples[1],median_isolated_ms=float(np.median(samples[0])),median_interleaved_ms=float(np.median(samples[1])))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--size',type=int,default=32); p.add_argument('--trials',type=int,default=50); a=p.parse_args(); assert a.size>0 and a.trials>0
    r=run(a.size,a.trials); Path('results').mkdir(exist_ok=True); Path(f'results/device_{a.size}.json').write_text(json.dumps(r,indent=2)); print({k:v for k,v in r.items() if not isinstance(v,list)})
