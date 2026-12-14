import argparse,json,statistics
from pathlib import Path
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('--out',default='results'); a=p.parse_args(); root=Path(a.out)
for strategy in ['random','local','explore','agent']:
    runs=[]
    for f in sorted(root.glob(f'{strategy}_*.json')):
        rows=json.loads(f.read_text()); best=float('inf'); curve=[]
        for r in rows:
            if r['val_loss'] is not None: best=min(best,r['val_loss'])
            curve.append(best)
        runs.append(curve); print(f.name,'best',best,'tokens',sum(r['tokens'] for r in rows),'proposal seconds',sum(r['proposal_seconds'] for r in rows),'training seconds',sum(r['train_seconds'] for r in rows),'fallbacks',sum(r['fallback'] for r in rows))
    if runs:
        n=min(map(len,runs)); plt.plot(range(1,n+1),[statistics.median(r[i] for r in runs) for i in range(n)],marker='o',label=strategy)
    for f in sorted(root.glob(f'final_{strategy}_*.json')):
        vals=[r['test_loss'] for r in json.loads(f.read_text()) if r['test_loss'] is not None]; print(f.name,'test mean',statistics.mean(vals) if vals else None)
plt.xlabel('Trial'); plt.ylabel('Median best validation loss'); plt.legend(); plt.tight_layout(); plt.savefig(root/'research_efficiency.png',dpi=200)
