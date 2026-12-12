import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out = Path(__file__).parent / 'results'
r = json.loads((out/'restart.json').read_text())
for metric in ('initialization','total'):
    fig, ax = plt.subplots(figsize=(8,4.5))
    values = [[x[metric]*1000 for x in r[k]] for k in ('cold','warm')]
    ax.bar(['Cold worker','Shared memory worker'], [np.median(v) for v in values])
    for i,v in enumerate(values): ax.scatter([i]*len(v),v,marker='x',label='Individual trials' if i==0 else None)
    ax.set_ylabel('Milliseconds'); ax.set_title(f'Worker {metric} time (median of {len(values[0])} trials)'); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{metric}.png',dpi=180); plt.close(fig)
rows=json.loads((out/'resources.json').read_text())
fig,ax=plt.subplots(figsize=(9,4.5)); ax.barh([r['case'] for r in rows],[r['simulated_cost'] for r in rows]); ax.invert_yaxis(); ax.set_xlabel('Assigned reconstruction cost (synthetic seconds)'); ax.set_title('Dependency-aware resource reconstruction'); fig.tight_layout(); fig.savefig(out/'resource_reuse.png',dpi=180); plt.close(fig)
