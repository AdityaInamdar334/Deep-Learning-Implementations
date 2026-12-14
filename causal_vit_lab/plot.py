import json, statistics, argparse
from pathlib import Path
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('--out',default='results'); a=p.parse_args(); root=Path(a.out); rows=[json.loads(f.read_text()) for f in root.glob('*.json')]; assert rows,'No results found'
for mode in sorted({r['mode'] for r in rows}):
    group=[r for r in rows if r['mode']==mode]; x=[16,32,48,64]; vals=[[r['test'][str(n)]['accuracy']*100 for r in group] for n in x]; means=[statistics.mean(v) for v in vals]; errors=[statistics.stdev(v) if len(v)>1 else 0 for v in vals]; plt.errorbar(x,means,yerr=errors,marker='o',label=mode); print(mode,'seeds',len(group),'full accuracy',means[-1],'mean training seconds',statistics.mean(sum(e['train_seconds'] for e in r['history']) for r in group))
plt.xlabel('Visible patches (of 64)'); plt.ylabel('Test accuracy (%)'); plt.legend(); plt.tight_layout(); plt.savefig(root/'prefix_accuracy.png',dpi=200)
