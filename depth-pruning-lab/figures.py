import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
r=json.loads(Path('results.json').read_text())['runs']; Path('figures').mkdir(exist_ok=True)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'savefig.dpi':220})
def save(fig,n):
    fig.tight_layout(); fig.savefig('figures/'+n+'.png',bbox_inches='tight'); plt.close(fig)
def vals(s,k,key='ppl'): return [next(y[key] for y in x['sweep'] if y['strategy']==s and y['k']==k) for x in r]
fig,ax=plt.subplots(figsize=(9,5));
for s in ['tail','head','cosine','ablation','random','greedy']:
    y=np.array([vals(s,k) for k in range(6)]); ax.plot(range(6),y.mean(1),marker='o',label=s)
ax.set(xlabel='Complete transformer blocks removed (out of 6)',ylabel='Mean held-out perplexity',title='Equal depth does not imply equal quality'); ax.legend(ncol=2); ax.grid(alpha=.2); save(fig,'01_pruning_sweep')
fig,ax=plt.subplots(figsize=(8,5))
for x in r:
    ax.scatter(x['bi'],x['held_ablation'],label=f"Seed {x['seed']} (rₛ={x['spearman']:.2f})",s=60)
    for i,(b,a) in enumerate(zip(x['bi'],x['held_ablation'])): ax.annotate(str(i+1),(b,a),xytext=(4,4),textcoords='offset points',fontsize=8)
ax.set(xlabel='Block Influence (1 − mean cosine)',ylabel='Held-out ΔNLL from removing one block',title='Geometric change is not the same as causal relevance');ax.legend();ax.grid(alpha=.2);save(fig,'02_cosine_ablation')
fig,ax=plt.subplots(figsize=(8,5))
for mode in ['attention','ffn']:
    y=np.array([[next(z['ppl'] for z in x['sublayers'] if z['mode']==mode and z['k']==k) for x in r] for k in range(7)]); ax.plot(range(7),y.mean(1),marker='o',label=mode);ax.fill_between(range(7),y.min(1),y.max(1),alpha=.10)
ax.set(xlabel='Sublayers bypassed (out of 6 of each type)',ylabel='Mean perplexity (log scale)',title='The importance of attention depends on the task',yscale='log');ax.legend();ax.grid(alpha=.2);save(fig,'03_sublayers')
fig,ax=plt.subplots(figsize=(8,5));labels=['Full model','3 blocks\npruned','3 blocks\nrecovered','3 blocks\nfrom scratch']; keys=['baseline','recovery_before','recovery','scratch'];y=np.array([[x[k]['ppl'] for x in r] for k in keys]);ax.bar(labels,y.mean(1),yerr=y.std(1),capsize=4);ax.set(ylabel='Mean held-out perplexity',title='Recovery is possible, but a native shallow model is competitive');ax.grid(axis='y',alpha=.2);save(fig,'04_recovery')
fig,ax=plt.subplots(figsize=(8,5));times=np.array([[z['median_ms'] for z in x['timings']] for x in r]);speed=times[:,0,None]/times; y=np.array([vals('greedy',k) for k in range(6)]);ax.plot(speed.mean(0),y.mean(1),marker='o');
for k,(a,b) in enumerate(zip(speed.mean(0),y.mean(1))):ax.annotate(f'{6-k} blocks',(a,b),xytext=(5,5),textcoords='offset points')
ax.set(xlabel='Mean CPU forward-pass speedup (relative to each full model)',ylabel='Mean held-out perplexity',title='A measured quality–latency frontier');ax.grid(alpha=.2);save(fig,'05_tradeoff')
fig,ax=plt.subplots(figsize=(8,4.5));
for k in ['ppl','shift_ppl']:
    y=np.array([vals('greedy',i,k) for i in range(6)]);ax.plot(range(6),y.mean(1),marker='o',label='10% noise (test)' if k=='ppl' else '30% noise (shifted test)')
ax.set(xlabel='Complete blocks removed',ylabel='Mean perplexity',title='A pruning decision can change under distribution shift');ax.legend();ax.grid(alpha=.2);save(fig,'06_shift')
