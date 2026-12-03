import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from lab import cost,expected
root=Path(__file__).parent; out=root/'figures'; r=json.loads((root/'results.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.facecolor':'white','savefig.dpi':190})
blue='#245c86'; teal='#167e75'; red='#b64e3b'; gray='#718096'
def save(fig,name):fig.savefig(out/name,bbox_inches='tight',pad_inches=.23);plt.close(fig)
fig,ax=plt.subplots(figsize=(9,5));a=np.linspace(0,1,201)
for k,c in [(1,gray),(2,blue),(4,teal),(8,red)]:ax.plot(a,[expected(x,k)/cost(k) for x in a],label=f'K = {k}',lw=2.4,color=c)
ax.axhline(1,color='black',lw=1,ls='--');ax.set(xlabel='Conditional acceptance probability',ylabel='Modeled speedup over baseline',title='More speculation is not always faster');ax.legend(frameon=False,ncol=2);ax.grid(alpha=.18);fig.text(.12,.01,'Illustrative cost: 1 + 0.15K + 0.025K²; not GPU measurements.',fontsize=9,color=gray);save(fig,'01_break_even.png')
fig,ax=plt.subplots(figsize=(9,5));p=r['paths'];labels=['Autoregressive','Exact speculation','Incorrect correction'];vals=[p['methods'][k]['tv'] for k in ['baseline','exact','incorrect']];bars=ax.bar(labels,vals,color=[gray,teal,red],width=.55);ax.bar_label(bars,fmt='%.4f',padding=4);ax.set(ylabel='Total variation from exact joint distribution',title='A small implementation mistake changes what the model generates',ylim=(0,.26));ax.grid(axis='y',alpha=.18);fig.text(.12,.01,'60,000 sequences per method; 81 possible four-token paths.',fontsize=9,color=gray);save(fig,'02_joint_distribution.png')
fig,ax=plt.subplots(figsize=(9,5));m=r['routing']['methods'];k=range(13);ax.plot(k,[m[f'fixed_{i}']['speedup'] for i in k],color=blue,marker='o',label='Fixed length');ax.axhline(m['adaptive']['speedup'],color=teal,lw=2.5,label='Noisy adaptive policy');ax.axhline(m['oracle']['speedup'],color=gray,ls='--',label='Privileged regime policy');ax.axhline(1,color='black',ls=':',label='No speculation');ax.set(xlabel='Fixed proposal length K',ylabel='Modeled speedup (total tokens / total cost)',title='Adapt the proposal length to the workload',xticks=list(k));ax.grid(alpha=.18);ax.legend(frameon=False);fig.text(.12,.01,'120,000 simulated rounds; fixed shared cost model; no GPU timing.',fontsize=9,color=gray);save(fig,'03_adaptive.png')
fig,ax=plt.subplots(figsize=(10,4.7));ax.set_xlim(0,10);ax.set_ylim(0,5);ax.axis('off');ax.text(.15,4.7,'Draft first. Verify together. Commit only a valid prefix.',fontsize=16,weight='bold');
def box(x,y,w,h,t,c):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.06',fc=c,ec='none',alpha=.12));ax.text(x+w/2,y+h/2,t,ha='center',va='center',color=c,weight='bold',fontsize=11)
ax.text(.15,3.65,'Draft',weight='bold');ax.text(.15,2.45,'Target',weight='bold');ax.text(.15,1.15,'Commit',weight='bold')
for i,t in enumerate(['A','B','C','D']):box(2+i*1.6,3.35,1.25,.65,t,blue)
box(2,2.12,6.05,.65,'Score all proposed positions in one target invocation',gray)
for i,(t,c) in enumerate([('A  ✓',teal),('B  ✓',teal),('X  corrected',red),('D  discarded',gray)]):box(2+i*1.6,.85,1.4,.65,t,c)
for x in [2.6,4.2,5.8,7.4]:ax.annotate('',(x,2.82),(x,3.3),arrowprops={'arrowstyle':'->','color':gray});ax.annotate('',(x,1.55),(x,2.06),arrowprops={'arrowstyle':'->','color':gray})
ax.text(2,.32,'After the first rejection, later proposals belong to a different prefix.',fontsize=10,color=gray);save(fig,'04_algorithm.png')
# Optional transformer result figure, regenerated after transformer_demo.py.
if (root/'transformer_results.json').exists():
    results=json.loads((root/'transformer_results.json').read_text())['methods']
    keys=list(results); x=np.arange(len(keys)); base=results['0']
    fig,ax=plt.subplots(figsize=(9,5))
    ax.bar(x-.18,[results[k]['target_calls']/base['target_calls'] for k in keys],.36,label='Target invocations / baseline',color=gray)
    ax.bar(x+.18,[results[k]['tokens_per_second']/base['tokens_per_second'] for k in keys],.36,label='Throughput / baseline',color=teal)
    ax.set(xticks=x,xticklabels=keys,xlabel='Draft length K',ylabel='Ratio to baseline',title='Fewer target invocations, but slower CPU generation',ylim=(0,1.18))
    ax.legend(frameon=False);ax.grid(axis='y',alpha=.2)
    fig.text(.12,.01,'Tiny trained causal transformers, one CPU thread, no KV cache. One timing run.',fontsize=9,color=gray)
    save(fig,'05_transformer.png')
