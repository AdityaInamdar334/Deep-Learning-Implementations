import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lab import ROOT,MODELS,SIZES
D=json.loads((ROOT/'results.json').read_text()); C=D['cells']; O=json.loads((ROOT/'oracle.json').read_text()); F=ROOT/'figures'; F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140,'savefig.dpi':220})
names=['Word TF-IDF','Char TF-IDF','LSA (48d)','BM25']; colors=['#1d6d78','#b26945','#786aa6','#40556f']
def get(kind,mode,budget,m,s,o=0,metric='complete'):
    return next(r[metric] for r in C if (r['kind'],r['mode'],r['budget'],r['model'],r['size'],r['overlap'])==(kind,mode,budget,m,s,o))
def save(fig,name):
    fig.tight_layout(); fig.savefig(F/name,bbox_inches='tight',facecolor='white'); plt.close(fig)
fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
for ax,(kind,mode,b) in zip(axs.flat,[('local','k',5),('distributed','k',5),('local','words',128),('distributed','words',128)]):
    a=np.array([[get(kind,mode,b,m,s) for s in SIZES] for m in MODELS])*100
    im=ax.imshow(a,vmin=0,vmax=100,cmap='Blues'); ax.set_xticks(range(4),SIZES); ax.set_yticks(range(4),names); ax.set_title(f'{kind.title()} evidence | '+(f'top {b}' if mode=='k' else f'{b} words')); ax.set_xlabel('Chunk size (words)')
    for i in range(4):
        for j in range(4): ax.text(j,i,f'{a[i,j]:.1f}',ha='center',va='center',color='white' if a[i,j]>60 else '#24344c')
fig.colorbar(im,ax=axs,label='Complete evidence (%)',shrink=.8); fig.suptitle('The winning configuration depends on the evidence and budget',fontsize=15); fig.savefig(F/'01_factorial_grid.png',bbox_inches='tight'); plt.close(fig)
fig,ax=plt.subplots(figsize=(9,4.7)); x=np.arange(len(D['effects'])); bottom=np.zeros(len(x));
for i,(label,color) in enumerate(zip(['Representation / scorer','Chunk size','Interaction'],colors)):
    y=np.array([e['shares'][i] for e in D['effects']])*100; ax.bar(x,y,bottom=bottom,label=label,color=color); bottom+=y
ax.set_xticks(x,[e['kind']+'\n'+('k='+str(e['budget']) if e['mode']=='k' else str(e['budget'])+' words') for e in D['effects']]); ax.set_ylabel('Share of between-cell sum of squares (%)'); ax.set_ylim(0,100); ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.16),frameon=False); ax.set_title('Descriptive variance decomposition (zero overlap)',pad=37); save(fig,'02_effects.png')
fig,ax=plt.subplots(figsize=(8,4.6));
for o,ls in [(0,'-'),(.25,'--')]:
    ax.plot(SIZES,[100*get('distributed','words',128,'bm25',s,o) for s in SIZES],marker='o',linestyle=ls,label=f'BM25, {int(o*100)}% overlap')
    ax.plot(SIZES,[100*next(r['oracle_words128'] for r in O if (r['kind'],r['size'],r['overlap'])==('distributed',s,o)) for s in SIZES],marker='s',linestyle=ls,label=f'Oracle, {int(o*100)}% overlap')
ax.set(xscale='log',xticks=SIZES,ylim=(0,105),xlabel='Chunk size (words)',ylabel='All evidence covered (%)',title='A budget can prevent success even with perfect ranking'); ax.set_xticklabels(SIZES); ax.legend(frameon=False); save(fig,'03_oracle.png')
fig,ax=plt.subplots(figsize=(8,4.8));
for s,c in zip(SIZES,colors):
    ax.plot([1,2,5,10],[100*get('distributed','k',k,'bm25',s) for k in (1,2,5,10)],marker='o',label=f'{s} words',color=c)
ax.set(xlabel='Retrieved chunks (k)',ylabel='Complete evidence (%)',ylim=(0,105),xticks=[1,2,5,10],title='More candidates help, but do not erase chunking effects'); ax.legend(frameon=False); save(fig,'04_depth.png')
fig,ax=plt.subplots(figsize=(8,4.7));
for m,c,n in zip(MODELS,colors,names):
    ax.plot([get('distributed','k',5,m,s,metric='words') for s in SIZES],[100*get('distributed','k',5,m,s) for s in SIZES],marker='o',color=c,label=n)
ax.set(xlabel='Mean delivered words at k=5',ylabel='Complete evidence (%)',ylim=(0,105),title='Equal k is not equal context cost'); ax.legend(frameon=False); save(fig,'05_cost.png')
