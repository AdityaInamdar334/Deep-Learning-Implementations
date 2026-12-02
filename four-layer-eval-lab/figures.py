import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
p=Path(__file__).parent; r=json.loads((p/'results.json').read_text()); out=p/'figures'; out.mkdir(exist_ok=True)
fig,ax=plt.subplots(figsize=(9,4.5)); keys=['structure','reference','oracle','all_10']; x=np.arange(4)
for i,v in enumerate(['baseline','candidate']): ax.bar(x+(i-.5)*.34,[100*r['summary'][v][k] for k in keys],.34,label=v)
ax.set_xticks(x,['Schema','Overlap ≥ 0.7','Policy correctness','All 10 draws correct']); ax.set_ylabel('Pass rate (%)'); ax.set_ylim(0,110); ax.legend(); ax.set_title('Injected semantic regression: structural checks stay green'); fig.tight_layout(); fig.savefig(out/'regression.png',dpi=180); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.5)); n=np.arange(1,501)
for p_fail in [.01,.05,.1]: ax.plot(n,1-(1-p_fail)**n,label=f'Failure probability {p_fail:.0%}')
ax.set(xlabel='Independent trials',ylabel='Probability of observing ≥1 failure',title='The detection power of repeated sampling'); ax.legend(); fig.tight_layout(); fig.savefig(out/'detection.png',dpi=180); plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4)); a=ax.imshow([[90,0],[10,0]],cmap='Blues'); ax.set_xticks([0,1],['Pass','Fail']); ax.set_yticks([0,1],['Pass','Fail']); ax.set(xlabel='Mock judge',ylabel='Synthetic ground truth',title='90% agreement, zero failure detection');
for i,row in enumerate([[90,0],[10,0]]):
 for j,v in enumerate(row): ax.text(j,i,str(v),ha='center',va='center',color='white' if v>50 else 'black')
fig.tight_layout(); fig.savefig(out/'calibration.png',dpi=180)
