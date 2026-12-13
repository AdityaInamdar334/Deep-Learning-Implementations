import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from controller import demand_trace,adaptive
R=Path('results'); rows=json.loads((R/'controller.json').read_text()); d=demand_trace()
def save(name):
    plt.tight_layout(); plt.savefig(R/name,dpi=300,bbox_inches='tight'); plt.close()
plt.figure(figsize=(9,4)); plt.plot(d[:240],label='Primary demand'); plt.plot(adaptive(d,1,20)[:240],label='Adaptive background'); plt.axhline(rows[0]['mean_background'],ls='--',label='Static background'); plt.xlabel('Simulation step'); plt.ylabel('Normalized bandwidth'); plt.legend(); save('allocation.png')
plt.figure(figsize=(8,4));
for m in [10,20,30]:
    rr=[r for r in rows if r.get('margin')==m]; plt.plot([r['period'] for r in rr],[100*r['contention_rate'] for r in rr],marker='o',label=f'Margin {m}')
plt.xscale('log'); plt.xlabel('Update interval (steps)'); plt.ylabel('Overload frequency (%)'); plt.legend(); save('frequency.png')
plt.figure(figsize=(8,4)); rr=[rows[0]]+[r for r in rows if r.get('period')==1]; plt.bar(['Static','Margin 10','Margin 20','Margin 30'],[r['mean_background'] for r in rr]); plt.ylabel('Useful background bandwidth'); save('work.png')
plt.figure(figsize=(9,4)); ax=plt.gca(); ax.axis('off');
for x,y,s in [(.25,.8,'Primary SMs'),(.75,.8,'Background SMs'),(.5,.45,'Shared memory controller'),(.5,.12,'HBM')]: ax.text(x,y,s,ha='center',va='center',fontsize=14,bbox=dict(boxstyle='round,pad=.5',fc='#e8edf3',ec='#475569'))
for x in [.25,.75]: ax.annotate('',xy=(.5,.53),xytext=(x,.72),arrowprops=dict(arrowstyle='->',lw=2))
ax.annotate('',xy=(.5,.2),xytext=(.5,.36),arrowprops=dict(arrowstyle='<->',lw=2)); save('architecture.png')
plt.figure(figsize=(8,4)); x=np.logspace(0,3,300); 
for b in [2,3]: plt.plot(x,np.minimum(1000,b*x),label=f'{b} TB/s')
plt.xscale('log'); plt.yscale('log'); plt.xlabel('Arithmetic intensity (FLOP/byte)'); plt.ylabel('Idealized TFLOP/s'); plt.legend(); save('roofline.png')
