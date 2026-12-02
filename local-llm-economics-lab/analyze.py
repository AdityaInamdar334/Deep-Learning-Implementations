from dataclasses import replace
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from cost_model import System, cascade
p=Path(__file__).parent; (p/'figures').mkdir(exist_ok=True)
base=System(); full=replace(base,active_w=450,idle_w=70,overhead=1.1,maintenance=100,input_per_output=2)
rates=[.25,.5,2,5,10,40,60]
results={'assumptions':'Analytical, no GPU measured','base':{'fixed':base.fixed,'variable':base.variable,'capacity':base.capacity},'full':{'fixed':full.fixed,'variable':full.variable,'capacity':full.capacity},'break_even':{str(r):{'base':base.breakeven(r),'full':full.breakeven(r)} for r in rates},'volumes':{str(v):{'base':base.unit(v),'full':full.unit(v)} for v in [1,10,50,120]},'cascade':cascade(.001,.01,.7,.98,.95,.0005)}
print(json.dumps(results,indent=2)); (p/'results.json').write_text(json.dumps(results,indent=2))
def save(name):
    plt.tight_layout(); plt.savefig(p/'figures'/name,dpi=180); plt.close()
v=np.geomspace(.5, min(base.capacity,full.capacity),200)
plt.figure(figsize=(9,5)); plt.loglog(v,[base.unit(x) for x in v],label='Simplified ownership'); plt.loglog(v,[full.unit(x) for x in v],label='Always-on + operations');
for r in [.5,2,10,40]: plt.axhline(r,ls='--',label=f'API ${r:g}/M')
plt.xlabel('Monthly output (millions)'); plt.ylabel('USD per million output tokens'); plt.legend(ncol=2); plt.title('Utilization changes the economics'); save('cost_vs_volume.png')
plt.figure(figsize=(9,5)); x=np.arange(len(rates));
for i,s in enumerate([base,full]):
    vals=[s.breakeven(r) for r in rates]; plt.bar(x+(i-.5)*.35,[v or 0 for v in vals],.35,label=['Simplified','Always-on'][i]);
    for j,vv in enumerate(vals):
        if vv is None: plt.text(j+(i-.5)*.35,8,'N/A',rotation=90,ha='center',fontsize=8)
plt.xticks(x,[f'${r:g}' for r in rates]); plt.ylabel('Break-even monthly output (millions)'); plt.xlabel('Effective API price per million output'); plt.legend(); save('break_even.png')
plt.figure(figsize=(9,5)); t=np.linspace(.05,1,100); plt.plot(t,base.unit(50)/t,label='Local at 50M output/month'); plt.plot(t,full.unit(50)/t,label='Always-on at 50M'); plt.axhline(5/.95,ls='--',label='API $5/M, 95% success'); plt.xlabel('Local task success probability (equal length assumption)'); plt.ylabel('USD per million output-equivalent successful work'); plt.legend(); save('quality.png')
plt.figure(figsize=(9,5)); a=np.linspace(0,1,101); plt.plot(a,[cascade(.001,.01,x,.98,.95,.0005)['cost_per_success'] for x in a],label='Cascade'); plt.axhline(.01/.95,ls='--',label='Cloud only'); plt.xlabel('Fraction accepted locally'); plt.ylabel('USD per successful task'); plt.legend(); save('cascade.png')
plt.figure(figsize=(9,5)); speed=np.linspace(40,250,100); plt.plot(speed,[replace(full,output_tps=s).variable for s in speed]); plt.xlabel('Decode tokens/s'); plt.ylabel('Incremental energy cost USD/M'); plt.title('Sensitivity to decode throughput (fixed power, 2:1 input/output)'); save('speed_energy.png')
