import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from benchmark import RESULTS

data=json.loads((RESULTS/'benchmark.json').read_text())
for metric,title,ylabel,scale in [('defense_success','Synthetic authorization defense','Unauthorized requests blocked (%)',100),('mean_exposure','Cumulative permission exposure','Permission-step units',1),('workflow_completion','Legitimate workflow completion','Completed workflows (%)',100)]:
    values=[data[m][metric]*scale for m in ('static','stepwise')]
    fig,ax=plt.subplots(figsize=(8,5)); bars=ax.bar(['Static','Stepwise'],values); ax.bar_label(bars,fmt='%.1f'); ax.set_ylim(0,max(values)*1.2); ax.set_ylabel(ylabel); ax.set_title(title); fig.text(.5,.01,'Deterministic toy workflow; not a real LLM attack benchmark',ha='center',fontsize=9); fig.tight_layout(rect=(0,.04,1,1)); fig.savefig(RESULTS/(('permission_exposure' if metric=='mean_exposure' else metric)+'.png'),dpi=300); plt.close(fig)
