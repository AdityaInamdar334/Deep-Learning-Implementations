"""Controlled score simulation, not language-model inference."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def trial(n=12000, seed=42, max_tools=16):
    rng=np.random.default_rng(seed)
    roles=rng.integers(0,3,n)
    # True tool at position zero within the correct role; distractors exchangeable.
    scores=rng.normal(0,1,(n,3,max_tools))
    scores[np.arange(n),roles,:]+=.5
    scores[np.arange(n),roles,0]+=1.5
    routing=rng.normal(0,1,(n,3))
    routing[np.arange(n),roles]+=2
    ranked=np.argsort(-routing,axis=1)
    rows=[]
    for k in (2,4,8,16):
        s=scores[:,:,:k]
        for name, chosen in [('full',np.ones((n,3),bool)),('oracle',np.eye(3,dtype=bool)[roles]),('top1',np.eye(3,dtype=bool)[ranked[:,0]]),('top2',np.eye(3,dtype=bool)[ranked[:,:2]].any(axis=1))]:
            masked=np.where(chosen[:,:,None],s,-np.inf)
            pred=masked.reshape(n,-1).argmax(1)
            correct=pred==roles*k
            available=chosen[np.arange(n),roles]
            rows.append(dict(tools_per_role=k,strategy=name,accuracy=float(correct.mean()),candidate_recall=float(available.mean()),conditional_accuracy=float(correct.sum()/available.sum()),mean_visible_tools=float(chosen.sum(1).mean()*k)))
    return rows


def prompt_accounting(m=6, tools=12, specialist_tools=4, schema_tokens=100, base=180, observation=500, receipt=70, router=300):
    # Invented token counts, excludes output, caching, hidden reasoning and retries.
    full=sum(base+tools*schema_tokens+i*observation for i in range(m))
    isolated=router+sum(base+specialist_tools*schema_tokens+(receipt if i else 0) for i in range(m))
    return {'full':full,'isolated':isolated,'saved_fraction':1-isolated/full}


def main():
    rows=trial(); p=prompt_accounting()
    results={'description':'Synthetic score simulation with invented distributions; no model inference','n':12000,'seed':42,'rows':rows,'token_accounting':p}
    Path('results.json').write_text(json.dumps(results,indent=2))
    Path('figures').mkdir(exist_ok=True)
    for name in ['full','oracle','top1','top2']:
        r=[x for x in rows if x['strategy']==name]; plt.plot([x['tools_per_role']*3 for x in r],[100*x['accuracy'] for x in r],marker='o',label=name)
    plt.xlabel('Total catalog size');plt.ylabel('Correct tool selected (%)');plt.title('Synthetic score competition (not LLM accuracy)');plt.legend();plt.grid(alpha=.2);plt.tight_layout();plt.savefig('figures/tool_selection.png',dpi=180);plt.close()
    r=[x for x in rows if x['tools_per_role']==4]
    x=np.arange(len(r));plt.bar(x-.18,[100*a['candidate_recall'] for a in r],.36,label='Candidate recall');plt.bar(x+.18,[100*a['accuracy'] for a in r],.36,label='End-to-end selection');plt.xticks(x,[a['strategy'] for a in r]);plt.ylim(0,105);plt.ylabel('%');plt.legend();plt.title('12-tool catalog: routing can hide the correct tool');plt.tight_layout();plt.savefig('figures/router.png',dpi=180);plt.close()
    m=np.arange(1,13);plt.plot(m,[prompt_accounting(int(i))['full'] for i in m],marker='o',label='Full history');plt.plot(m,[prompt_accounting(int(i))['isolated'] for i in m],marker='o',label='Isolated receipts');plt.xlabel('Worker calls');plt.ylabel('Modeled cumulative input tokens');plt.title('Illustrative prompt accounting, not measured tokens');plt.legend();plt.tight_layout();plt.savefig('figures/context.png',dpi=180);plt.close()
    print(json.dumps(results,indent=2))
if __name__=='__main__': main()
