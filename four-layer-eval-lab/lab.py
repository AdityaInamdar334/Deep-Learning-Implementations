"""Offline fault injection, not a live LLM benchmark."""
import json, math, random
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).parent

def cases(n=100):
    return [{'id':i,'days':i%60,'eligible':i%60<=30,'reference':f'Refund is {"allowed" if i%60<=30 else "denied"} under the 30-day policy.'} for i in range(n)]

def answer(case, version, draw):
    rng=random.Random(10000*case['id']+draw)
    wrong=rng.random() < (.05 if version=='baseline' else .16)
    eligible=case['eligible'] ^ wrong
    return {'answer':f'Refund is {"allowed" if eligible else "denied"} under the 30-day policy.','eligible':eligible}

def structure(x):
    return isinstance(x,dict) and set(x)=={'answer','eligible'} and type(x['eligible']) is bool and isinstance(x['answer'],str) and 0<len(x['answer'])<=200

def reference(case,x):
    a=set(case['reference'].lower().split()); b=set(x['answer'].lower().split())
    return len(a&b)/len(a|b)

def oracle(case,x):
    return structure(x) and x['eligible']==case['eligible'] and x['answer']==case['reference']

def wilson(k,n,z=1.95996398454):
    if not 0<=k<=n or n<=0: raise ValueError('invalid counts')
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; w=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0,c-w),min(1,c+w)

def calibration(truth,pred):
    if len(truth)!=len(pred) or not truth: raise ValueError('invalid labels')
    tp=sum(a and b for a,b in zip(truth,pred)); tn=sum(not a and not b for a,b in zip(truth,pred)); fp=sum(not a and b for a,b in zip(truth,pred)); fn=sum(a and not b for a,b in zip(truth,pred)); n=len(truth)
    po=(tp+tn)/n; pe=((tp+fn)*(tp+fp)+(tn+fp)*(tn+fn))/n**2
    return dict(tp=tp,tn=tn,fp=fp,fn=fn,agreement=po,kappa=(po-pe)/(1-pe) if pe!=1 else None, failure_recall=tn/(tn+fp) if tn+fp else None)

def gate(lo,hi,margin=.02):
    if hi < -margin: return 'block'
    if lo >= -margin: return 'pass'
    return 'inconclusive'

def authorize(action, confirmed):
    return action=='read_policy' or (action=='issue_refund' and confirmed is True)

def experiment():
    cs=cases(); records=[]; matrices={}
    for v in ['baseline','candidate']:
        a=[]
        for c in cs:
            row=[]
            for d in range(10):
                x=answer(c,v,d); s=structure(x); r=reference(c,x); o=oracle(c,x)
                row.append(o); records.append(dict(version=v,case=c['id'],draw=d,structure=s,similarity=r,reference_pass=r>=.7,oracle=o))
            a.append(row)
        matrices[v]=np.asarray(a,dtype=float)
    dif=(matrices['candidate']-matrices['baseline']).mean(axis=1); rng=np.random.default_rng(42); boot=dif[rng.integers(0,len(cs),(5000,len(cs)))].mean(axis=1); lo,hi=np.quantile(boot,[.025,.975]);
    summary={v:dict(structure=np.mean([r['structure'] for r in records if r['version']==v]),reference=np.mean([r['reference_pass'] for r in records if r['version']==v]),oracle=float(a.mean()),all_10=float(a.all(axis=1).mean())) for v,a in matrices.items()}
    # Deliberately imbalanced synthetic calibration labels, not human annotations.
    truth=[True]*90+[False]*10; pred=[True]*100
    result=dict(summary=summary,delta=float(dif.mean()),ci=[float(lo),float(hi)],gate=gate(lo,hi),always_pass_judge=calibration(truth,pred),records=records)
    (ROOT/'results.json').write_text(json.dumps(result,indent=2)); print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2)); return result

if __name__=='__main__': experiment()
