import csv,json,zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def table(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def ci(x):
    rng=np.random.default_rng(881)
    return np.percentile(rng.choice(x,(3000,len(x))).mean(axis=1),[2.5,97.5])

def report(out):
    manifest=json.loads((out/'manifest.json').read_text())
    rows=[json.loads(p.read_text()) for p in sorted((out/'records').glob('*.json'))]
    if not rows: raise ValueError('No saved records')
    (out/'raw.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    table(out/'metrics.csv',[{k:v for k,v in r.items() if k!='answer'} for r in rows])
    complete=len(rows)==manifest['total']
    lines=['# Qwen3.5 | '+manifest['profile'],f"{len(rows)} / {manifest['total']} responses. "+('Complete.' if complete else 'Partial run. Do not rank models.'),'',
           'Accuracy counts truncations as failures. Rates use client inference time only. Confidence intervals resample prompts after averaging across seeds.','']
    modes=sorted(set(r['mode'] for r in rows))
    stats=[]; paired=[]
    for suite in ['all']+sorted(set(r['suite'] for r in rows)):
        groups={}
        for mode in modes:
            sub=[r for r in rows if r['mode']==mode and suite in ('all',r['suite'])]
            if not sub: continue
            def vals(k): return [r[k] for r in sub if r[k] is not None]
            def metric(k,f=np.mean): return float(f(vals(k))) if vals(k) else None
            by={}
            for r in sub: by.setdefault(r['id'],[]).append(r['correct'])
            x=groups[mode]={k:100*np.mean(v) for k,v in by.items()}
            lo,hi=ci(list(x.values()))
            n=sum(vals('correct')); seconds=sum(vals('seconds'))
            energy=sum(vals('joules'))/n if n and len(vals('joules'))==len(sub) else None
            stats.append(dict(suite=suite,mode=mode,requests=len(sub),accuracy_pct=100*n/len(sub),ci_low=lo,ci_high=hi,
                correct_per_min=60*n/seconds,seconds=seconds,median_s=metric('seconds',np.median),p95_s=metric('seconds',lambda a:np.percentile(a,95)),
                mean_first_s=metric('first_s'),mean_visible_s=metric('visible_s'),visible_count=len(vals('visible_s')),
                mean_decode_tps=metric('decode_tps'),mean_tokens=metric('tokens'),mean_reason_tokens=metric('reason_tokens'),
                peak_mib=metric('peak_mib',max),peak_c=metric('peak_c',max),mean_request_w=metric('watts'),
                joules_per_correct=energy,truncated=sum(r['finish']=='length' for r in sub),no_answer=sum(not r['answer'].strip() for r in sub)))
            if suite=='all':
                lines.append(f'- **{mode}** scored {100*n/len(sub):.1f}% ({lo:.1f} to {hi:.1f}%), {60*n/seconds:.2f} correct/min, {stats[-1]["truncated"]} truncated.')
        if complete:
            for a,b in [('2B-on','4B-off'),('2B-on','2B-off'),('4B-on','4B-off')]:
                diff=[v-groups[b][k] for k,v in groups[a].items()]
                l,h=ci(diff)
                paired.append(dict(suite=suite,a=a,b=b,delta_pp=np.mean(diff),low=l,high=h))
    table(out/'summary.csv',stats)
    if paired:
        table(out/'paired.csv',paired)
        d=paired[0]
        lines.extend(['',f"2B on minus 4B off = {d['delta_pp']:+.2f} percentage points (paired 95% interval {d['low']:+.2f} to {d['high']:+.2f})."])
    if manifest['profile']=='pilot':
        estimate=sum(s['seconds']*dict(math=200,mmlu=200,code=164,ifeval=100,json=100,order=100)[s['suite']] for s in stats if s['suite']!='all')/3600
        lines.extend(['',f'Projected full inference time from three prompts per suite: {estimate:.1f} hours. Very rough, excludes setup and scoring.'])
    if manifest['profile']!='full': lines.extend(['','Diagnostic only. Do not publish as a benchmark.'])
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    overall=[s for s in stats if s['suite']=='all']
    for ax,k,title in zip(axes,['accuracy_pct','correct_per_min','median_s'],['Accuracy (%)','Correct per minute','Median latency (s)']):
        ax.barh(modes,[s[k] for s in overall],color=['#21706c' if 'on' in m else '#546586' for m in modes])
        ax.set_title(title); ax.spines[['right','top']].set_visible(False)
    fig.suptitle('Qwen3.5   /   '+manifest['profile']+'   /   '+str(len(rows))+' responses')
    fig.savefig(out/'comparison.png',dpi=200); plt.close(fig)
    with zipfile.ZipFile(out/'share.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ['manifest.json','metrics.csv','summary.csv','comparison.png','report.md','packages.txt']+(['paired.csv'] if paired else []):
            z.write(out/name,name)
