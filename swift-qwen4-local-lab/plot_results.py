import argparse,json
from pathlib import Path
from statistics import median
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('files',nargs='+'); a=p.parse_args()
for key,label in [('elapsed_seconds','Response time (s)'),('completion_tokens','Completion tokens'),('reasoning_tokens','Reasoning tokens'),('first_output_seconds','First output (s)')]:
    names=[]; vals=[]
    for f in a.files:
        d=json.loads(Path(f).read_text()); v=[r[key] for r in d['rows'] if r.get(key) is not None and r.get('finish_reason')=='stop']
        if v: names.append(Path(f).stem); vals.append(median(v))
    if not vals: continue
    plt.figure(figsize=(8,5)); plt.bar(names,vals); plt.ylabel(label); plt.title('Median among completed responses only'); plt.xticks(rotation=15); plt.tight_layout(); plt.savefig('results/'+key+'.png',dpi=200); plt.close()
