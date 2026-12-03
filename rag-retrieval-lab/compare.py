"""Paired bootstrap for a illustrative configuration contrast."""
from lab import *
def main():
    selected={}
    with gzip.open(ROOT/'query_results.jsonl.gz','rt') as f:
        for l in f:
            r=json.loads(l)
            if r['kind']=='distributed' and r['model']=='bm25' and r['overlap']==0 and r['mode']=='words' and r['budget']==128 and r['size'] in (32,64):
                selected[r['seed'],r['doc'],r['size']]=r['complete']
    delta=np.array([[selected[s,d,32]-selected[s,d,64] for d in range(96)] for s in range(3)])
    rng=np.random.default_rng(404); boots=[]
    for _ in range(5000):
        # Conditional on these three corpora; resample documents within each.
        boots.append(np.mean([delta[s,rng.integers(0,96,96)].mean() for s in range(3)]))
    data={'difference':float(delta.mean()),'conditional_percentile_interval':np.percentile(boots,[2.5,97.5]).tolist(),'seed_differences':delta.mean(1).tolist()}; (ROOT/'comparison.json').write_text(json.dumps(data,indent=2)); print(data)
if __name__=='__main__': main()
