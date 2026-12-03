"""Minimum number of chunks / delivered words required to cover gold evidence."""
from lab import *
def min_cost(rows,spans,cost='words'):
    gold=sorted({(d,p) for d,a,b in spans for p in range(a,b)})
    masks={}; target=(1<<len(gold))-1
    for d,a,b,_ in rows:
        mask=sum(1<<i for i,(gd,p) in enumerate(gold) if d==gd and a<=p<b)
        if mask:
            c=b-a if cost=='words' else 1
            masks[mask]=min(masks.get(mask,float('inf')),c)
    dp={0:0}
    for mask,c in masks.items():
        for old,v in list(dp.items()):
            new=old|mask; dp[new]=min(dp.get(new,float('inf')),v+c)
    return dp.get(target,float('inf'))
def main():
    out=defaultdict(list)
    for seed in range(3):
        docs,qs=corpus(seed)
        for size in SIZES:
            for o in OVERLAPS:
                rows=chunk(docs,size,o); bydoc=defaultdict(list)
                for row in rows: bydoc[row[0]].append(row)
                for q in qs:
                    r=bydoc[q['doc']]; a=min_cost(r,q['spans'],'chunks'); b=min_cost(r,q['spans'])
                    out[(q['kind'],size,o)].append((a,b))
    records=[]
    for (kind,size,o),pairs in out.items():
        a=np.array(pairs); records.append(dict(kind=kind,size=size,overlap=o,oracle_k1=float((a[:,0]<=1).mean()),oracle_k5=float((a[:,0]<=5).mean()),oracle_words128=float((a[:,1]<=128).mean())))
    (ROOT/'oracle.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__': main()
