"""Offline factorial retrieval benchmark. No pretrained models or network required."""
import json, gzip
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
ROOT=Path(__file__).parent
SIZES=(16,32,64,128); OVERLAPS=(0,.25); KS=(1,2,5,10); BUDGETS=(64,128,256)
MODELS=('word','char','lsa','bm25')
TOPICS=[('coolant','temperature','heat'),('storage','capacity','space'),('network','bandwidth','speed'),('battery','voltage','charge'),('optics','focus','clarity'),('motor','torque','force')]
FILL='routine inspection report standard procedure maintenance record scheduled service operation technician manual reference equipment review configuration settings approved testing normal conditions system status documentation'.split()
def corpus(seed=0,n=96):
    rng=np.random.default_rng(seed); docs=[]; qs=[]
    for i in range(n):
        topic,metric,alias=TOPICS[i%len(TOPICS)]; tag=f'unit{i:03d}'; group=f'group{i%12:02d}'
        words=list(rng.choice(FILL, size=192)); a=int(rng.integers(8,54)); b=int(rng.integers(82,155))
        fa=f'{tag} {topic} {metric} limit value {int(rng.integers(20,99))} {group}'.split()
        fb=f'{tag} {topic} restart delay value {int(rng.integers(10,80))} {group}'.split()
        words[a:a+len(fa)]=fa; words[b:b+len(fb)]=fb
        for j in (65,170):
            other=f'unit{(i+12)%n:03d}'; words[j:j+6]=f'{other} {topic} {metric} restart delay inspection'.split()
        docs.append(words)
        query_term=metric if i%2==0 else alias
        qs.append(dict(doc=i,kind='local',query=f'{tag} {query_term} limit',spans=[(i,a,a+len(fa))]))
        qs.append(dict(doc=i,kind='distributed',query=f'{tag} {query_term} limit restart delay',spans=[(i,a,a+len(fa)),(i,b,b+len(fb))]))
    return docs,qs

def chunk(docs,size,overlap=0):
    stride=size-int(size*overlap); assert stride>0
    rows=[]
    for i,words in enumerate(docs):
        for start in range(0,len(words),stride):
            end=min(start+size,len(words)); rows.append((i,start,end,' '.join(words[start:end])))
            if end==len(words): break
    return rows

def scores(texts,queries,method,seed=0):
    if method=='char':
        v=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=1,dtype=np.float32)
    else: v=TfidfVectorizer(ngram_range=(1,2),dtype=np.float32)
    if method=='bm25':
        v=CountVectorizer(); x=v.fit_transform(texts).astype(np.float32); q=v.transform(queries).astype(np.float32)
        df=np.asarray((x>0).sum(axis=0)).ravel(); idf=np.log1p((x.shape[0]-df+.5)/(df+.5))
        lens=np.asarray(x.sum(axis=1)).ravel(); norm=1.2*(.25+.75*lens/lens.mean()); co=x.tocoo(); co.data=(co.data*2.2/(co.data+norm[co.row]))*idf[co.col]
        return (q@co.tocsr().T).toarray()
    x=v.fit_transform(texts); q=v.transform(queries)
    if method=='lsa':
        svd=TruncatedSVD(n_components=min(48,x.shape[1]-1,x.shape[0]-1),random_state=seed,n_iter=5)
        d=normalize(svd.fit_transform(x)); return normalize(svd.transform(q))@d.T
    return (q@x.T).toarray()

def measure(rows,ids,spans):
    covered=set()
    for idx in ids:
        doc,a,b,_=rows[idx]; covered.update((doc,p) for p in range(a,b))
    hits=[all((d,p) in covered for p in range(a,b)) for d,a,b in spans]
    gold={(d,p) for d,a,b in spans for p in range(a,b)}
    return float(all(hits)),sum(hits)/len(hits),len(gold&covered)/len(gold),len(gold&covered)/max(1,len(covered))

def under_budget(rows,ranking,budget):
    ids=[]; used=0
    for idx in ranking:
        _,a,b,_=rows[idx]
        if used+b-a>budget: break
        ids.append(idx); used+=b-a
    return ids

def evaluate(rows,qs,matrix,seed,size,overlap,method):
    ranking=np.argsort(-matrix,axis=1,kind='stable'); out=[]
    for j,q in enumerate(qs):
        for mode,values in [('k',KS),('words',BUDGETS)]:
            for budget in values:
                ids=ranking[j,:budget] if mode=='k' else under_budget(rows,ranking[j],budget)
                complete,recall,coverage,precision=measure(rows,ids,q['spans'])
                out.append(dict(seed=seed,doc=q['doc'],kind=q['kind'],size=size,overlap=overlap,model=method,mode=mode,budget=budget,complete=complete,recall=recall,coverage=coverage,precision=precision,words=sum(rows[i][2]-rows[i][1] for i in ids),chunks=len(rows)))
    return out

def summary(raw):
    groups=defaultdict(list)
    for r in raw: groups[(r['kind'],r['size'],r['overlap'],r['model'],r['mode'],r['budget'])].append(r)
    return [dict(zip(('kind','size','overlap','model','mode','budget'),k),**{m:float(np.mean([r[m] for r in rs])) for m in ('complete','recall','coverage','precision','words','chunks')}) for k,rs in groups.items()]

def main():
    raw=[]
    for seed in range(3):
        docs,qs=corpus(seed)
        for size in SIZES:
            for overlap in OVERLAPS:
                rows=chunk(docs,size,overlap); texts=[r[3] for r in rows]
                for method in MODELS:
                    matrix=scores(texts,[q['query'] for q in qs],method,seed)
                    raw.extend(evaluate(rows,qs,matrix,seed,size,overlap,method))
        print('completed seed',seed,flush=True)
    cells=summary(raw)
    effects=[]
    for kind in ('local','distributed'):
        for mode,budget in [('k',1),('k',5),('words',128)]:
            a=np.array([[next(r['complete'] for r in cells if (r['kind'],r['mode'],r['budget'],r['overlap'],r['model'],r['size'])==(kind,mode,budget,0,m,s)) for s in SIZES] for m in MODELS]); g=a.mean(); mm=a.mean(1); ss=a.mean(0)
            terms=np.array([len(SIZES)*((mm-g)**2).sum(),len(MODELS)*((ss-g)**2).sum(),((a-mm[:,None]-ss[None,:]+g)**2).sum()]); effects.append(dict(kind=kind,mode=mode,budget=budget,shares=(terms/terms.sum()).tolist() if terms.sum() else [0,0,0],matrix=a.tolist()))
    with gzip.open(ROOT/'query_results.jsonl.gz','wt') as f:
        for r in raw: f.write(json.dumps(r)+'\n')
    data=dict(cells=cells,effects=effects,rows=len(raw),seeds=3,documents_per_seed=96,queries_per_seed=192)
    (ROOT/'results.json').write_text(json.dumps(data,indent=2)); print('rows',len(raw)); print(json.dumps(effects,indent=2))
if __name__=='__main__': main()
