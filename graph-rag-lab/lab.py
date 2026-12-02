"""Controlled evidence retrieval, not an LLM QA benchmark."""
import json, random
from pathlib import Path
import numpy as np
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
import matplotlib.pyplot as plt

REL=['depends on','maintained by','reports to','located in']
def corpus(seed):
    rng=random.Random(seed); docs=[]; queries=[]
    for i in range(30):
        nodes=[f'entity{rng.getrandbits(48):012x}' for _ in range(5)]
        for j,r in enumerate(REL):
            docs.append((nodes[j],r,nodes[j+1]))
        for h in range(1,5):
            queries.append((nodes[0],REL[:h],set(range(i*4,i*4+h))))
    return docs,queries

def graph(docs,drop=0,seed=0):
    g=nx.MultiDiGraph(); rng=random.Random(seed)
    for i,(a,r,b) in enumerate(docs):
        if rng.random()>=drop: g.add_edge(a,b,relation=r,doc=i)
    return g

def traverse(g,start,relations):
    paths=[(start,[])];
    for r in relations:
        paths=[(b,p+[d['doc']]) for a,p in paths for _,b,d in (g.out_edges(a,data=True) if a in g else [])  if d['relation']==r] if paths else []
    return list(dict.fromkeys(i for _,p in paths for i in p))

def metrics(found,gold):
    return len(set(found)&gold)/len(gold),float(gold<=set(found))

def run():
    rows=[]
    for seed in range(10):
        docs,qs=corpus(seed); texts=[' '.join(d) for d in docs]; vec=TfidfVectorizer(); X=vec.fit_transform(texts); g=graph(docs)
        for start,rels,gold in qs:
            h=len(rels); q=start+' '+' then '.join(rels); scores=(X@vec.transform([q]).T).toarray().ravel(); top=np.argsort(-scores,kind='stable')[:5].tolist()
            # Iterative lexical baseline uses the same known relation plan as graph.
            entity=start; iterative=[]
            for rel in rels:
                s=(X@vec.transform([entity+' '+rel]).T).toarray().ravel(); idx=int(np.argmax(s)); iterative.append(idx); entity=docs[idx][2]
            for name,ids in [('tfidf',top),('iterative',iterative),('graph',traverse(g,start,rels)),('graph_drop20',traverse(graph(docs,.2,seed),start,rels))]:
                rec,complete=metrics(ids,gold); rows.append(dict(seed=seed,hops=h,method=name,recall=rec,complete=complete))
    summary={m:[{k:float(np.mean([r[k] for r in rows if r['method']==m and r['hops']==h])) for k in ['recall','complete']} for h in range(1,5)] for m in ['tfidf','iterative','graph','graph_drop20']}
    Path('results.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=2)); Path('figures').mkdir(exist_ok=True)
    for metric in ['recall','complete']:
        plt.figure(figsize=(8,4.5))
        for m,v in summary.items(): plt.plot(range(1,5),[x[metric] for x in v],marker='o',label=m)
        plt.xlabel('Required hops'); plt.ylabel(metric); plt.xticks(range(1,5)); plt.ylim(-.03,1.05); plt.legend(); plt.tight_layout(); plt.savefig(f'figures/{metric}.png',dpi=180); plt.close()
    print(json.dumps(summary,indent=2))
if __name__=='__main__': run()
