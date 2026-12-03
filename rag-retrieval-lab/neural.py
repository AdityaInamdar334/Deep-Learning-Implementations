"""Optional real pretrained encoder sweep. Requires locally installed checkpoints.
Run separately from offline baseline; results use the same source-position metrics.
"""
import argparse
from lab import *
def main():
    from sentence_transformers import SentenceTransformer
    p=argparse.ArgumentParser(); p.add_argument('--model',required=True); p.add_argument('--query-prefix',default=''); p.add_argument('--passage-prefix',default=''); p.add_argument('--device',default='cpu'); p.add_argument('--allow-download',action='store_true'); a=p.parse_args()
    model=SentenceTransformer(a.model,device=a.device,local_files_only=not a.allow_download,trust_remote_code=False)
    raw=[]
    for seed in range(3):
        docs,qs=corpus(seed); queries=[a.query_prefix+q['query'] for q in qs]
        qv=model.encode(queries,normalize_embeddings=True,show_progress_bar=False)
        for s in SIZES:
            for o in OVERLAPS:
                rows=chunk(docs,s,o); texts=[a.passage_prefix+r[3] for r in rows]
                # Reject silent truncation: token count includes special tokens.
                if any(len(model.tokenizer(t,truncation=False)['input_ids'])>model.max_seq_length for t in texts+queries):
                    print('Skipping truncating configuration',s,o); continue
                dv=model.encode(texts,normalize_embeddings=True,show_progress_bar=False,batch_size=32)
                raw.extend(evaluate(rows,qs,qv@dv.T,seed,s,o,a.model))
    path=ROOT/('neural_'+a.model.replace('/','_').replace('\\','_')+'.json')
    path.write_text(json.dumps(dict(model=a.model,query_prefix=a.query_prefix,passage_prefix=a.passage_prefix,cells=summary(raw)),indent=2)); print(path)
if __name__=='__main__': main()
