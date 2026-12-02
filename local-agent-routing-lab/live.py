"""Optional Ollama benchmark. Loopback only; use installed local model with cloud disabled."""
import argparse, json, random, time, urllib.request
from collections import Counter
from pathlib import Path
SCHEMA={'type':'object','properties':{'answer':{'type':'integer'}},'required':['answer'],'additionalProperties':False}
PLAN={'type':'object','properties':{'ids':{'type':'array','items':{'type':'integer'}}},'required':['ids'],'additionalProperties':False}
def valid_ids(obj,rows):
    ids=obj['ids']; allowed={r['id'] for r in rows}
    if not isinstance(ids,list) or any(type(i) is not int for i in ids) or len(ids)!=len(set(ids)) or not set(ids)<=allowed: raise ValueError('invalid ids')
    return ids
def total(ids,rows):
    return sum(r['amount'] for r in rows if r['id'] in ids)
def tasks(seed,n):
    rng=random.Random(seed)
    for i in range(n):
        rows=[{'id':j,'team':rng.choice(['A','B']),'status':rng.choice(['paid','pending']),'amount':rng.randint(1,500)} for j in range(1,13)]
        complex_=i%2==1
        query='Sum amounts for paid records in team A.' if complex_ else 'What is the amount of record 1?'
        ids=[r['id'] for r in rows if r['team']=='A' and r['status']=='paid'] if complex_ else [1]
        yield {'id':i,'complex':complex_,'query':query,'rows':rows,'gold':total(ids,rows)}
class Client:
    def __init__(self,model):self.model=model; self.calls=0; self.prompt=0; self.output=0
    def ask(self,text,schema,seed):
        self.calls+=1
        body={'model':self.model,'messages':[{'role':'user','content':text}],'format':schema,'stream':False,'options':{'temperature':.3,'seed':seed,'num_predict':256}}
        req=urllib.request.Request('http://127.0.0.1:11434/api/chat',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=180) as f: res=json.load(f)
        self.prompt+=res.get('prompt_eval_count',0); self.output+=res.get('eval_count',0)
        if res.get('done_reason')=='length':raise ValueError('truncated output')
        obj=json.loads(res['message']['content'])
        if not isinstance(obj,dict):raise ValueError('not object')
        return obj

def run(c,t,mode,seed):
    rows=t['rows']; prompt=t['query']+'\nData: '+json.dumps(rows)
    def direct(s):
        x=c.ask(prompt+' Return the integer answer.',SCHEMA,s)['answer']
        if type(x) is not int:raise ValueError('not integer')
        return x
    if mode=='routed':mode='pipeline' if t['complex'] else 'direct' # known metadata, not learned NL classifier
    if mode=='direct':return direct(seed)
    if mode=='vote':return Counter(direct(seed+i) for i in range(3)).most_common(1)[0][0]
    ids=valid_ids(c.ask(prompt+' Select exactly the relevant record IDs, not amounts.',PLAN,seed),rows)
    ids=valid_ids(c.ask(prompt+' Independently check the candidate IDs '+json.dumps(ids)+' and return the corrected complete ID list.',PLAN,seed+1),rows)
    return total(ids,rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--n',type=int,default=20);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    records=[]
    for t in tasks(a.seed,a.n):
        for mode in ('direct','vote','pipeline','routed'):
            c=Client(a.model); start=time.perf_counter(); answer=None; error=None
            try:answer=run(c,t,mode,a.seed+t['id']*10)
            except (ValueError,KeyError,TypeError,OSError) as e:error=str(e)
            records.append({'task':t['id'],'complex':t['complex'],'mode':mode,'answer':answer,'gold':t['gold'],'correct':error is None and answer==t['gold'],'error':error,'calls':c.calls,'prompt_tokens_reported':c.prompt,'output_tokens_reported':c.output,'seconds':time.perf_counter()-start})
            print(records[-1],flush=True)
            Path('live_results.json').write_text(json.dumps({'model':a.model,'seed':a.seed,'records':records},indent=2))
if __name__=='__main__':main()
