import argparse,json,time,urllib.request,statistics

def query(url,model,prompt,n,temp):
    data=json.dumps(dict(model=model,prompt=prompt,max_tokens=n,temperature=temp,stream=False)).encode()
    start=time.perf_counter()
    with urllib.request.urlopen(urllib.request.Request(url.rstrip('/')+'/v1/completions',data,{'Content-Type':'application/json'}),timeout=300) as response: out=json.load(response)
    elapsed=time.perf_counter()-start
    return dict(seconds=elapsed,tokens=out['usage']['completion_tokens'],metrics=out.get('metrics'),text=out['choices'][0]['text'])
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--endpoint',action='append',required=True,help='label=http://localhost:8000'); p.add_argument('--model',required=True); p.add_argument('--repeats',type=int,default=3); p.add_argument('--temperature',type=float,default=0); a=p.parse_args(); rows=[]
    prompts=[('Explain why a hash table can have collisions.',128),('Return the number of days in a week as JSON.',16),('Explain the proof of binary search correctness in detail.',256)]
    for endpoint in a.endpoint:
        label,url=endpoint.split('=',1); query(url,a.model,'Warmup: explain addition.',16,a.temperature)
        for _ in range(a.repeats):
            for prompt,n in prompts: rows.append(dict(config=label,prompt=prompt,**query(url,a.model,prompt,n,a.temperature)))
    with open('live_results.json','w') as f: json.dump(rows,f,indent=2)
    for label in {r['config'] for r in rows}:
        rs=[r for r in rows if r['config']==label]; print(label,'end-to-end tokens/s',sum(r['tokens'] for r in rs)/sum(r['seconds'] for r in rs),'median seconds',statistics.median(r['seconds'] for r in rs))
