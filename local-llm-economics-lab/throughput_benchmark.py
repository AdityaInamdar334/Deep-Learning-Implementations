"""Optional live benchmark. Only call a server you control. Requires usage reporting.
Chunk arrival timing is not exact token timing; no energy telemetry is inferred.
"""
import argparse, json, time, statistics, concurrent.futures, urllib.request
from pathlib import Path

def request(base,model,prompt,max_tokens):
    body={'model':model,'messages':[{'role':'user','content':prompt}], 'max_tokens':max_tokens,'temperature':0,'stream':True,'stream_options':{'include_usage':True}}
    req=urllib.request.Request(base.rstrip('/')+'/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    start=time.perf_counter(); first=None; last=None; usage=None; chunks=0
    with urllib.request.urlopen(req,timeout=180) as response:
        for raw in response:
            line=raw.decode().strip()
            if not line.startswith('data:'): continue
            payload=line[5:].strip()
            if payload=='[DONE]': break
            obj=json.loads(payload)
            if obj.get('usage'): usage=obj['usage']
            for choice in obj.get('choices',[]):
                if choice.get('delta',{}).get('content'):
                    now=time.perf_counter(); first=now if first is None else first; last=now; chunks+=1
    elapsed=time.perf_counter()-start
    n=usage.get('completion_tokens') if usage else None
    return {'elapsed_s':elapsed,'ttft_s':None if first is None else first-start,'last_visible_s':None if last is None else last-start,'completion_tokens':n,'prompt_tokens':usage.get('prompt_tokens') if usage else None,'visible_chunks':chunks,'end_to_end_output_tps':n/elapsed if n is not None else None}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--base-url',default='http://localhost:8000/v1'); p.add_argument('--model',required=True); p.add_argument('--requests',type=int,default=8); p.add_argument('--concurrency',type=int,default=1); p.add_argument('--max-tokens',type=int,default=256); p.add_argument('--output',default='benchmark.json'); a=p.parse_args()
    if min(a.requests,a.concurrency,a.max_tokens)<1: p.error('positive arguments required')
    prompt='Explain the difference between throughput and latency in a distributed system. Give concrete examples and tradeoffs.'
    request(a.base_url,a.model,prompt,a.max_tokens) # warmup excluded
    start=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.concurrency) as pool:
        rows=list(pool.map(lambda _:request(a.base_url,a.model,prompt,a.max_tokens),range(a.requests)))
    elapsed=time.perf_counter()-start; counts=[r['completion_tokens'] for r in rows]; tt=[r['ttft_s'] for r in rows if r['ttft_s'] is not None]
    result={'elapsed_s':elapsed,'concurrency':a.concurrency,'aggregate_output_tps':sum(counts)/elapsed if all(n is not None for n in counts) else None,'median_ttft_s':statistics.median(tt) if tt else None,'requests':rows,'note':'Repeated prompt warm-cache workload. Usage counts supplied by server. No power measurement.'}
    Path(a.output).write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
