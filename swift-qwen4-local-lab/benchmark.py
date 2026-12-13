import argparse, json, time, platform, urllib.request
from pathlib import Path
TASKS = [
 ('merge_intervals','Implement merge_intervals(intervals), returning sorted merged closed intervals as lists.', ['assert merge_intervals([])==[]','assert merge_intervals([[1,3],[2,6],[8,10]])==[[1,6],[8,10]]','assert merge_intervals([[1,4],[4,5]])==[[1,5]]']),
 ('longest_unique','Implement longest_unique(s), returning the length of the longest substring without repeated characters.', ["assert longest_unique('')==0", "assert longest_unique('abcabcbb')==3", "assert longest_unique('pwwkew')==3"]),
 ('topological_sort','Implement topological_sort(graph), mapping nodes to outgoing neighbors. Include neighbor-only nodes and raise ValueError on cycles.', ["assert topological_sort({'a':['b'],'b':['c']})==['a','b','c']", "o=topological_sort({'a':['c'],'b':['c']}); assert set(o)=={'a','b','c'} and o.index('a')<o.index('c') and o.index('b')<o.index('c')", "try:\n    topological_sort({'a':['b'],'b':['a']})\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError('cycle')"])]
def request(url, body=None):
    return urllib.request.urlopen(urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers={'Content-Type':'application/json','Authorization':'Bearer local'}),timeout=3600)
def generate(url, model, prompt, budget, effort=None, usage=True):
    body=dict(model=model,messages=[dict(role='user',content=prompt)],max_tokens=budget,temperature=0.7,top_p=0.95,stream=True)
    if usage: body['stream_options']={'include_usage':True}
    if effort: body['chat_template_kwargs']={'reasoning_effort':effort}
    start=time.perf_counter(); first=None; answer=[]; reasoning=[]; stats={}; finish=None
    with request(url+'/chat/completions',body) as stream:
        for line in stream:
            line=line.decode().strip()
            if not line.startswith('data:'): continue
            payload=line[5:].strip()
            if payload=='[DONE]': break
            chunk=json.loads(payload)
            if chunk.get('error'): raise RuntimeError(chunk['error'])
            stats=chunk.get('usage') or stats
            for choice in chunk.get('choices',[]):
                d=choice.get('delta',{}); a=d.get('content') or ''; r=d.get('reasoning_content') or d.get('reasoning') or ''
                if (a or r) and first is None: first=time.perf_counter()-start
                answer.append(a); reasoning.append(r); finish=choice.get('finish_reason') or finish
    elapsed=time.perf_counter()-start
    return dict(elapsed_seconds=elapsed,first_output_seconds=first,completion_tokens=stats.get('completion_tokens'),reasoning_tokens=(stats.get('completion_tokens_details') or {}).get('reasoning_tokens'),reasoning_characters=len(''.join(reasoning)),finish_reason=finish,answer=''.join(answer))
def main():
    p=argparse.ArgumentParser(); p.add_argument('--url',default='http://127.0.0.1:8080/v1'); p.add_argument('--label',required=True); p.add_argument('--model'); p.add_argument('--effort',choices=['off','low','high','xhigh']); p.add_argument('--budget',type=int,default=4096); p.add_argument('--repeats',type=int,default=1); p.add_argument('--no-usage',action='store_true'); p.add_argument('--hardware',default='unspecified'); p.add_argument('--runtime',default='unspecified'); p.add_argument('--quant',default='unspecified'); a=p.parse_args()
    if a.repeats<1 or a.budget<1: p.error('positive repeats and budget required')
    url=a.url.rstrip('/'); model=a.model or json.load(request(url+'/models'))['data'][0]['id']; out=Path('results')/(a.label+'_'+(a.effort or 'default')+'.json'); out.parent.mkdir(exist_ok=True)
    if out.exists(): raise SystemExit(f'{out} exists; choose a new label or move it')
    generate(url,model,'Reply with OK.',64,a.effort,not a.no_usage)
    data={'config':vars(a),'model':model,'platform':platform.platform(),'rows':[]}
    for repeat in range(a.repeats):
        for name,prompt,tests in TASKS:
            row=dict(task=name,repeat=repeat,tests=tests)
            try: row.update(generate(url,model,prompt+' Return only Python code in a fenced Python block.',a.budget,a.effort,not a.no_usage))
            except Exception as e: row['error']=str(e)
            data['rows'].append(row); tmp=out.with_suffix('.tmp'); tmp.write_text(json.dumps(data,indent=2)); tmp.replace(out); print(name,repeat,row.get('elapsed_seconds'),row.get('error',''),flush=True)
if __name__=='__main__': main()
