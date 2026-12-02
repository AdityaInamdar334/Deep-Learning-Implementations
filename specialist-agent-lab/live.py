"""Optional real Ollama tool-choice benchmark. No tools executed, only selection.
Uses the same model, query and tool descriptions across conditions.
"""
import argparse,json,time,urllib.request,random
from pathlib import Path
CATALOG={
'research':{'find_paper':'Find academic papers by topic','read_pdf':'Read text from a local PDF','find_document':'Locate internal documentation by title','search_notes':'Search project notes for relevant passages'},
'analysis':{'calculate_total':'Multiply quantity by unit price','mean_values':'Compute arithmetic mean of numeric values','validate_data':'Check records for missing or invalid values','compare_metrics':'Compare numerical experiment results'},
'writing':{'format_markdown':'Format a report as Markdown','translate_text':'Translate text into another language','summarize_text':'Condense a text into a brief summary','format_citations':'Format bibliographic citations'}}
TASKS=[('research','find_paper','Locate scholarly publications about diffusion models.'),('research','read_pdf','Extract the text inside an existing PDF on disk.'),('research','find_document','Find the internal document titled Deployment Guide.'),('research','search_notes','Find relevant passages in my project notes.'),('analysis','calculate_total','Compute the total price for 12 items at 3 dollars each.'),('analysis','mean_values','Find the average of 4, 8, and 9.'),('analysis','validate_data','Check this dataset for missing values.'),('analysis','compare_metrics','Compare the accuracy of experiment A and experiment B.'),('writing','format_markdown','Convert this finished report to Markdown.'),('writing','translate_text','Translate this paragraph into French.'),('writing','summarize_text','Condense this paragraph into two sentences.'),('writing','format_citations','Format these author and title records as references.')]

def choose(model,prompt,choices,seed):
    body={'model':model,'messages':[{'role':'user','content':prompt}],'format':{'type':'object','properties':{'choice':{'type':'string','enum':list(choices)}},'required':['choice'],'additionalProperties':False},'stream':False,'options':{'temperature':0,'seed':seed,'num_predict':128,'num_ctx':4096}}
    req=urllib.request.Request('http://127.0.0.1:11434/api/chat',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=180) as response: result=json.load(response)
    choice=json.loads(result['message']['content'])['choice']
    if choice not in choices: raise ValueError('out-of-catalog choice')
    return choice,result.get('prompt_eval_count'),result.get('eval_count')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--repeats',type=int,default=1);args=ap.parse_args()
    flat={k:v for tools in CATALOG.values() for k,v in tools.items()}; rows=[]
    for seed in range(args.repeats):
        tasks=TASKS.copy();random.Random(seed).shuffle(tasks)
        for role,expected,q in tasks:
            modes=['full','oracle','routed'];random.Random(seed+len(rows)).shuffle(modes)
            for mode in modes:
                start=time.perf_counter();counts=[];error=None;answer=None;selected=None;calls=0
                try:
                    selected=role if mode=='oracle' else None
                    if mode=='routed':
                        calls+=1
                        selected,i,o=choose(args.model,'Select a domain for this request: '+q+'\n'+json.dumps({k:list(v) for k,v in CATALOG.items()}),CATALOG,seed);counts.append((i,o))
                    tools=flat if mode=='full' else CATALOG[selected]
                    calls+=1
                    answer,i,o=choose(args.model,'Select the best tool for the request: '+q+'\n'+json.dumps(tools),tools,seed);counts.append((i,o))
                except Exception as exc: error=str(exc)
                rows.append(dict(seed=seed,mode=mode,query=q,expected=expected,selected_role=selected,correct=answer==expected,answer=answer,calls=calls,token_counts=counts,seconds=time.perf_counter()-start,error=error))
                Path('live_results.json').write_text(json.dumps(rows,indent=2))
    for mode in ('full','oracle','routed'):
        r=[x for x in rows if x['mode']==mode];print(mode,sum(x['correct'] for x in r)/len(r) if r else None)
if __name__=='__main__':main()
