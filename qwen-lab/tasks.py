import json, random, re, subprocess, sys, urllib.request
from pathlib import Path

def custom(i):
    r=random.Random(810+i)
    names=r.sample('Asha Ben Chen Dev Ella Finn Gia Hugo Ira Joan Kai Luis'.split(),6)
    n=r.sample(range(1,99),6)
    k=i%4
    pairs=list(zip(names,n))
    r.shuffle(pairs)
    items=[dict(name=a,points=b) for a,b in pairs]
    rule=['highest points','lowest points','highest even points','highest odd points'][k]
    valid=[p for p in pairs if k<2 or p[1]%2==k%2]
    winner=(min if k==1 else max)(valid,key=lambda p:p[1]) if valid else (None,None)
    yield dict(id=f'json/{i}',prompt=f'Return only a JSON object with keys "name" and "points" for the entry with {rule}. Use null for both if none. Data: '+json.dumps(items),answer=json.dumps(dict(zip(['name','points'],winner))))
    links=[f'{a} finished before {b}.' if r.randrange(2) else f'{b} finished after {a}.' for a,b in zip(names,names[1:])]
    r.shuffle(links)
    j=r.randrange(6)
    yield dict(id=f'order/{i}',prompt='Six racers, no ties. '+' '.join(links)+f' Who finished in position {j+1} counting from first? Reply with the name only.',answer=names[j])

def external(lock):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    for name,repo,config,num,split in [
        ('math','openai/gsm8k','main',200,'test'),('mmlu','cais/mmlu','all',200,'test'),
        ('ifeval','google/IFEval',None,100,'train'),('code','openai/openai_humaneval',None,164,'test')]:
        if repo not in lock:
            lock[repo]=HfApi().dataset_info(repo).sha
        ds=load_dataset(repo,config,split=split,revision=lock[repo])
        for i in random.Random(719).sample(range(len(ds)),num):
            d=ds[i]
            if name=='math':
                p=d['question']+'\nEnd with #### followed by the numeric answer.'
                a=d['answer'].split('####')[-1].strip()
            elif name=='mmlu':
                p=d['question']+'\n'+'\n'.join(f'{c}. {v}' for c,v in zip('ABCD',d['choices']))+'\nReply only with the correct letter.'
                a='ABCD'[int(d['answer'])]
            elif name=='code':
                p='Return a complete Python solution including the signature in one Python code block. No examples or commentary.\n'+d['prompt']
                a={x:d[x] for x in ('test','entry_point','task_id')}
            else:
                p=d['prompt']
                a={x:d[x] for x in ('instruction_id_list','kwargs')}
            yield dict(id=f'{name}/{i}',prompt=p,answer=a)

def setup_if(lock):
    import nltk
    from langdetect import DetectorFactory
    DetectorFactory.seed=0
    root=Path('vendor/instruction_following_eval')
    root.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(root.parent.resolve()))
    if 'google-research' not in lock:
        url='https://api.github.com/repos/google-research/google-research/commits?path=instruction_following_eval&per_page=1'
        lock['google-research']=json.load(urllib.request.urlopen(url,timeout=60))[0]['sha']
    for f in ['instructions.py','instructions_registry.py','instructions_util.py']:
        path=root/f
        url=f"https://raw.githubusercontent.com/google-research/google-research/{lock['google-research']}/instruction_following_eval/{f}"
        if not path.exists():
            path.write_bytes(urllib.request.urlopen(url,timeout=60).read())
    nltk.download('punkt_tab',quiet=True,raise_on_error=True)
    from instruction_following_eval import instructions_registry
    return instructions_registry.INSTRUCTION_DICT

def check_if(t,s,registry):
    a=t['answer']
    for name,kw in zip(a['instruction_id_list'],a['kwargs'],strict=True):
        inst=registry[name](name)
        inst.build_description(**{k:v for k,v in kw.items() if v is not None})
        args=inst.get_instruction_args()
        if args and 'prompt' in args:
            inst.build_description(prompt=t['prompt'])
        if not inst.check_following(s):
            return False
    return True

def codecheck(a,s,image):
    blocks=re.findall(r'```(?:python|py)?[ \t]*\n(.*?)```',s,re.S|re.I)
    src=(blocks or [s])[0]+'\n'+a['test']+'\ncheck('+a['entry_point']+')\n'
    # Return a distinct code on successful completion, including protection against accidental early exit.
    cmd=['docker','run','--rm','-i','--network=none','--read-only','--cap-drop=ALL',
         '--security-opt=no-new-privileges','--pids-limit=32','--memory=256m','--cpus=1',
         '--user=65534:65534',image,'timeout','6','python','-I','-B','-']
    result=subprocess.run(cmd,input=(src+'raise SystemExit(42)\n').encode(),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=40)
    if result.returncode in (125,126,127):
        raise RuntimeError('Docker failed. Check daemon and image.')
    return result.returncode==42

def score(t,s,registry=None,image=None):
    a=t['answer']
    name=t['id'].split('/')[0]
    if not s.strip(): return False
    if name=='ifeval': return check_if(t,s,registry)
    if name=='code': return codecheck(a,s,image)
    if name=='json':
        try:
            obj=json.loads(s)
            return json.dumps(obj,sort_keys=True)==json.dumps(json.loads(a),sort_keys=True)
        except (ValueError,RecursionError): return False
    if name=='math':
        from decimal import Decimal
        m=re.search(r'####\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*\.?\s*$',s)
        return bool(m and Decimal(m[1].replace(',',''))==Decimal(a.replace(',','')))
    return s.strip().casefold()==a.casefold()
