import argparse, hashlib, json, os, platform, random, shutil, subprocess, sys, traceback
from pathlib import Path
import engine, tasks
from report import report

def save(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,default=str))
    tmp.replace(path)

def read(path,default):
    return json.loads(path.read_text()) if path.exists() else default

def run(opts,out):
    binary=shutil.which(os.getenv('LLAMA_SERVER','llama-server'))
    if not binary: raise RuntimeError('Set LLAMA_SERVER or run bash setup.sh')
    monitor=engine.Monitor(opts.gpu)
    print(monitor.info)
    lock=read(Path('sources.json'),{})
    registry=image=None
    if opts.profile!='smoke':
        if not opts.allow_code: raise SystemExit('Review Docker notes in README and supply --allow-code')
        tag='python:3.12-slim'
        if 'docker' not in lock:
            subprocess.run(['docker','pull',tag],check=True)
            lock['docker']=subprocess.check_output(['docker','inspect','--format={{index .RepoDigests 0}}',tag],text=True).strip()
        image=lock['docker']
        if not tasks.codecheck(dict(test='def check(f): assert f()==3',entry_point='f'),'def f(): return 3',image):
            raise RuntimeError('Docker self-test failed')
        registry=tasks.setup_if(lock)
        save(Path('sources.json'),lock)
    items=read(out/'tasks.json',[])
    if not items:
        for i in range(dict(smoke=1,pilot=3,full=100)[opts.profile]): items.extend(tasks.custom(i))
        if registry:
            counts={}
            for item in tasks.external(lock):
                name=item['id'].split('/')[0]
                counts[name]=counts.get(name,0)+1
                if opts.profile=='full' or counts[name]<=3: items.append(item)
            save(Path('sources.json'),lock)
        save(out/'tasks.json',items)
    assert len(items)==dict(smoke=2,pilot=18,full=864)[opts.profile]
    models={}
    for size in [2,4]:
        models[size]=engine.fetch(size,lock)
        save(Path('sources.json'),lock)
    seeds=[42,43,44] if opts.profile=='full' else [42]
    total=len(items)*4*len(seeds)
    config=dict(profile=opts.profile,seeds=seeds,total=total,ctx=opts.ctx,limit=opts.limit,
                gpu_index=opts.gpu,**monitor.info,python=sys.version,os=platform.platform(),
                server=subprocess.check_output([binary,'--version'],stderr=subprocess.STDOUT,text=True).strip(),
                sources={k:v for k,v in lock.items() if opts.profile!='smoke' or k.startswith('unsloth/')},
                hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path('lab.py'),Path('tasks.py'),Path('engine.py'),out/'tasks.json',Path(binary)]})
    if read(out/'manifest.json',config)!=config: raise RuntimeError('Configuration changed. Choose a fresh --out folder.')
    save(out/'manifest.json',config)
    (out/'packages.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    records=out/'records'; records.mkdir(exist_ok=True)
    done=len(list(records.glob('*.json')))
    for seed in seeds:
        order=items.copy(); random.Random(seed).shuffle(order)
        modes=[(2,False),(4,True),(2,True),(4,False)]
        random.Random(seed+123).shuffle(modes)
        for size,think in modes:
            label=f"{size}B-{'on' if think else 'off'}"
            pending=[(t,records/f"{label}-{seed}-{t['id'].replace('/','-')}.json") for t in order]
            pending=[pair for pair in pending if not pair[1].exists()]
            if not pending: continue
            print('Loading',label,seed,flush=True)
            with engine.server(binary,models[size],think,out/f'{label}.log',opts.ctx,opts.gpu) as url:
                for t,path in pending:
                    r=monitor.measure(lambda:engine.generate(url,t['prompt'],seed,opts.limit,think))
                    reason=r.pop('_reason')
                    r['reason_tokens']=len(json.load(engine.post(url,'/tokenize',dict(content=reason,add_special=False)))['tokens']) if reason else 0
                    r.update(mode=label,seed=seed,id=t['id'],suite=t['id'].split('/')[0])
                    r['correct']=r['finish']=='stop' and tasks.score(t,r['answer'],registry,image)
                    save(path,r); done+=1
                    print(f"{done}/{total} {label} {r['id']} {r['seconds']:.2f}s {r['finish']} correct={r['correct']}",flush=True)
    report(out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('profile',choices=['smoke','pilot','full','report'])
    p.add_argument('--allow-code',action='store_true')
    p.add_argument('--out',type=Path)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--ctx',type=int,default=8192)
    p.add_argument('--limit',type=int,default=2048)
    args=p.parse_args()
    out=args.out or Path('runs')/('full' if args.profile=='report' else args.profile)
    out.mkdir(parents=True,exist_ok=True)
    try:
        if args.profile=='report': report(out)
        else: run(args,out)
    except Exception:
        (out/'error.txt').write_text(traceback.format_exc())
        raise
