import re, contextlib, json, os, socket, subprocess, threading, time, urllib.request
from pathlib import Path

def fetch(size,lock):
    from huggingface_hub import HfApi,hf_hub_download
    repo=f'unsloth/Qwen3.5-{size}B-GGUF'
    if repo not in lock: lock[repo]=HfApi().model_info(repo).sha
    return hf_hub_download(repo,f'Qwen3.5-{size}B-Q4_K_M.gguf',revision=lock[repo])

def post(url,path,data):
    return urllib.request.urlopen(urllib.request.Request(url+path,json.dumps(data).encode(),{'Content-Type':'application/json'}),timeout=600)

@contextlib.contextmanager
def server(binary,model,think,log,ctx,index):
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        port=s.getsockname()[1]
    url=f'http://127.0.0.1:{port}'
    cmd=[binary,'-m',model,'--host','127.0.0.1','--port',str(port),'-ngl','99','-np','1','-c',str(ctx),
         '--jinja','--reasoning-format','deepseek','--chat-template-kwargs',json.dumps({'enable_thinking':think})]
    with log.open('a') as f:
        offset=log.stat().st_size
        print(cmd,file=f,flush=True)
        proc=subprocess.Popen(cmd,stdout=f,stderr=f,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(index)))
        try:
            for _ in range(240):
                if proc.poll() is not None: raise RuntimeError(f'Server exited. See {log}')
                try:
                    with urllib.request.urlopen(url+'/health',timeout=2) as r:
                        if r.status==200: break
                except OSError: time.sleep(1)
            else: raise TimeoutError(str(log))
            startup=log.read_bytes()[offset:].decode(errors='replace')
            layers=re.findall(r'offloaded (\d+)/(\d+) layers to GPU',startup)
            if not layers or layers[-1][0]!=layers[-1][1] or int(layers[-1][0])==0 or 'CUDA' not in startup:
                raise RuntimeError(f'Cannot verify full CUDA layer offload. Inspect {log} for layer counts and backend.')
            probe=generate(url,'Compute 37 times 19. Give the number.',42,192,think)
            if bool(probe['reason_chunks'])!=think:
                raise RuntimeError(f'Mode check failed for thinking={think}. Check llama.cpp template and {log}')
            yield url
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(12)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()

def generate(url,prompt,seed,limit,think):
    payload=dict(messages=[dict(role='user',content=prompt)],stream=True,stream_options={'include_usage':True},
                 seed=seed,temperature=0.6,top_p=0.95,top_k=20,min_p=0.0,repeat_penalty=1.0,
                 cache_prompt=False,max_tokens=limit,chat_template_kwargs={'enable_thinking':think})
    start=time.perf_counter()
    first=visible=finish=None
    answer=[]; reason=[]; timings={}; usage={}
    with post(url,'/v1/chat/completions',payload) as response:
        for line in response:
            if not line.startswith(b'data:'): continue
            raw=line[5:].strip()
            if raw==b'[DONE]': break
            event=json.loads(raw)
            if 'error' in event: raise RuntimeError(event['error'])
            timings.update(event.get('timings') or {})
            usage.update(event.get('usage') or {})
            for c in event.get('choices',[]):
                d=c.get('delta',{})
                a=d.get('content') or ''
                b=d.get('reasoning_content') or d.get('reasoning') or ''
                now=time.perf_counter()-start
                if (a or b) and first is None: first=now
                if a.strip() and visible is None: visible=now
                if a: answer.append(a)
                if b: reason.append(b)
                finish=c.get('finish_reason') or finish
    seconds=time.perf_counter()-start
    if not finish: raise RuntimeError('Incomplete stream')
    if '<think>' in ''.join(answer) or (reason and not think): raise RuntimeError('Reasoning mode mismatch')
    return dict(answer=''.join(answer),seconds=seconds,first_s=first,visible_s=visible,finish=finish,
                tokens=usage.get('completion_tokens',timings.get('predicted_n')),
                prompt_tokens=usage.get('prompt_tokens',timings.get('prompt_n')),
                decode_tps=timings.get('predicted_per_second'),reason_chunks=len(reason),_reason=''.join(reason))

class Monitor:
    def __init__(self,index):
        import pynvml as nv
        nv.nvmlInit()
        self.nv=nv
        self.h=nv.nvmlDeviceGetHandleByIndex(index)
        self.info=dict(gpu=nv.nvmlDeviceGetName(self.h),driver=nv.nvmlSystemGetDriverVersion(),
                       vram_mib=nv.nvmlDeviceGetMemoryInfo(self.h).total/2**20)
    def read(self,fn,*args):
        try: return getattr(self.nv,'nvmlDeviceGet'+fn)(self.h,*args)
        except self.nv.NVMLError: return None
    def measure(self,fn):
        samples=[]; stop=threading.Event()
        def sample():
            while True:
                mem=self.read('MemoryInfo')
                samples.append((time.monotonic(),self.read('PowerUsage'),self.read('Temperature',0),mem.used/2**20 if mem else None))
                if stop.wait(.1): break
        t=threading.Thread(target=sample)
        t.start()
        try: row=fn()
        finally: stop.set(); t.join()
        samples.append((time.monotonic(),self.read('PowerUsage'),None,None))
        def peak(i): return max((s[i] for s in samples if s[i] is not None),default=None)
        watts=joules=None
        if all(s[1] is not None for s in samples):
            joules=sum((b[0]-a[0])*(a[1]+b[1])/2000 for a,b in zip(samples,samples[1:]))
            watts=joules/(samples[-1][0]-samples[0][0])
        row.update(joules=joules,watts=watts,peak_mib=peak(3),peak_c=peak(2))
        return row
