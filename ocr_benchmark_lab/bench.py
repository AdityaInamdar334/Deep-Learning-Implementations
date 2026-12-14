import argparse, json, subprocess, time, threading, re, sys, tempfile, os
from pathlib import Path
import psutil, fitz
from rapidfuzz.distance import Levenshtein
p=argparse.ArgumentParser(); p.add_argument('--backend',choices=['native','ocria','paddle'],required=True); p.add_argument('--limit',type=int); p.add_argument('--repeats',type=int,default=3); p.add_argument('--lit',default='lit'); p.add_argument('--paddle-python',default='.venv-paddle/bin/python'); p.add_argument('--resume',action='store_true'); a=p.parse_args()
rows=json.loads(Path('manifest.json').read_text()); rows=rows[:a.limit] if a.limit else rows
out=Path('results')/a.backend; out.mkdir(parents=True,exist_ok=True)
def norm(s): return ' '.join(re.sub(r'[|*#`]', ' ',s).split()).casefold()
def run(row):
    start=time.perf_counter(); peak=0; gpu_peak=None
    if a.backend=='native':
        with fitz.open(row['file']) as d: text='\n'.join(x.get_text(sort=True) for x in d)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            cmd=[a.lit,'parse',row['file'],'--format','markdown','--ocr-backend','ocria-nano'] if a.backend=='ocria' else [a.paddle_python,'paddle_worker.py',row['file'],tmp]
            with tempfile.TemporaryFile() as stdout,tempfile.TemporaryFile() as stderr:
                proc=subprocess.Popen(cmd,stdout=stdout,stderr=stderr,env={**os.environ,**({'CUDA_VISIBLE_DEVICES':''} if a.backend=='ocria' else {})}); root=psutil.Process(proc.pid)
                while proc.poll() is None:
                    if time.perf_counter()-start>90:
                        proc.kill(); proc.wait(); raise RuntimeError('Timeout after 90s')
                    try:
                        rss=0
                        for child in [root,*root.children(recursive=True)]:
                            try: rss+=child.memory_info().rss
                            except psutil.Error: pass
                        peak=max(peak,rss)
                    except psutil.Error: pass
                    if a.backend=='paddle':
                        try:
                            q=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits','-i','0'],text=True,timeout=3); gpu_peak=max(gpu_peak or 0,int(q.strip()))
                        except (OSError,ValueError,subprocess.SubprocessError): pass
                    time.sleep(.15)
                stdout.seek(0); stderr.seek(0); raw=stdout.read().decode(errors='replace'); err=stderr.read().decode(errors='replace')
                if proc.returncode: raise RuntimeError(err[-3000:])
            if a.backend=='ocria': text=raw
            else:
                files=sorted(Path(tmp).rglob('*.md'))
                if not files: raise RuntimeError('No markdown output')
                text='\n'.join(f.read_text() for f in files)
    elapsed=time.perf_counter()-start
    ref=norm(row['reference']); pred=norm(text)
    return text,dict(seconds=elapsed,cer=Levenshtein.distance(ref,pred)/len(ref),field_recall=sum(norm(f) in pred for f in row['fields'])/len(row['fields']),peak_sampled_process_rss_mb=peak/2**20 if peak else None,peak_sampled_device_vram_mib=gpu_peak)
done=set()
if a.resume and (out/'metrics.jsonl').exists():
    for line in (out/'metrics.jsonl').read_text().splitlines():
        if line.strip():
            r=json.loads(line); done.add((r['file'],r['repeat']))
for row in rows:
    for repeat in range(a.repeats):
        if (row['file'],repeat) in done: continue
        rec=dict(file=row['file'],kind=row['kind'],repeat=repeat,backend=a.backend)
        try:
            text,metrics=run(row); rec.update(metrics,status='ok'); (out/f"{Path(row['file']).stem}_{repeat}.md").write_text(text)
        except Exception as e: rec.update(status='error',error=str(e))
        with (out/'metrics.jsonl').open('a') as f: f.write(json.dumps(rec)+'\n')
        print(rec,flush=True)
