"""Measure cold/warm/restarted llama-server prompt reuse; Python stdlib only."""
import argparse, csv, hashlib, json, os, platform, re, signal, socket, statistics, subprocess, time
from pathlib import Path
from urllib import request, error
from contextlib import contextmanager

def call(base, path, payload=None, timeout=180):
    data=None if payload is None else json.dumps(payload).encode()
    return request.urlopen(request.Request(base+path,data=data,headers={"Content-Type":"application/json"}),timeout=timeout)

def get_json(base,path,payload=None,timeout=180):
    with call(base,path,payload,timeout) as r:
        return json.load(r)

def metric_value(text,name):
    vals=[]
    for line in text.splitlines():
        if line.startswith(name+" ") or line.startswith(name+"{"):
            try: vals.append(float(line.split()[-1]))
            except ValueError: pass
    return sum(vals) if vals else None

def disk_loads(base):
    with call(base,"/metrics",timeout=10) as r:
        return metric_value(r.read().decode(),"llamacpp:prompt_cache_disk_loads_total")

def complete(base,tokens,n_predict,timeout):
    before=disk_loads(base)
    payload=dict(prompt=tokens,n_predict=n_predict,temperature=0,seed=42,
                 stream=True,cache_prompt=True,return_tokens=True)
    start=time.perf_counter(); first=None; final=None; parts=[]
    with call(base,"/completion",payload,timeout) as r:
        for raw in r:
            line=raw.decode("utf-8").strip()
            if not line.startswith("data:"): continue
            data=line[5:].strip()
            if data=="[DONE]": break
            obj=json.loads(data)
            if "error" in obj: raise RuntimeError(str(obj["error"]))
            content=obj.get("content","")
            if content and first is None: first=time.perf_counter()-start
            if content: parts.append(content)
            if obj.get("stop") is True: final=obj
    elapsed=time.perf_counter()-start
    if final is None: raise RuntimeError("No terminal completion event")
    if final.get("truncated"): raise RuntimeError("Prompt was truncated; increase context")
    t=final.get("timings",{})
    after=disk_loads(base)
    return dict(prompt_token_count=len(tokens),first_text_ms=None if first is None else first*1000,
        request_ms=elapsed*1000,cache_n=t.get("cache_n",final.get("tokens_cached")),
        prompt_n=t.get("prompt_n"),prompt_ms=t.get("prompt_ms"),
        predicted_n=t.get("predicted_n"),predicted_per_second=t.get("predicted_per_second"),
        disk_load_delta=None if before is None or after is None else after-before,
        text_sha256=hashlib.sha256("".join(parts).encode()).hexdigest())

def port_free(port):
    with socket.socket() as s:
        s.bind(("127.0.0.1",port))

@contextmanager
def server(args,log,cache=None):
    port_free(args.port)
    cmd=[str(args.server),"-m",str(args.model),"--host","127.0.0.1","--port",str(args.port),
         "-c",str(args.ctx),"-np","1","-ngl",args.gpu_layers,"--cache-ram",str(args.cache_ram),
         "--metrics","--no-context-shift"]
    if cache is not None:
        cache.mkdir(parents=True,exist_ok=True)
        cmd += ["--cache-disk",str(cache),"--cache-disk-max-size",str(args.disk_mib),
                "--cache-disk-min-tokens","1024"]
    base=f"http://127.0.0.1:{args.port}"
    start=time.perf_counter()
    with log.open("wb") as f:
        p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
        try:
            while time.perf_counter()-start < args.timeout:
                if p.poll() is not None: raise RuntimeError(f"Server exited; see {log}")
                try:
                    if get_json(base,"/health",timeout=3).get("status")=="ok": break
                except (OSError,ValueError): pass
                time.sleep(.25)
            else: raise TimeoutError(f"Server startup timed out; see {log}")
            yield base,(time.perf_counter()-start)*1000
        finally:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
                try: p.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    p.kill();p.wait()
                    raise RuntimeError(f"Server did not stop gracefully; disk save not verified: {log}")

def make_prompt(base,n):
    text="".join(f"Record {i:05}: The local system stores a reusable observation in its catalog.\n" for i in range(n))
    tokens=get_json(base,"/tokenize",{"content":text,"add_special":True})["tokens"]
    if len(tokens)<n: raise RuntimeError("Tokenizer produced too few tokens")
    return tokens[:n]

def run(args):
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    version=subprocess.run([str(args.server),"--version"],capture_output=True,text=True,timeout=20)
    meta={"version_output":(version.stdout+version.stderr).strip(),"model":str(args.model),
          "model_size_bytes":args.model.stat().st_size,"platform":platform.platform(),
          "python":platform.python_version(),"ctx":args.ctx,"gpu_layers":args.gpu_layers,
          "cache_ram_mib":args.cache_ram,"disk_mib":args.disk_mib,"repeats":args.repeats}
    (out/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    for trial in range(args.repeats):
        for mode in (("off","on") if trial%2==0 else ("on","off")):
            stem=f"trial{trial+1}_{mode}"; cache=out/(stem+"_cache") if mode=="on" else None
            def add(base,phase,start_ms):
                row=complete(base,tokens,args.predict,args.timeout)
                rows.append(dict(trial=trial+1,mode=mode,phase=phase,startup_ms=start_ms,**row))
                with (out/"results.csv").open("w",newline="") as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
                print(rows[-1],flush=True)
            with server(args,out/(stem+"_first.log"),cache) as (base,start_ms):
                tokens=make_prompt(base,args.prompt_tokens)
                add(base,"cold",start_ms)
                add(base,"warm",start_ms)
            with server(args,out/(stem+"_restart.log"),cache) as (base,start_ms):
                add(base,"restart",start_ms)
    summary=[]
    for mode in ("off","on"):
        for phase in ("cold","warm","restart"):
            group=[r for r in rows if r["mode"]==mode and r["phase"]==phase]
            med={k:statistics.median([r[k] for r in group if r[k] is not None]) if any(r[k] is not None for r in group) else None
                 for k in ("first_text_ms","request_ms","cache_n","prompt_n","prompt_ms","predicted_per_second","disk_load_delta")}
            summary.append(dict(mode=mode,phase=phase,n=len(group),**med))
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("Check restart disk_load_delta and cache_n; zero/unknown disk loads are not proof of a hit.")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--server",required=True,type=Path)
    p.add_argument("--model",required=True,type=Path)
    p.add_argument("--out",type=Path,default=Path("results"))
    p.add_argument("--gpu-layers",default="auto")
    p.add_argument("--ctx",type=int,default=4096)
    p.add_argument("--prompt-tokens",type=int,default=2048)
    p.add_argument("--predict",type=int,default=32)
    p.add_argument("--cache-ram",type=int,default=512)
    p.add_argument("--disk-mib",type=int,default=4096)
    p.add_argument("--port",type=int,default=18080)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--timeout",type=int,default=300)
    a=p.parse_args();a.server=a.server.resolve();a.model=a.model.resolve()
    if os.name=="nt":p.error("Use Linux/macOS or WSL for graceful SIGINT-based restart test")
    if not a.server.is_file() or not a.model.is_file():p.error("Provide existing executable and GGUF")
    if a.prompt_tokens<=1024 or a.prompt_tokens+a.predict>=a.ctx or min(a.predict,a.repeats,a.cache_ram,a.disk_mib,a.timeout)<=0:
        p.error("Require prompt >1024, prompt + predict < ctx, and positive settings")
    run(a)

if __name__=="__main__":main()
