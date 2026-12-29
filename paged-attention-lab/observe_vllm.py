"""Optional local vLLM observation tool, not a paged-vs-contiguous benchmark.

Requires a live compatible server and downloaded Qwen model. The CPU lab
does not depend on this script. No reference GPU run was performed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
import urllib.request

PREFIXES=("vllm:kv_cache_usage_perc","vllm:num_requests_running",
          "vllm:num_requests_waiting","vllm:num_preemptions")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url",default="http://127.0.0.1:8000")
    p.add_argument("--model",default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--requests",type=int,default=24)
    p.add_argument("--concurrency",type=int,default=4)
    p.add_argument("--long-prompt",type=int,default=2048)
    p.add_argument("--out",type=Path,default=Path("results/vllm-observation.json"))
    a=p.parse_args()
    if not (1<=a.requests<=100 and 1<=a.concurrency<=32 and 256<=a.long_prompt<=8192):
        p.error("invalid request/concurrency/prompt bounds")
    base=a.base_url.rstrip("/")
    start=time.perf_counter()
    stop=threading.Event()
    snapshots=[]
    def sample():
        while not stop.is_set():
            entry={"elapsed_s":time.perf_counter()-start}
            try:
                with urllib.request.urlopen(base+"/metrics",timeout=3) as response:
                    lines=response.read().decode().splitlines()
                entry["metrics"]=[line for line in lines if not line.startswith("#") and line.startswith(PREFIXES)]
            except Exception as e:
                entry["error"]=str(e)
            snapshots.append(entry)
            stop.wait(.25)

    def send(i):
        n=a.long_prompt if i%3==2 else 128
        # First ID differs across requests; other IDs are within Qwen vocabulary.
        ids=[20000+i]+list(range(1000,1000+n-1))
        body=json.dumps({"model":a.model,"prompt":ids,"max_tokens":64,
                         "ignore_eos":True,"temperature":0,"stream":False}).encode()
        meta={"request":i,"prompt_tokens":n,"sent_s":time.perf_counter()-start}
        t=time.perf_counter()
        try:
            req=urllib.request.Request(base+"/v1/completions",data=body,
                                      headers={"Content-Type":"application/json"})
            with urllib.request.urlopen(req,timeout=180) as response:data=json.load(response)
            meta["usage"]=data.get("usage")
            meta["success"]=True
        except Exception as e:
            meta.update(success=False,error=str(e))
        meta["wall_ms"]=(time.perf_counter()-t)*1000
        return meta
    sampler=threading.Thread(target=sample,daemon=True)
    sampler.start()
    try:
        with ThreadPoolExecutor(max_workers=a.concurrency) as pool:
            rows=list(pool.map(send,range(a.requests)))
    finally:
        stop.set();sampler.join(timeout=4)
    data={"model":a.model,"concurrency":a.concurrency,"requests":rows,
          "metrics":snapshots,"note":"Wall latency includes server and transport; samples are operational observations, not allocator proof."}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(data,indent=2)+"\n")
    print(f"Completed {sum(r['success'] for r in rows)}/{len(rows)} requests; recorded {len(snapshots)} metrics snapshots.")


if __name__=="__main__":
    main()
