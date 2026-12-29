"""Optional Qwen2.5-0.5B / vLLM local run; run each layout in a fresh process.

Not executed for the article. Requires a supported CUDA vLLM installation,
available video memory and model downloads. Records actual hits if exposed
by the installed vLLM version, not synthetic simulation counts.
"""
import argparse
import json
import time
from pathlib import Path


def make_prompt(i, offset, common):
    # Remain inside the public Qwen2.5-0.5B vocabulary.
    shared=list(range(1000,1000+common))
    unique_id=20000+i
    unique_tail=list(range(30000+128*i,30000+128*i+127))
    return shared[:offset]+[unique_id]+shared[offset:]+unique_tail


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layout",choices=["early","late"],required=True)
    p.add_argument("--requests",type=int,default=20)
    p.add_argument("--shared-tokens",type=int,default=8192)
    p.add_argument("--gpu-memory-utilization",type=float,default=.75)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if not (64<=a.shared_tokens<=8192 and 2<=a.requests<=100):
        p.error("shared length 64 to 8192, request count 2 to 100")
    if not 0<a.gpu_memory_utilization<1:
        p.error("gpu memory utilization must be in (0,1)")
    import vllm
    import torch
    from vllm import LLM, SamplingParams
    model_id="Qwen/Qwen2.5-0.5B"
    llm=LLM(model=model_id,dtype="float16",enable_prefix_caching=True,
            max_model_len=a.shared_tokens+129,max_num_seqs=1,
            gpu_memory_utilization=a.gpu_memory_utilization,enforce_eager=True)
    params=SamplingParams(temperature=0,max_tokens=1)
    # Warm the execution path with a disjoint prompt, not a measured request.
    llm.generate([{"prompt_token_ids":[50000]*min(a.shared_tokens,256)}],params,use_tqdm=False)
    rows=[]
    offset=64 if a.layout=="early" else a.shared_tokens
    for i in range(a.requests):
        ids=make_prompt(i,offset,a.shared_tokens)
        start=time.perf_counter()
        out=llm.generate([{"prompt_token_ids":ids}],params,use_tqdm=False)[0]
        elapsed=(time.perf_counter()-start)*1000
        rows.append({"request":i+1,"prompt_tokens":len(ids),
                     "num_cached_tokens":getattr(out,"num_cached_tokens",None),
                     "offline_wall_ms":elapsed})
    data={"model":model_id,"vllm":vllm.__version__,"torch":torch.__version__,
          "gpu":torch.cuda.get_device_name() if torch.cuda.is_available() else None,
          "layout":a.layout,"shared_tokens":a.shared_tokens,
          "note":"Offline wall latency includes generation and engine overhead, not isolated prefill or serving TTFT. Null hit counts mean unavailable.",
          "rows":rows}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps(data,indent=2))


if __name__=="__main__":
    main()
