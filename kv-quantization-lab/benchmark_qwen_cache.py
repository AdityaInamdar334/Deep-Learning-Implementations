"""Optional actual Transformers benchmark; not executed for the article.

Run each cache mode in its own process on a CUDA device. Peak allocated
memory includes the model and generation temporaries, not just the KV cache.
"""
import argparse
import json
import time
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["dynamic","quantized"],required=True)
    p.add_argument("--bits",type=int,choices=[2,4],default=4)
    p.add_argument("--tokens",type=int,default=1024)
    p.add_argument("--steps",type=int,default=32)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if min(a.tokens,a.steps,a.repeats)<1 or a.tokens+a.steps>32768:
        p.error("positive settings within model context limit required")
    import torch
    import transformers
    from transformers import AutoModelForCausalLM
    if not torch.cuda.is_available():
        raise RuntimeError("optional benchmark requires a supported CUDA device")
    model_id="Qwen/Qwen2.5-0.5B"
    model=AutoModelForCausalLM.from_pretrained(model_id,torch_dtype=torch.float16).to("cuda").eval()
    rng=torch.Generator(device="cpu").manual_seed(42)
    ids=torch.randint(100,10000,(1,a.tokens),generator=rng).to("cuda")
    mask=torch.ones_like(ids)
    def run():
        options={"cache_implementation":a.mode}
        if a.mode=="quantized":
            options["cache_config"]={"backend":"quanto","nbits":a.bits,
                                     "axis_key":0,"axis_value":0,"q_group_size":64,
                                     "residual_length":128}
        return model.generate(input_ids=ids,attention_mask=mask,max_new_tokens=a.steps,
                              min_new_tokens=a.steps,do_sample=False,use_cache=True,
                              pad_token_id=model.config.eos_token_id,**options)
    rows=[]
    with torch.inference_mode():
        warm=run();del warm
        for _ in range(a.repeats):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before=torch.cuda.memory_allocated()
            start=time.perf_counter()
            out=run();torch.cuda.synchronize()
            rows.append({"wall_ms":(time.perf_counter()-start)*1000,
                         "allocated_before_bytes":before,
                         "peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                         "generated_ids":out[0,a.tokens:].cpu().tolist()})
            del out
    data={"model":model_id,"torch":torch.__version__,"transformers":transformers.__version__,
          "gpu":torch.cuda.get_device_name(),"mode":a.mode,"bits":a.bits if a.mode=="quantized" else None,
          "tokens":a.tokens,"steps":a.steps,"note":"Generation wall time and torch peak allocation; synthetic prompts, not a language-quality evaluation.",
          "rows":rows}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps(data,indent=2))


if __name__=="__main__":
    main()
