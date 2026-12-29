"""Optional real-model experiment. Requires PyTorch and Transformers.

The default is deliberately modest. No claims of measured results from this
script are included in the article; run it on your own hardware.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

MODEL = "Qwen/Qwen2.5-0.5B"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contexts", type=int, nargs="+", default=[256, 1024, 4096])
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    p.add_argument("--output", type=Path, default=Path("results/qwen-local.json"))
    a = p.parse_args()
    if min(a.contexts) < 1 or a.steps < 1 or a.warmup < 0:
        p.error("contexts and steps must be positive; warmup must be nonnegative")
    import torch
    import transformers
    from transformers import AutoModelForCausalLM
    device = a.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float32 if device == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype,
                                                 attn_implementation="sdpa").to(device).eval()
    config = model.config
    if max(a.contexts) + a.warmup + a.steps > config.max_position_embeddings:
        p.error("context plus decode steps exceeds configured maximum")

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()

    generator = torch.Generator(device="cpu").manual_seed(42)
    records = []
    with torch.inference_mode():
        for n in a.contexts:
            ids = torch.randint(100, config.vocab_size, (1,n), generator=generator).to(device)
            # Call the backbone directly, then project only the final hidden
            # state to logits instead of materializing logits for every prompt token.
            sync()
            start = time.perf_counter()
            pre = model.model(input_ids=ids, use_cache=True)
            cache = pre.past_key_values
            token = model.lm_head(pre.last_hidden_state[:, -1:]).argmax(-1)
            sync()
            prefill_ms = (time.perf_counter() - start)*1000
            del pre, ids
            samples = []
            for step in range(a.warmup + a.steps):
                sync()
                start = time.perf_counter()
                output = model.model(input_ids=token, past_key_values=cache, use_cache=True)
                cache = output.past_key_values
                token = model.lm_head(output.last_hidden_state[:, -1:]).argmax(-1)
                sync()
                elapsed = (time.perf_counter()-start)*1000
                if step >= a.warmup:
                    samples.append(elapsed)
                del output
            records.append({"initial_context_tokens":n, "first_timed_cache_before_step":n+a.warmup,
                            "last_timed_cache_before_step":n+a.warmup+a.steps-1,
                            "prefill_ms":prefill_ms, "median_decode_ms":statistics.median(samples),
                            "samples_ms":samples})
            del cache, token
    a.output.parent.mkdir(parents=True,exist_ok=True)
    data = {"model":MODEL,"torch":torch.__version__,"transformers":transformers.__version__,
            "device":device,"dtype":str(dtype),"warmup":a.warmup,"steps":a.steps,
            "synthetic_prompt_ids":True,"cuda_device":torch.cuda.get_device_name() if device=="cuda" else None,
            "note":"Timed backbone + final-token vocabulary projection + argmax; growing cache. No tokenization or server queue.",
            "rows":records}
    a.output.write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps(data,indent=2))


if __name__ == "__main__":
    main()
