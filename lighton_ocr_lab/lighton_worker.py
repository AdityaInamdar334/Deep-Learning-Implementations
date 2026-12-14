import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

_zig_cc = Path(__file__).resolve().parent / ".venv" / "bin" / "zig-cc"
if _zig_cc.exists():
    os.environ.setdefault("CC", str(_zig_cc))
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import pypdfium2 as pdfium
import torch


MODEL_SPECS = {
    "lighton-3-0.8b": {
        "model_id": "lightonai/LightOnOCR-3-0.8B",
        "arch": "qwen3_5",
        "dpi": 400,
        "max_edge": 2048,
        "prompt": "",
    },
    "lighton-3-0.8b-grounding": {
        "model_id": "lightonai/LightOnOCR-3-0.8B",
        "arch": "qwen3_5",
        "dpi": 400,
        "max_edge": 2048,
        "prompt": "grounding",
    },
    "lighton-3-1b": {
        "model_id": "lightonai/LightOnOCR-3-1B",
        "arch": "lighton",
        "dpi": 200,
        "max_edge": 1540,
        "prompt": "",
    },
    "lighton-3-1b-grounding": {
        "model_id": "lightonai/LightOnOCR-3-1B",
        "arch": "lighton",
        "dpi": 200,
        "max_edge": 1540,
        "prompt": "grounding",
    },
}


def device_vram_mib() -> int | None:
    try:
        q = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
            text=True,
            timeout=3,
        )
        return int(q.strip())
    except Exception:
        return None


def render_pdf_page(pdf_path: str, dpi: int, max_edge: int):
    doc = pdfium.PdfDocument(pdf_path)
    try:
        page = doc[0]
        pil_img = page.render(scale=dpi / 72.0).to_pil().convert("RGB")
    finally:
        doc.close()
    pil_img.thumbnail((max_edge, max_edge))
    return pil_img


def load_model(spec: dict):
    t0 = time.perf_counter()
    dtype = torch.bfloat16
    if spec["arch"] == "qwen3_5":
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        processor = AutoProcessor.from_pretrained(spec["model_id"])
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            spec["model_id"], dtype=dtype
        ).to("cuda")
    else:
        from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor

        processor = LightOnOcrProcessor.from_pretrained(spec["model_id"])
        model = LightOnOcrForConditionalGeneration.from_pretrained(
            spec["model_id"], dtype=dtype
        ).to("cuda")
    model.eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    return model, processor, dtype, load_s


def infer_one(model, processor, dtype, spec: dict, pdf_path: str, max_new_tokens: int = 2048):
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    pil_img = render_pdf_page(pdf_path, spec["dpi"], spec["max_edge"])

    content = [{"type": "image", "image": pil_img}]
    if spec["prompt"]:
        content.append({"type": "text", "text": spec["prompt"]})
    conversation = [{"role": "user", "content": content}]

    kwargs = dict(
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    if spec["arch"] == "qwen3_5":
        kwargs["enable_thinking"] = False

    inputs = processor.apply_chat_template(conversation, **kwargs)
    inputs = {
        k: v.to(device="cuda", dtype=dtype) if v.is_floating_point() else v.to("cuda")
        for k, v in inputs.items()
    }

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    gen_ids = output_ids[0, inputs["input_ids"].shape[1] :]
    n_tokens = int(gen_ids.shape[0])
    text = processor.decode(gen_ids, skip_special_tokens=True)
    peak_alloc_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_dev_mib = device_vram_mib()
    return {
        "text": text,
        "seconds": elapsed,
        "output_tokens": n_tokens,
        "tokens_per_sec": (n_tokens / elapsed) if elapsed > 0 else 0.0,
        "peak_torch_vram_mib": round(peak_alloc_mib, 1),
        "peak_device_vram_mib": peak_dev_mib,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=list(MODEL_SPECS.keys()), required=True)
    p.add_argument("--pdf", help="Single PDF path (cold CLI mode)")
    p.add_argument("--out-json", help="Output JSON file path for single PDF mode")
    p.add_argument("--batch-json", help="JSON file of [{file, repeat, out_md}, ...] for warm persistent mode")
    p.add_argument("--warmup-pdf", help="Optional warmup PDF excluded from timing")
    p.add_argument("--max-new-tokens", type=int, default=2048)
    args = p.parse_args()

    spec = MODEL_SPECS[args.backend]
    model, processor, dtype, load_s = load_model(spec)

    if args.pdf:
        res = infer_one(model, processor, dtype, spec, args.pdf, args.max_new_tokens)
        res["load_seconds"] = load_s
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(res))
        else:
            print(res["text"])
        return

    if args.batch_json:
        jobs = json.loads(Path(args.batch_json).read_text())
        warm_pdf = args.warmup_pdf or jobs[0]["file"]
        _ = infer_one(model, processor, dtype, spec, warm_pdf, args.max_new_tokens)

        results = []
        for job in jobs:
            try:
                res = infer_one(model, processor, dtype, spec, job["file"], args.max_new_tokens)
                Path(job["out_md"]).write_text(res["text"])
                results.append(
                    {
                        "file": job["file"],
                        "repeat": job["repeat"],
                        "status": "ok",
                        "load_seconds": load_s,
                        **{k: v for k, v in res.items() if k != "text"},
                    }
                )
            except Exception as e:
                results.append(
                    {
                        "file": job["file"],
                        "repeat": job["repeat"],
                        "status": "error",
                        "error": str(e),
                    }
                )
            print(json.dumps(results[-1]), flush=True)
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
