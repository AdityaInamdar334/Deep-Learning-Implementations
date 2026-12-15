import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

if not os.environ.get("CC") and not shutil.which("gcc") and not shutil.which("cc"):
    _zig_cc = Path(sys.executable).parent / "zig-cc"
    if _zig_cc.exists():
        os.environ["CC"] = str(_zig_cc)

import pypdfium2 as pdfium
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig


MODEL_ID = "LiquidAI/LFM2.5-VL-3B"

OCR_PROMPT = (
    "Transcribe ALL visible text from this document page verbatim in natural reading order "
    "(including headers, tables as Markdown tables, code snippets, formulas, and small legal footnotes). "
    "Output only the transcribed Markdown text with no commentary or explanation."
)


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


def render_pdf_page(pdf_path: str, dpi: int = 180, max_edge: int = 1600):
    doc = pdfium.PdfDocument(pdf_path)
    try:
        pil_img = doc[0].render(scale=dpi / 72.0).to_pil().convert("RGB")
    finally:
        doc.close()
    pil_img.thumbnail((max_edge, max_edge))
    return pil_img


def load_model():
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=[
            "vision_tower",
            "model.vision_tower",
            "patch_embedding",
            "multi_modal_projector",
            "model.multi_modal_projector",
            "lm_head",
        ],
    )
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=torch.bfloat16,
    ).eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    return model, processor, load_s


def infer_one(model, processor, pdf_path: str, max_new_tokens: int = 2048):
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    pil_img = render_pdf_page(pdf_path)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_img},
                {"type": "text", "text": OCR_PROMPT},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {k: v.to("cuda") for k, v in inputs.items()}
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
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
    p.add_argument("--pdf")
    p.add_argument("--out-json")
    p.add_argument("--batch-json")
    p.add_argument("--warmup-pdf")
    p.add_argument("--max-new-tokens", type=int, default=2048)
    args = p.parse_args()

    model, processor, load_s = load_model()

    if args.pdf:
        res = infer_one(model, processor, args.pdf, args.max_new_tokens)
        res["load_seconds"] = load_s
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(res))
        else:
            print(res["text"])
        return

    if args.batch_json:
        jobs = json.loads(Path(args.batch_json).read_text())
        warm_pdf = args.warmup_pdf or jobs[0]["file"]
        _ = infer_one(model, processor, warm_pdf, args.max_new_tokens)

        results = []
        for job in jobs:
            try:
                res = infer_one(model, processor, job["file"], args.max_new_tokens)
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
