import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import pypdfium2 as pdfium
import torch
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig


MODEL_ID = "deepseek-ai/DeepSeek-OCR-2"

BACKEND_SPECS = {
    "deepseek-ocr2-nf4-md": {
        "prompt": "<image>\n<|grounding|>Convert the document to markdown.",
        "dpi": 200,
        "base_size": 1024,
        "image_size": 768,
        "crop_mode": True,
    },
    "deepseek-ocr2-nf4-free": {
        "prompt": "<image>\nFree OCR.",
        "dpi": 200,
        "base_size": 1024,
        "image_size": 768,
        "crop_mode": True,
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


def render_pdf_to_png(pdf_path: str, png_path: str, dpi: int):
    doc = pdfium.PdfDocument(pdf_path)
    try:
        pil_img = doc[0].render(scale=dpi / 72.0).to_pil().convert("RGB")
    finally:
        doc.close()
    pil_img.save(png_path, format="PNG")


def load_model():
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModel.from_pretrained(
        MODEL_ID,
        _attn_implementation="eager",
        quantization_config=bnb_config,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        use_safetensors=True,
    )
    model.eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    return model, tokenizer, load_s


def infer_one(model, tokenizer, spec: dict, pdf_path: str):
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        img_path = str(Path(tmp) / "page.png")
        out_dir = str(Path(tmp) / "out")
        render_pdf_to_png(pdf_path, img_path, spec["dpi"])
        text = model.infer(
            tokenizer,
            prompt=spec["prompt"],
            image_file=img_path,
            output_path=out_dir,
            base_size=spec["base_size"],
            image_size=spec["image_size"],
            crop_mode=spec["crop_mode"],
            save_results=False,
            eval_mode=True,
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    text = text or ""
    n_tokens = len(tokenizer.encode(text, add_special_tokens=False))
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
    p.add_argument("--backend", choices=list(BACKEND_SPECS.keys()), required=True)
    p.add_argument("--pdf")
    p.add_argument("--out-json")
    p.add_argument("--batch-json")
    p.add_argument("--warmup-pdf")
    args = p.parse_args()

    spec = BACKEND_SPECS[args.backend]
    model, tokenizer, load_s = load_model()

    if args.pdf:
        res = infer_one(model, tokenizer, spec, args.pdf)
        res["load_seconds"] = load_s
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(res))
        else:
            print(res["text"])
        return

    if args.batch_json:
        jobs = json.loads(Path(args.batch_json).read_text())
        warm_pdf = args.warmup_pdf or jobs[0]["file"]
        _ = infer_one(model, tokenizer, spec, warm_pdf)

        results = []
        for job in jobs:
            try:
                res = infer_one(model, tokenizer, spec, job["file"])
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
