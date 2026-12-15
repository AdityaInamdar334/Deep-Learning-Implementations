import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pypdfium2 as pdfium
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoProcessor, GenerationConfig


MODEL_ID = "nvidia/Nemotron-3.5-Parse"
TASK_PROMPT = "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"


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


def render_pdf_page(pdf_path: str, dpi: int = 200, max_edge: int = 2048):
    doc = pdfium.PdfDocument(pdf_path)
    try:
        pil_img = doc[0].render(scale=dpi / 72.0).to_pil().convert("RGB")
    finally:
        doc.close()
    pil_img.thumbnail((max_edge, max_edge))
    return pil_img


def load_model():
    t0 = time.perf_counter()
    local_dir = snapshot_download(MODEL_ID, local_files_only=True)
    if local_dir not in sys.path:
        sys.path.insert(0, local_dir)
    from nemotron_parse import postprocess_document

    dtype = torch.bfloat16
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        dtype=dtype,
    ).to("cuda").eval()
    gen_cfg = GenerationConfig.from_pretrained(MODEL_ID)
    gen_cfg.max_new_tokens = 4096
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    return model, processor, gen_cfg, postprocess_document, load_s


def infer_one(model, processor, gen_cfg, postprocess_document, pdf_path: str):
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    pil_img = render_pdf_page(pdf_path)
    inputs = processor(
        images=[pil_img],
        text=TASK_PROMPT,
        return_tensors="pt",
        add_special_tokens=False,
    )
    inputs = {
        k: v.to(device="cuda", dtype=torch.bfloat16) if v.is_floating_point() else v.to("cuda")
        for k, v in inputs.items()
    }
    with torch.inference_mode():
        output_ids = model.generate(**inputs, generation_config=gen_cfg)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    raw_output = processor.batch_decode(output_ids, skip_special_tokens=False)[0]
    n_tokens = int(output_ids.shape[1])
    parse_ok = True
    n_blocks = 0
    try:
        doc = postprocess_document(raw_output, image_size=pil_img.size)
        md_text = doc["markdown"]
        n_blocks = len(doc.get("blocks", []))
    except Exception:
        parse_ok = False
        md_text = re.sub(r"<[^>]+>", " ", raw_output)
        md_text = " ".join(md_text.split())

    peak_alloc_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_dev_mib = device_vram_mib()
    return {
        "text": md_text,
        "raw_output": raw_output,
        "parse_ok": parse_ok,
        "n_blocks": n_blocks,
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
    args = p.parse_args()

    model, processor, gen_cfg, postprocess_document, load_s = load_model()

    if args.pdf:
        res = infer_one(model, processor, gen_cfg, postprocess_document, args.pdf)
        res["load_seconds"] = load_s
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(res))
        else:
            print(res["text"])
        return

    if args.batch_json:
        jobs = json.loads(Path(args.batch_json).read_text())
        warm_pdf = args.warmup_pdf or jobs[0]["file"]
        _ = infer_one(model, processor, gen_cfg, postprocess_document, warm_pdf)

        results = []
        for job in jobs:
            try:
                res = infer_one(model, processor, gen_cfg, postprocess_document, job["file"])
                Path(job["out_md"]).write_text(res["text"])
                results.append(
                    {
                        "file": job["file"],
                        "repeat": job["repeat"],
                        "status": "ok",
                        "load_seconds": load_s,
                        **{k: v for k, v in res.items() if k not in ("text", "raw_output")},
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
