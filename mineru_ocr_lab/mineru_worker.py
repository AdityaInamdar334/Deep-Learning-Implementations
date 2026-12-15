import argparse
import json
import subprocess
import time
from pathlib import Path

import pypdfium2 as pdfium
import torch
from mineru_vl_utils import MinerUClient
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration


MODEL_ID = "opendatalab/MinerU2.5-Pro-2605-1.2B"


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
    processor = AutoProcessor.from_pretrained(MODEL_ID, use_fast=True)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16
    ).to("cuda").eval()
    client = MinerUClient(backend="transformers", model=model, processor=processor, use_tqdm=False)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    return client, load_s


def blocks_to_markdown(blocks) -> str:
    parts = []
    for blk in blocks:
        content = (blk.content or "").strip()
        if not content:
            continue
        if blk.type == "title":
            parts.append(f"# {content}")
        elif blk.type == "equation":
            parts.append(f"$$\n{content}\n$$")
        else:
            parts.append(content)
    return "\n\n".join(parts)


def infer_one(client: MinerUClient, pdf_path: str):
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    pil_img = render_pdf_page(pdf_path)
    blocks = client.two_step_extract(pil_img)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    text = blocks_to_markdown(blocks)
    peak_alloc_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_dev_mib = device_vram_mib()
    return {
        "text": text,
        "n_blocks": len(blocks),
        "block_types": [b.type for b in blocks],
        "seconds": elapsed,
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

    client, load_s = load_model()

    if args.pdf:
        res = infer_one(client, args.pdf)
        res["load_seconds"] = load_s
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(res))
        else:
            print(res["text"])
        return

    if args.batch_json:
        jobs = json.loads(Path(args.batch_json).read_text())
        warm_pdf = args.warmup_pdf or jobs[0]["file"]
        _ = infer_one(client, warm_pdf)

        results = []
        for job in jobs:
            try:
                res = infer_one(client, job["file"])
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
