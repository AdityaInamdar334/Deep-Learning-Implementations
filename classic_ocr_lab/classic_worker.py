import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium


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


def sort_boxes_reading_order(items):
    """Group boxes into horizontal lines (within 0.6*median_height) and sort top-to-bottom, left-to-right."""
    if not items:
        return ""
    heights = [max(1.0, it["y2"] - it["y1"]) for it in items]
    line_tol = max(8.0, 0.55 * float(np.median(heights)))
    items.sort(key=lambda it: (it["yc"], it["x1"]))
    lines = []
    for it in items:
        if not lines or abs(it["yc"] - lines[-1]["yc"]) > line_tol:
            lines.append({"yc": it["yc"], "items": [it]})
        else:
            lines[-1]["items"].append(it)
            lines[-1]["yc"] = float(np.mean([x["yc"] for x in lines[-1]["items"]]))
    out = []
    for ln in lines:
        ln["items"].sort(key=lambda x: x["x1"])
        out.append(" ".join(x["text"].strip() for x in ln["items"] if x["text"].strip()))
    return "\n".join(out)


def load_backend(backend: str):
    t0 = time.perf_counter()
    if backend == "rapidocr-cpu":
        from rapidocr import RapidOCR
        engine = RapidOCR()
    elif backend in ("easyocr-cpu", "easyocr-gpu"):
        import easyocr
        use_gpu = backend == "easyocr-gpu"
        engine = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)
    else:
        raise ValueError(f"Unknown backend: {backend}")
    load_s = time.perf_counter() - t0
    return engine, load_s


def infer_one(backend: str, engine, pdf_path: str):
    if backend == "easyocr-gpu":
        import torch
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    pil_img = render_pdf_page(pdf_path)
    arr = np.array(pil_img)

    items = []
    if backend == "rapidocr-cpu":
        res = engine(arr)
        boxes = getattr(res, "boxes", None)
        txts = getattr(res, "txts", None)
        if boxes is not None and txts is not None:
            for box, txt in zip(boxes, txts):
                xs = [float(p[0]) for p in box]
                ys = [float(p[1]) for p in box]
                items.append({
                    "x1": min(xs), "x2": max(xs),
                    "y1": min(ys), "y2": max(ys),
                    "yc": 0.5 * (min(ys) + max(ys)),
                    "text": str(txt),
                })
    else:
        results = engine.readtext(arr, detail=1, paragraph=False)
        for box, txt, _conf in results:
            xs = [float(p[0]) for p in box]
            ys = [float(p[1]) for p in box]
            items.append({
                "x1": min(xs), "x2": max(xs),
                "y1": min(ys), "y2": max(ys),
                "yc": 0.5 * (min(ys) + max(ys)),
                "text": str(txt),
            })

    if backend == "easyocr-gpu":
        import torch
        torch.cuda.synchronize()
        peak_torch = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
        peak_dev = device_vram_mib()
    else:
        peak_torch = 0.0
        peak_dev = 0

    elapsed = time.perf_counter() - t0
    text = sort_boxes_reading_order(items)
    return {
        "text": text,
        "n_boxes": len(items),
        "seconds": elapsed,
        "peak_torch_vram_mib": peak_torch,
        "peak_device_vram_mib": peak_dev,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["rapidocr-cpu", "easyocr-cpu", "easyocr-gpu"], required=True)
    p.add_argument("--pdf")
    p.add_argument("--out-json")
    p.add_argument("--batch-json")
    p.add_argument("--warmup-pdf")
    args = p.parse_args()

    engine, load_s = load_backend(args.backend)

    if args.pdf:
        res = infer_one(args.backend, engine, args.pdf)
        res["load_seconds"] = load_s
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(res))
        else:
            print(res["text"])
        return

    if args.batch_json:
        jobs = json.loads(Path(args.batch_json).read_text())
        warm_pdf = args.warmup_pdf or jobs[0]["file"]
        _ = infer_one(args.backend, engine, warm_pdf)

        results = []
        for job in jobs:
            try:
                res = infer_one(args.backend, engine, job["file"])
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
