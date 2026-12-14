import argparse
import gc
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")

import paddle
from paddlex.inference.models.doc_vlm.modeling import PaddleOCRVLForConditionalGeneration
from paddleocr import PaddleOCRVL

# Stage weight loading on CPU so PaddleOCR-VL-1.8 fits cleanly in 6 GB VRAM
_orig_from_pretrained = PaddleOCRVLForConditionalGeneration.from_pretrained.__func__


@classmethod
def _cpu_staged_from_pretrained(cls, *args, **kwargs):
    cur = paddle.device.get_device()
    paddle.device.set_device("cpu")
    try:
        model = _orig_from_pretrained(cls, *args, **kwargs)
    finally:
        paddle.device.set_device(cur)
    model = model.to(cur)
    gc.collect()
    paddle.device.synchronize()
    return model


PaddleOCRVLForConditionalGeneration.from_pretrained = _cpu_staged_from_pretrained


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch-json", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--warmup-pdf")
    args = p.parse_args()

    t_load = time.perf_counter()
    pipeline = PaddleOCRVL(pipeline_version="v1.8", device="gpu:0", use_queues=False)
    load_s = time.perf_counter() - t_load

    jobs = json.loads(Path(args.batch_json).read_text())
    warm_pdf = args.warmup_pdf or jobs[0]["file"]
    with tempfile.TemporaryDirectory() as tmp:
        for res in pipeline.predict(input=warm_pdf):
            res.save_to_markdown(save_path=tmp)

    results = []
    for job in jobs:
        t0 = time.perf_counter()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                for res in pipeline.predict(input=job["file"]):
                    res.save_to_markdown(save_path=tmp)
                files = sorted(Path(tmp).rglob("*.md"))
                if not files:
                    raise RuntimeError("No markdown output")
                text = "\n".join(f.read_text() for f in files)
            elapsed = time.perf_counter() - t0
            Path(job["out_md"]).write_text(text)
            rec = {
                "file": job["file"],
                "repeat": job["repeat"],
                "status": "ok",
                "load_seconds": load_s,
                "seconds": elapsed,
                "peak_device_vram_mib": device_vram_mib(),
            }
        except Exception as e:
            rec = {
                "file": job["file"],
                "repeat": job["repeat"],
                "status": "error",
                "error": str(e),
            }
        results.append(rec)
        print(json.dumps(rec), flush=True)

    Path(args.out_json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
