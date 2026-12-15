import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

if not os.environ.get("CC") and not shutil.which("gcc") and not shutil.which("cc"):
    _zig_cc = Path(sys.executable).parent / "zig-cc"
    if _zig_cc.exists():
        os.environ["CC"] = str(_zig_cc)

import numpy as np
import pypdfium2 as pdfium
import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration


MODEL_ID = "ByteDance/Dolphin-v2"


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


def render_pdf_page(pdf_path: str, dpi: int = 180, max_edge: int = 1600) -> Image.Image:
    doc = pdfium.PdfDocument(pdf_path)
    try:
        pil_img = doc[0].render(scale=dpi / 72.0).to_pil().convert("RGB")
    finally:
        doc.close()
    pil_img.thumbnail((max_edge, max_edge))
    return pil_img


def resize_img(image: Image.Image, max_size: int = 1600, min_size: int = 28) -> Image.Image:
    width, height = image.size
    if max(width, height) < max_size and min(width, height) >= min_size:
        return image
    if max(width, height) > max_size:
        if width > height:
            new_w = max_size
            new_h = int(height * (max_size / width))
        else:
            new_h = max_size
            new_w = int(width * (max_size / height))
        image = image.resize((new_w, new_h))
        width, height = image.size
    if min(width, height) < min_size:
        if width < height:
            new_w = min_size
            new_h = int(height * (min_size / width))
        else:
            new_h = min_size
            new_w = int(width * (min_size / height))
        image = image.resize((new_w, new_h))
    return image


def smart_resize(height: int, width: int, factor: int = 28, min_pixels: int = 784, max_pixels: int = 2560000):
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def process_coordinates(coords, pil_image: Image.Image):
    original_w, original_h = pil_image.size[:2]
    resized_pil = resize_img(pil_image)
    rw, rh = resized_pil.size
    rh, rw = smart_resize(rh, rw, factor=28, min_pixels=784, max_pixels=2560000)
    w_ratio, h_ratio = original_w / rw, original_h / rh
    x1 = max(0, min(int(coords[0] * w_ratio), original_w - 1))
    y1 = max(0, min(int(coords[1] * h_ratio), original_h - 1))
    x2 = max(x1 + 1, min(int(coords[2] * w_ratio), original_w))
    y2 = max(y1 + 1, min(int(coords[3] * h_ratio), original_h))
    return x1, y1, x2, y2


def parse_layout_string(bbox_str: str):
    parsed = []
    segments = []
    for seg in bbox_str.split("[PAIR_SEP]"):
        segments.extend(seg.split("[RELATION_SEP]"))
    for segment in segments:
        segment = segment.strip()
        if not segment:
            continue
        m_coord = re.search(r"\[(\d*\.?\d+),(\d*\.?\d+),(\d*\.?\d+),(\d*\.?\d+)\]", segment)
        m_labels = re.findall(r"\]\[([^\]]+)\]", segment)
        if m_coord and m_labels:
            coords = [float(m_coord.group(i)) for i in range(1, 5)]
            parsed.append((coords, m_labels[0].strip()))
        elif m_coord:
            rest = segment[m_coord.end() :].strip()
            if rest:
                coords = [float(m_coord.group(i)) for i in range(1, 5)]
                parsed.append((coords, rest.split()[0]))
    return parsed


def load_model():
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    processor.tokenizer.padding_side = "left"
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=torch.bfloat16,
    ).eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    return model, processor, load_s


def dolphin_chat(model, processor, prompts, images, max_new_tokens: int = 2048):
    is_batch = isinstance(images, list)
    if not is_batch:
        images = [images]
        prompts = [prompts]
    elif not isinstance(prompts, list):
        prompts = [prompts] * len(images)

    proc_imgs = [resize_img(img) for img in images]
    texts = []
    for img, q in zip(proc_imgs, prompts):
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": q}]}]
        texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    inputs = processor(text=texts, images=proc_imgs, padding=True, return_tensors="pt")
    inputs = {
        k: v.to(device="cuda", dtype=torch.bfloat16) if v.is_floating_point() else v.to("cuda")
        for k, v in inputs.items()
    }
    with torch.inference_mode():
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)]
    results = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return results if is_batch else results[0]


def infer_one(model, processor, pdf_path: str, max_batch_size: int = 4):
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    pil_img = render_pdf_page(pdf_path)

    # Stage 1: Layout & reading order anchors
    t_s1 = time.perf_counter()
    layout_str = dolphin_chat(model, processor, "Parse the reading order of this document.", pil_img)
    torch.cuda.synchronize()
    stage1_s = time.perf_counter() - t_s1

    layout_items = parse_layout_string(layout_str)

    # Stage 2: Heterogeneous element recognition
    t_s2 = time.perf_counter()
    groups = {"tab": [], "equ": [], "code": [], "text": []}
    block_types = []
    for idx, (coords, label) in enumerate(layout_items):
        x1, y1, x2, y2 = process_coordinates(coords, pil_img)
        crop = pil_img.crop((x1, y1, x2, y2))
        if crop.size[0] <= 3 or crop.size[1] <= 3:
            continue
        block_types.append(label)
        if label == "fig":
            continue
        item = {"crop": crop, "label": label, "order": idx}
        if label == "tab":
            groups["tab"].append(item)
        elif label == "equ":
            groups["equ"].append(item)
        elif label == "code":
            groups["code"].append(item)
        else:
            groups["text"].append(item)

    prompt_map = {
        "tab": "Parse the table in the image.",
        "equ": "Read formula in the image.",
        "code": "Read code in the image.",
        "text": "Read text in the image.",
    }
    recognized = []
    for key, items in groups.items():
        if not items:
            continue
        prompt = prompt_map[key]
        for start in range(0, len(items), max_batch_size):
            batch = items[start : start + max_batch_size]
            outs = dolphin_chat(model, processor, [prompt] * len(batch), [b["crop"] for b in batch])
            for elem, txt in zip(batch, outs):
                recognized.append((elem["order"], elem["label"], txt))

    if not recognized:
        fallback = dolphin_chat(model, processor, "Read text in the image.", pil_img)
        recognized.append((0, "text", fallback))

    recognized.sort(key=lambda x: x[0])
    torch.cuda.synchronize()
    stage2_s = time.perf_counter() - t_s2
    elapsed = time.perf_counter() - t0

    parts = [txt.strip() for _, _, txt in recognized if txt.strip()]
    md_text = "\n\n".join(parts)
    peak_alloc_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_dev_mib = device_vram_mib()
    return {
        "text": md_text,
        "layout_raw": layout_str,
        "n_blocks": len(recognized),
        "block_types": block_types,
        "stage1_seconds": round(stage1_s, 4),
        "stage2_seconds": round(stage2_s, 4),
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
    p.add_argument("--max-batch-size", type=int, default=4)
    args = p.parse_args()

    model, processor, load_s = load_model()

    if args.pdf:
        res = infer_one(model, processor, args.pdf, args.max_batch_size)
        res["load_seconds"] = load_s
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(res))
        else:
            print(res["text"])
        return

    if args.batch_json:
        jobs = json.loads(Path(args.batch_json).read_text())
        warm_pdf = args.warmup_pdf or jobs[0]["file"]
        _ = infer_one(model, processor, warm_pdf, args.max_batch_size)

        results = []
        for job in jobs:
            try:
                res = infer_one(model, processor, job["file"], args.max_batch_size)
                Path(job["out_md"]).write_text(res["text"])
                results.append(
                    {
                        "file": job["file"],
                        "repeat": job["repeat"],
                        "status": "ok",
                        "load_seconds": load_s,
                        **{k: v for k, v in res.items() if k not in ("text", "layout_raw")},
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
