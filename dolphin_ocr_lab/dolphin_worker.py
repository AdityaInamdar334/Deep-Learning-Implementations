import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
import torch
from PIL import Image
from transformers import AutoProcessor, VisionEncoderDecoderModel


MODEL_ID = "ByteDance/Dolphin"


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


def render_pdf_page(pdf_path: str, dpi: int = 200, max_edge: int = 2048) -> Image.Image:
    doc = pdfium.PdfDocument(pdf_path)
    try:
        pil_img = doc[0].render(scale=dpi / 72.0).to_pil().convert("RGB")
    finally:
        doc.close()
    pil_img.thumbnail((max_edge, max_edge))
    return pil_img


def prepare_square_padded(pil_img: Image.Image):
    arr = np.array(pil_img)
    h, w = arr.shape[:2]
    m = max(h, w)
    top = (m - h) // 2
    bottom = m - h - top
    left = (m - w) // 2
    right = m - w - left
    padded = np.pad(arr, ((top, bottom), (left, right), (0, 0)), mode="constant", constant_values=0)
    return padded, (w, h, m, m)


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
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID).to("cuda").half().eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    return model, processor, load_s


def dolphin_chat(model, processor, prompts, images):
    is_batch = isinstance(images, list)
    if not is_batch:
        images = [images]
        prompts = [prompts]
    elif not isinstance(prompts, list):
        prompts = [prompts] * len(images)

    tokenizer = processor.tokenizer
    batch_inputs = processor(images, return_tensors="pt", padding=True)
    pixel_values = batch_inputs.pixel_values.half().to("cuda")

    formatted = [f"<s>{p} <Answer/>" for p in prompts]
    prompt_inputs = tokenizer(formatted, add_special_tokens=False, return_tensors="pt", padding=True)
    decoder_input_ids = prompt_inputs.input_ids.to("cuda")
    decoder_attention_mask = prompt_inputs.attention_mask.to("cuda")

    with torch.inference_mode():
        outputs = model.generate(
            pixel_values=pixel_values,
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            min_length=1,
            max_length=4096,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
            bad_words_ids=[[tokenizer.unk_token_id]],
            return_dict_in_generate=True,
            do_sample=False,
            num_beams=1,
        )

    sequences = tokenizer.batch_decode(outputs.sequences, skip_special_tokens=False)
    results = []
    for i, seq in enumerate(sequences):
        cleaned = seq.replace(formatted[i], "").replace("<pad>", "").replace("</s>", "").replace("<s>", "").strip()
        results.append(cleaned)
    return results if is_batch else results[0]


def infer_one(model, processor, pdf_path: str, max_batch_size: int = 8):
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    pil_img = render_pdf_page(pdf_path)

    # Stage 1: page-level reading order & layout anchors
    t_s1 = time.perf_counter()
    layout_str = dolphin_chat(model, processor, "Parse the reading order of this document.", pil_img)
    torch.cuda.synchronize()
    stage1_s = time.perf_counter() - t_s1

    layout_items = parse_layout_string(layout_str)
    padded, (orig_w, orig_h, pad_w, pad_h) = prepare_square_padded(pil_img)

    # Group elements by heterogeneous anchor type
    t_s2 = time.perf_counter()
    groups = {"tab": [], "equ": [], "code": [], "text": []}
    block_types = []
    for idx, (coords, label) in enumerate(layout_items):
        # Support both normalized [0,1] and 896-grid coordinates
        scale = 1.0 if max(coords) <= 1.05 else 1.0 / 896.0
        x1 = max(0, min(round(coords[0] * scale * pad_w), pad_w - 1))
        y1 = max(0, min(round(coords[1] * scale * pad_h), pad_h - 1))
        x2 = max(x1 + 1, min(round(coords[2] * scale * pad_w) + 1, pad_w))
        y2 = max(y1 + 1, min(round(coords[3] * scale * pad_h) + 1, pad_h))
        crop_arr = padded[y1:y2, x1:x2]
        if crop_arr.size == 0 or crop_arr.shape[0] <= 3 or crop_arr.shape[1] <= 3:
            continue
        block_types.append(label)
        if label == "fig":
            continue
        item = {"crop": Image.fromarray(crop_arr), "label": label, "order": idx}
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
    p.add_argument("--max-batch-size", type=int, default=8)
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
