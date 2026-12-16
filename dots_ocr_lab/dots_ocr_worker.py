import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

if not os.environ.get("CC") and not shutil.which("gcc") and not shutil.which("cc"):
    _zig_cc = Path(sys.executable).parent / "zig-cc"
    if _zig_cc.exists():
        os.environ["CC"] = str(_zig_cc)

import pypdfium2 as pdfium
import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig, Qwen2ForCausalLM


MODEL_ID = "dots-studio/dots.ocr"

PROMPT_LAYOUT_ALL_EN = """Please output the layout information from the PDF image, including each layout element's bbox, its category, and the corresponding text content within the bbox.

1. Bbox format: [x1, y1, x2, y2]

2. Layout Categories: The possible categories are ['Caption', 'Footnote', 'Formula', 'List-item', 'Page-footer', 'Page-header', 'Picture', 'Section-header', 'Table', 'Text', 'Title'].

3. Text Extraction & Formatting Rules:
    - Picture: For the 'Picture' category, the text field should be omitted.
    - Formula: Format its text as LaTeX.
    - Table: Format its text as HTML.
    - All Others (Text, Title, etc.): Format their text as Markdown.

4. Constraints:
    - The output text must be the original text from the image, with no translation.
    - All layout elements must be sorted according to human reading order.

5. Final Output: The entire output must be a single JSON object.
"""

PROMPT_OCR = "Extract the text content from this image."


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


def parse_layout_json(raw_text: str) -> tuple[str, bool, int, list[str]]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.S)
        if m:
            cleaned = m.group(1).strip()
    data = None
    for candidate in (cleaned, re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', cleaned)):
        try:
            data = json.loads(candidate)
            break
        except Exception:
            continue
    if data is not None:
        if isinstance(data, dict):
            data = data.get("elements") or data.get("layout") or [data]
        if isinstance(data, list):
            parts = []
            cats = []
            for item in data:
                if not isinstance(item, dict):
                    continue
                cat = str(item.get("category", ""))
                cats.append(cat)
                if cat.lower() == "picture":
                    continue
                txt = item.get("text")
                if txt and str(txt).strip():
                    parts.append(str(txt).strip())
            return "\n\n".join(parts), True, len(data), cats
    return raw_text, False, 0, []


def load_model():
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
    if hasattr(config, "vision_config") and config.vision_config is not None:
        if isinstance(config.vision_config, dict):
            config.vision_config["attn_implementation"] = "sdpa"
        else:
            config.vision_config.attn_implementation = "sdpa"
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        config=config,
        quantization_config=bnb_config,
        attn_implementation="sdpa",
        device_map={"": 0},
        dtype=torch.bfloat16,
        trust_remote_code=True,
    ).eval()

    # Restore non-persistent 2D vision RoPE inv_freq buffer: under transformers 5.x
    # meta-tensor initialization, persistent=False buffers without custom _init_weights
    # are materialized with random N(0, 0.02) values instead of 1 / (10000^(2i/d)),
    # scrambling ViT positional embeddings and blinding the model.
    inv_buf = model.vision_tower.rotary_pos_emb.inv_freq
    rope_dim = inv_buf.shape[0] * 2
    expected_inv = 1.0 / (10000.0 ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=inv_buf.device) / rope_dim))
    inv_buf.copy_(expected_inv.to(inv_buf.dtype))

    # Compatibility shim for transformers 5.x _prefill(), which calls
    # prepare_inputs_for_generation with cache_position=None on prefill.
    def _compat_prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        inputs_embeds=None,
        pixel_values=None,
        image_grid_thw=None,
        attention_mask=None,
        cache_position=None,
        **kwargs,
    ):
        model_inputs = Qwen2ForCausalLM.prepare_inputs_for_generation(
            self,
            input_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            **kwargs,
        )
        has_cache = past_key_values is not None and past_key_values.get_seq_length() > 0
        is_prefill = (not has_cache) and ((cache_position is None) or (cache_position[0] == 0))
        if is_prefill:
            model_inputs["pixel_values"] = pixel_values
            model_inputs["image_grid_thw"] = image_grid_thw
        else:
            model_inputs["pixel_values"] = None
            model_inputs["image_grid_thw"] = None
        return model_inputs

    model.prepare_inputs_for_generation = types.MethodType(_compat_prepare_inputs_for_generation, model)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    return model, processor, load_s


def infer_one(model, processor, pdf_path: str, prompt_mode: str = "layout", max_new_tokens: int = 3072):
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    pil_img = render_pdf_page(pdf_path)

    prompt = PROMPT_LAYOUT_ALL_EN if prompt_mode == "layout" else PROMPT_OCR
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_img},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text_prompt],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = {
        k: v.to(device="cuda", dtype=torch.bfloat16) if v.is_floating_point() else v.to("cuda")
        for k, v in inputs.items()
        if k != "mm_token_type_ids"
    }
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    gen_ids = output_ids[0, inputs["input_ids"].shape[1] :]
    n_tokens = int(gen_ids.shape[0])
    raw_text = processor.decode(gen_ids, skip_special_tokens=True)

    if prompt_mode == "layout":
        md_text, parse_ok, n_blocks, block_cats = parse_layout_json(raw_text)
    else:
        md_text, parse_ok, n_blocks, block_cats = raw_text, True, 1, ["ocr"]

    peak_alloc_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_dev_mib = device_vram_mib()
    return {
        "text": md_text,
        "raw_output": raw_text,
        "parse_ok": parse_ok,
        "n_blocks": n_blocks,
        "block_categories": block_cats,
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
    p.add_argument("--prompt-mode", choices=["layout", "ocr"], default="layout")
    p.add_argument("--max-new-tokens", type=int, default=3072)
    args = p.parse_args()

    model, processor, load_s = load_model()

    if args.pdf:
        res = infer_one(
            model, processor, args.pdf, prompt_mode=args.prompt_mode, max_new_tokens=args.max_new_tokens
        )
        res["load_seconds"] = load_s
        Path(args.out_json).write_text(json.dumps(res))
        return

    jobs = json.loads(Path(args.batch_json).read_text())
    if jobs:
        _ = infer_one(model, processor, jobs[0]["file"], prompt_mode=args.prompt_mode, max_new_tokens=64)

    results = []
    for job in jobs:
        try:
            res = infer_one(
                model, processor, job["file"], prompt_mode=args.prompt_mode, max_new_tokens=args.max_new_tokens
            )
            Path(job["out_md"]).write_text(res.pop("text"))
            res.pop("raw_output", None)
            res.update(
                file=job["file"],
                repeat=job["repeat"],
                load_seconds=load_s,
                status="ok",
            )
            results.append(res)
        except Exception as e:
            results.append(
                {
                    "file": job["file"],
                    "repeat": job["repeat"],
                    "load_seconds": load_s,
                    "status": "error",
                    "error": str(e),
                }
            )
    Path(args.out_json).write_text(json.dumps(results))


if __name__ == "__main__":
    main()
