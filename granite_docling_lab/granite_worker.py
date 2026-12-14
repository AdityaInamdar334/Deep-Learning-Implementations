import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import pypdfium2 as pdfium
import torch
from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer
from docling_core.types.doc import DoclingDocument, DocTagsDocument
from transformers import AutoModelForImageTextToText, AutoProcessor


MODEL_SPECS = {
    "granite-v2-500m": {
        "model_id": "ibm-granite/granite-docling-v2-500m",
        "kind": "doclang",
        "dpi": 200,
        "max_edge": 2048,
    },
    "granite-258m": {
        "model_id": "ibm-granite/granite-docling-258M",
        "kind": "doctags",
        "dpi": 200,
        "max_edge": 2048,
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
        pil_img = doc[0].render(scale=dpi / 72.0).to_pil().convert("RGB")
    finally:
        doc.close()
    pil_img.thumbnail((max_edge, max_edge))
    return pil_img


def load_model(spec: dict):
    t0 = time.perf_counter()
    dtype = torch.bfloat16
    processor = AutoProcessor.from_pretrained(spec["model_id"])
    model = AutoModelForImageTextToText.from_pretrained(
        spec["model_id"], dtype=dtype
    ).to("cuda")
    model.eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    return model, processor, dtype, load_s


def doclang_to_markdown(raw: str) -> tuple[str, bool]:
    try:
        doc = DocLangDocDeserializer().deserialize_str(raw, repair_unescaped_text=True)
        md = doc.export_to_markdown()
        return md, True
    except Exception:
        fallback = re.sub(r"<[^>]+>", " ", raw)
        return " ".join(fallback.split()), False


def doctags_to_markdown(raw: str, pil_img) -> tuple[str, bool]:
    try:
        doctags_doc = DocTagsDocument.from_doctags_and_image_pairs([raw], [pil_img])
        doc = DoclingDocument.load_from_doctags(doctags_doc, document_name="page")
        return doc.export_to_markdown(), True
    except Exception:
        fallback = re.sub(r"<[^>]+>", " ", raw)
        return " ".join(fallback.split()), False


def infer_one(model, processor, dtype, spec: dict, pdf_path: str, max_new_tokens: int = 4096):
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    pil_img = render_pdf_page(pdf_path, spec["dpi"], spec["max_edge"])

    fine_route = None
    if spec["kind"] == "doclang":
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": "<doclang>"},
                ],
            }
        ]

        def prepare(use_fine: bool):
            inp = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                processor_kwargs={"fine_route": use_fine},
            )
            return {
                k: v.to(device="cuda", dtype=dtype) if v.is_floating_point() else v.to("cuda")
                for k, v in inp.items()
            }

        inputs = prepare(False)
        with torch.inference_mode():
            fine_route = bool(
                model.model.predict_fine_route(
                    inputs["pixel_values"], inputs["pixel_attention_mask"]
                )[0].item()
            )
        if fine_route:
            inputs = prepare(True)
    else:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Convert this page to docling."},
                ],
            }
        ]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=prompt, images=[pil_img], return_tensors="pt")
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
    raw_markup = processor.decode(gen_ids, skip_special_tokens=False)
    eos = getattr(processor.tokenizer, "eos_token", None)
    if eos and raw_markup.endswith(eos):
        raw_markup = raw_markup[: -len(eos)]
    raw_markup = raw_markup.replace("<end_of_utterance>", "").strip()

    if spec["kind"] == "doclang":
        md_text, parse_ok = doclang_to_markdown(raw_markup)
    else:
        md_text, parse_ok = doctags_to_markdown(raw_markup, pil_img)

    peak_alloc_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_dev_mib = device_vram_mib()
    return {
        "text": md_text,
        "raw_markup": raw_markup,
        "parse_ok": parse_ok,
        "fine_route": fine_route,
        "seconds": elapsed,
        "output_tokens": n_tokens,
        "tokens_per_sec": (n_tokens / elapsed) if elapsed > 0 else 0.0,
        "peak_torch_vram_mib": round(peak_alloc_mib, 1),
        "peak_device_vram_mib": peak_dev_mib,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=list(MODEL_SPECS.keys()), required=True)
    p.add_argument("--pdf")
    p.add_argument("--out-json")
    p.add_argument("--batch-json")
    p.add_argument("--warmup-pdf")
    p.add_argument("--max-new-tokens", type=int, default=4096)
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
                if job.get("out_raw"):
                    Path(job["out_raw"]).write_text(res["raw_markup"])
                results.append(
                    {
                        "file": job["file"],
                        "repeat": job["repeat"],
                        "status": "ok",
                        "load_seconds": load_s,
                        **{k: v for k, v in res.items() if k not in ("text", "raw_markup")},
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
