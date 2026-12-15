import argparse
import json
import subprocess
import time
from pathlib import Path

import pypdfium2 as pdfium
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


MODEL_ID = "FireRedTeam/FireRed-OCR"

OFFICIAL_PROMPT = """You are an AI assistant specialized in converting PDF images to Markdown format. Please follow these instructions for the conversion:

            1. Text Processing:
            - Accurately recognize all text content in the PDF image without guessing or inferring.
            - Convert the recognized text into Markdown format.
            - Maintain the original document structure, including headings, paragraphs, lists, etc.

            2. Mathematical Formula Processing:
            - Convert all mathematical formulas to LaTeX format.
            - Enclose inline formulas with,(,). For example: This is an inline formula,( E = mc^2,)
            - Enclose block formulas with,\\[,\\]. For example:,[,frac{-b,pm,sqrt{b^2 - 4ac}}{2a},]

            3. Table Processing:
            - Convert tables to HTML format.
            - Wrap the entire table with <table> and </table>.

            4. Figure Handling:
            - Ignore figures content in the PDF image. Do not attempt to describe or convert images.

            5. Output Format:
            - Ensure the output Markdown document has a clear structure with appropriate line breaks between elements.
            - For complex layouts, try to maintain the original document's structure and format as closely as possible.

            Please strictly follow these guidelines to ensure accuracy and consistency in the conversion. Your task is to accurately convert the content of the PDF image into Markdown format without adding any extra explanations or comments.
            """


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
    dtype = torch.bfloat16
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=dtype
    ).to("cuda").eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    return model, processor, dtype, load_s


def infer_one(model, processor, dtype, pdf_path: str, max_new_tokens: int = 2048):
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    pil_img = render_pdf_page(pdf_path)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_img},
                {"type": "text", "text": OFFICIAL_PROMPT},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {
        k: v.to(device="cuda", dtype=dtype) if v.is_floating_point() else v.to("cuda")
        for k, v in inputs.items()
    }
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    gen_ids = output_ids[0, inputs["input_ids"].shape[1] :]
    n_tokens = int(gen_ids.shape[0])
    text = processor.decode(gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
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

    model, processor, dtype, load_s = load_model()

    if args.pdf:
        res = infer_one(model, processor, dtype, args.pdf, args.max_new_tokens)
        res["load_seconds"] = load_s
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(res))
        else:
            print(res["text"])
        return

    if args.batch_json:
        jobs = json.loads(Path(args.batch_json).read_text())
        warm_pdf = args.warmup_pdf or jobs[0]["file"]
        _ = infer_one(model, processor, dtype, warm_pdf, args.max_new_tokens)

        results = []
        for job in jobs:
            try:
                res = infer_one(model, processor, dtype, job["file"], args.max_new_tokens)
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
