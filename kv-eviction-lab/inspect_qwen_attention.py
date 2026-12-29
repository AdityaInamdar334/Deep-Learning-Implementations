"""Optional real-model attention diagnostic; not an eviction benchmark."""
import argparse
import json
from pathlib import Path


def main():
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--out", type=Path, default=Path("results/qwen_attention.json"))
    args = parser.parse_args()
    if not 96 <= args.tokens <= 1024:
        parser.error("--tokens must be between 96 and 1024")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    name = "Qwen/Qwen2.5-0.5B"
    dtype = torch.float32 if args.device == "cpu" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=dtype, attn_implementation="eager"
    ).eval().to(args.device)
    prefix = tokenizer.encode(
        "A software project has a documented API, a test suite, and a database. "
        "The database is read only. " * args.tokens, add_special_tokens=False
    )
    question = tokenizer.encode(
        "\nQuestion: What property of the database was specified?\nAnswer:",
        add_special_tokens=False
    )
    ids = prefix[:args.tokens - len(question)] + question
    input_ids = torch.tensor([ids], device=args.device)
    with torch.inference_mode():
        output = model.model(input_ids=input_ids, use_cache=False, output_attentions=True)
    if not output.attentions or any(x is None for x in output.attentions):
        raise RuntimeError("This runtime did not return eager attention weights.")
    result = {"model": name, "device": args.device, "dtype": str(dtype),
              "torch": torch.__version__, "transformers": transformers.__version__,
              "tokens": len(ids), "note": "Observational, one prompt; no eviction or speed measurement",
              "layers": []}
    for layer, attention in enumerate(output.attentions):
        p = attention[0, :, -1, :].float().cpu()
        result["layers"].append({"layer": layer,
            "first_four_mass_mean_over_heads": p[:, :4].sum(-1).mean().item(),
            "last_64_mass_mean_over_heads": p[:, -64:].sum(-1).mean().item(),
            "top_position_each_head": p.argmax(dim=-1).tolist()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
