"""Measure a localhost llama-server over a fixed-length prompt sweep."""
import argparse
import csv
import hashlib
import http.client
import json
from pathlib import Path
import platform
import statistics
import sys
import time


def request(port, route, payload=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        if payload is None:
            conn.request("GET", route)
        else:
            conn.request("POST", route, json.dumps(payload), {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            if response.status != 200:
                detail = response.read().decode(errors="replace")[:500]
                raise ValueError(f"{route} returned HTTP {response.status}: {detail}")
            yield from response
    finally:
        conn.close()


def json_response(port, route, payload=None):
    return json.loads(b"".join(request(port, route, payload)))


def tokenized(port, text, add_special):
    tokens = json_response(port, "/tokenize", {
        "content": text, "add_special": add_special, "parse_special": False,
    })["tokens"]
    if not tokens or any(type(token) is not int for token in tokens):
        raise ValueError("Expected a nonempty list of integer tokens from /tokenize.")
    return tokens


def build_prompts(port, lengths):
    suffix = tokenized(port, "\n# End of source snapshot\n# Summarize the purpose of the source above.\n# Summary:", False)
    # Deterministic repository-style filler with unique anchors and mixed identifiers.
    count = max(lengths) // 40 + 2
    source = "\n".join(
        f"# module_{n:05d}.py\n"
        f"def normalize_{n:05d}(value: int, limit: int = {17 + n % 71}) -> int:\n"
        f"    adjusted = value + {n % 29}\n"
        f"    return max(0, min(adjusted, limit))\n"
        for n in range(count)
    )
    body = tokenized(port, source, True)
    if len(body) < max(lengths) - len(suffix) or min(lengths) <= len(suffix):
        raise ValueError("The tokenizer did not provide enough room for the fixed prompt suffix.")
    return {length: body[:length - len(suffix)] + suffix for length in lengths}


def measure(port, prompt, output_tokens):
    started = time.perf_counter()
    first_text = None
    final = None
    events = request(port, "/completion", {
        "prompt": prompt, "n_predict": output_tokens, "stream": True,
        "cache_prompt": False, "ignore_eos": True,
        "temperature": 0.0, "seed": 42,
    })
    for raw_line in events:
        if not raw_line.startswith(b"data:"):
            continue
        data = raw_line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if "error" in event:
            raise ValueError(f"Completion failed: {event['error']}")
        if first_text is None and event.get("content"):
            first_text = (time.perf_counter() - started) * 1000
        if event.get("stop") is True:
            final = event
    total_ms = (time.perf_counter() - started) * 1000
    if final is None or first_text is None:
        raise ValueError("The stream did not provide both output text and a final llama.cpp result.")
    timing = final.get("timings", {})
    if final.get("truncated") or timing.get("prompt_n") != len(prompt):
        raise ValueError(f"Expected all {len(prompt)} input tokens to be evaluated. "
                         f"Server reported {timing.get('prompt_n')}. "
                         "Check context capacity, prompt caching and server logs.")
    if timing.get("predicted_n") != output_tokens:
        raise ValueError(f"Expected {output_tokens} output tokens, got {timing.get('predicted_n')}.")
    if not all(timing.get(key, 0) > 0 for key in ("prompt_ms", "predicted_ms")):
        raise ValueError("Expected positive server prompt and generation timings.")
    return {
        "prompt_tokens": len(prompt), "output_tokens": output_tokens,
        "first_text_ms": first_text, "wall_ms": total_ms,
        "prefill_ms": timing["prompt_ms"], "decode_ms": timing["predicted_ms"],
        "prefill_tok_s": 1000 * len(prompt) / timing["prompt_ms"],
        "decode_tok_s": 1000 * output_tokens / timing["predicted_ms"],
        "server_timings": timing,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 2048, 8192, 16384])
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--setup", required=True, help="Hardware, model revision, runtime build and placement.")
    parser.add_argument("--out", type=Path, required=True, help="A new results folder.")
    args = parser.parse_args()
    if (not 1 <= args.port <= 65535 or min(args.lengths) < 128
            or len(set(args.lengths)) != len(args.lengths)
            or min(args.repeats, args.output_tokens) < 1):
        parser.error("Use a valid port, unique input lengths of at least 128, and positive run counts.")
    try:
        meta = json_response(args.port, "/props")
        slot_context = meta.get("default_generation_settings", {}).get("n_ctx")
        if isinstance(slot_context, int) and max(args.lengths) + args.output_tokens >= slot_context:
            raise ValueError(f"Increase the server's {slot_context}-token context or shorten the sweep.")
        prompts = build_prompts(args.port, args.lengths)
        args.out.mkdir(parents=True, exist_ok=False)
        metadata = {
            "setup": args.setup, "platform": platform.platform(),
            "python": platform.python_version(), "model_alias": meta.get("model_alias"),
            "slot_context": slot_context, "repeats": args.repeats,
            "prompt_sha256": {
                length: hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
                for length, tokens in prompts.items()
            },
        }
        (args.out / "setup.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print("Warming the model with one short request...", flush=True)
        measure(args.port, prompts[min(prompts)], min(16, args.output_tokens))
        groups = {length: [] for length in prompts}
        columns = ["trial", "prompt_tokens", "output_tokens", "first_text_ms", "wall_ms",
                   "prefill_ms", "decode_ms", "prefill_tok_s", "decode_tok_s"]
        with ((args.out / "runs.csv").open("w", newline="", encoding="utf-8") as csv_file,
              (args.out / "server-timings.jsonl").open("w", encoding="utf-8") as raw_file):
            writer = csv.DictWriter(csv_file, columns)
            writer.writeheader()
            for trial in range(1, args.repeats + 1):
                order = sorted(prompts, reverse=trial % 2 == 0)
                for length in order:
                    print(f"Trial {trial}/{args.repeats}, {length} input tokens", flush=True)
                    row = measure(args.port, prompts[length], args.output_tokens)
                    raw_file.write(json.dumps({"trial": trial, **row}) + "\n")
                    raw_file.flush()
                    groups[length].append(row)
                    writer.writerow({"trial": trial, **{k: row[k] for k in columns[1:]}})
                    csv_file.flush()
        lines = ["Prompt tokens | First text ms | Prefill tok/s | Decode tok/s | Total ms",
                 "---: | ---: | ---: | ---: | ---:"]
        fields = ("first_text_ms", "prefill_tok_s", "decode_tok_s", "wall_ms")
        for length, group in sorted(groups.items()):
            values = [statistics.median(row[field] for row in group) for field in fields]
            lines.append(f"{length} | " + " | ".join(f"{value:.1f}" for value in values))
        report = "\n".join(lines) + "\n"
        (args.out / "summary.md").write_text(report, encoding="utf-8")
        print(report)
    except (OSError, ValueError, KeyError, http.client.HTTPException) as error:
        sys.exit(f"Benchmark stopped: {error}")


if __name__ == "__main__":
    main()
