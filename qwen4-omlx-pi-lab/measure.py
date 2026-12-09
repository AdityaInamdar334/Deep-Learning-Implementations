"""Measure a local OpenAI-style stream and generate an isolated Pi config."""

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from uuid import uuid4


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        return None


OPENER = build_opener(ProxyHandler({}), NoRedirect())


def local_url(value):
    url = urlsplit(value)
    if (
        url.scheme != "http"
        or url.hostname not in {"127.0.0.1", "localhost", "::1"}
        or url.username is not None
        or url.password is not None
        or url.path.rstrip("/") != "/v1"
        or url.query
        or url.fragment
    ):
        raise argparse.ArgumentTypeError("Use a loopback HTTP URL ending in /v1.")
    return value.rstrip("/")


def request(url, payload=None):
    headers = {}
    key = os.environ.get("OMLX_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    if payload is None:
        return Request(url, headers=headers)
    headers.update({"Content-Type": "application/json", "Accept": "text/event-stream"})
    return Request(url, json.dumps(payload).encode(), headers=headers)


def read_stream(lines, start, clock=time.perf_counter):
    first_text = None
    usage = {}
    finish_reason = None
    status = None
    for raw_line in lines:
        line = raw_line.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if body == "[DONE]":
            status = "done"
            break
        record = json.loads(body)
        if record.get("error"):
            raise RuntimeError(str(record["error"]))
        usage = record.get("usage") or usage
        for choice in record.get("choices") or []:
            content = choice.get("delta", {}).get("content")
            if first_text is None and isinstance(content, str) and content.strip():
                first_text = clock() - start
            finish_reason = choice.get("finish_reason") or finish_reason

    if status is None and finish_reason is None:
        raise RuntimeError("The server stream ended before the completion marker.")
    return {
        "first_visible_ms": round(first_text * 1000, 1) if first_text is not None else None,
        "wall_ms": round((clock() - start) * 1000, 1),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reported_cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "finish_reason": finish_reason,
    }


def measure(args, prompt):
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": args.max_tokens,
        "temperature": 0,
    }
    if not args.no_usage:
        payload["stream_options"] = {"include_usage": True}
    req = request(args.base_url + "/chat/completions", payload)
    start = time.perf_counter()
    with OPENER.open(req, timeout=args.timeout) as response:
        return read_stream(response, start)


def write_pi_config(args):
    config = {"providers": {"omlx-lab": {
        "baseUrl": args.base_url,
        "api": "openai-completions",
        "apiKey": "$OMLX_API_KEY" if os.environ.get("OMLX_API_KEY") else "local",
        "authHeader": bool(os.environ.get("OMLX_API_KEY")),
        "models": [{
            "id": args.model,
            "input": ["text"],
            "contextWindow": args.context_window,
            "maxTokens": 2048,
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        }],
    }}}
    path = args.pi_config
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(config, file, indent=2)
        file.write("\n")
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", type=local_url, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", help="Exact ID from /v1/models")
    parser.add_argument("--lines", type=int, default=160)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--no-usage", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list-models", action="store_true")
    mode.add_argument("--pi-config", type=Path)
    parser.add_argument("--context-window", type=int, default=16384)
    args = parser.parse_args()
    if not args.list_models and not args.model:
        parser.error("--model is required.")
    if min(args.trials, args.lines, args.max_tokens, args.timeout) <= 0:
        parser.error("Use positive values for lines, trials, max tokens, and timeout.")
    if args.pi_config and args.context_window <= 2048:
        parser.error("--context-window must exceed the configured 2048-token output cap.")

    try:
        if args.list_models:
            with OPENER.open(request(args.base_url + "/models"), timeout=args.timeout) as response:
                for item in json.load(response)["data"]:
                    print(item["id"])
            return
        if args.pi_config:
            write_pi_config(args)
            return

        measure(args, "Warm-up. Reply with the word ready.")
        notes = "\n".join(
            f"{index:04d} Worker finished a scheduled file inventory and saved its summary."
            for index in range(args.lines)
        )
        samples = {"fresh_prefix": [], "repeat_prefix": []}
        for trial in range(1, args.trials + 1):
            prompt = (
                f"Run marker {uuid4().hex}\n{notes}\n"
                "Write a numbered list of 12 practical checks for an inventory job."
            )
            for condition in samples:
                result = measure(args, prompt)
                samples[condition].append(result["first_visible_ms"])
                print(json.dumps({
                    "trial": trial, "condition": condition, "model": args.model,
                    "synthetic_lines": args.lines, "max_tokens": args.max_tokens,
                    **result,
                }), flush=True)

        for condition, values in samples.items():
            observed = [value for value in values if value is not None]
            if observed:
                print(f"{condition}: median first visible {statistics.median(observed):.1f} ms "
                      f"({len(observed)}/{len(values)} samples)", file=sys.stderr)
            else:
                print(f"{condition}: no visible text in any sample", file=sys.stderr)
    except HTTPError as error:
        body = error.read(1024).decode("utf-8", errors="replace")
        parser.exit(1, f"oMLX HTTP {error.code}: {body}\n")
    except (URLError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Lab error: {error}\n")


if __name__ == "__main__":
    main()
