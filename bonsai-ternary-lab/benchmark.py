import argparse
import json
import os
import time
from pathlib import Path
from openai import OpenAI

PROMPTS = [
    {
        "name": "algorithm",
        "prompt": (
            "Implement merge sort in Python "
            "and explain its complexity."
        )
    },
    {
        "name": "debugging",
        "prompt": (
            "Explain why updating left = mid "
            "in a binary search can cause "
            "an infinite loop."
        )
    },
    {
        "name": "quantization",
        "prompt": (
            "Explain how five ternary values "
            "can be represented in one byte."
        )
    },
    {
        "name": "reasoning",
        "prompt": (
            "A product costs $120. Its price "
            "increases by 25 percent and then "
            "decreases by 20 percent. "
            "What is its final price?"
        )
    }
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--label",
        required=True
    )
    parser.add_argument(
        "--hardware",
        required=True
    )
    parser.add_argument(
        "--runtime",
        required=True
    )
    parser.add_argument(
        "--format",
        required=True
    )
    parser.add_argument(
        "--speculative",
        choices=["on", "off"],
        required=True
    )
    parser.add_argument(
        "--context",
        type=int,
        default=8192
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=2048
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3
    )
    args = parser.parse_args()
    client = OpenAI(
        base_url=os.getenv(
            "LOCAL_LLM_URL",
            "http://127.0.0.1:8080/v1"
        ),
        api_key="local",
        timeout=600,
        max_retries=0
    )
    model = client.models.list().data[0].id
    report = {
        "configuration": vars(args),
        "model": model,
        "runs": []
    }
    directory = Path("results")
    directory.mkdir(exist_ok=True)
    path = directory / f"{args.label}.json"
    # Warm up the inference server.
    client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": "Say ready."
            }
        ],
        max_tokens=64
    )
    for repeat in range(args.repeats):
        for task in PROMPTS:
            start = time.perf_counter()
            first_output = None
            first_answer = None
            usage = None
            timings = None
            finish_reason = None
            answer = []
            reasoning = []
            result = {
                "task": task["name"],
                "repeat": repeat + 1
            }
            try:
                stream = (
                    client.chat.completions.create(
                        model=model,
                        messages=[
                            {
                                "role": "user",
                                "content": task["prompt"]
                            }
                        ],
                        temperature=1.0,
                        top_p=0.95,
                        max_tokens=args.budget,
                        stream=True,
                        stream_options={
                            "include_usage": True
                        },
                        extra_body={
                            "top_k": 20,
                            "min_p": 0.05
                        }
                    )
                )
                for chunk in stream:
                    if chunk.usage:
                        usage = chunk.usage
                    chunk_timings = getattr(chunk, "timings", None) or (
                        chunk.model_extra.get("timings") if getattr(chunk, "model_extra", None) else None
                    )
                    if chunk_timings:
                        timings = chunk_timings
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    delta = choice.delta
                    content = delta.content or ""
                    thought = getattr(
                        delta,
                        "reasoning_content",
                        None
                    ) or ""
                    now = time.perf_counter()
                    if content or thought:
                        if first_output is None:
                            first_output = now - start
                    if content:
                        if first_answer is None:
                            first_answer = now - start
                        answer.append(content)
                    if thought:
                        reasoning.append(thought)
                    if choice.finish_reason:
                        finish_reason = (
                            choice.finish_reason
                        )
                elapsed = (
                    time.perf_counter() - start
                )
                result.update({
                    "status": "completed",
                    "elapsed_seconds": elapsed,
                    "first_output_seconds": first_output,
                    "first_answer_seconds": first_answer,
                    "finish_reason": finish_reason,
                    "answer": "".join(answer),
                    "reasoning_characters": len(
                        "".join(reasoning)
                    ),
                    "completion_tokens": (
                        usage.completion_tokens
                        if usage else None
                    ),
                    "prompt_tokens": (
                        usage.prompt_tokens
                        if usage else None
                    ),
                    "timings": timings,
                    "correct": None
                })
            except Exception as exc:
                result.update({
                    "status": "error",
                    "error": str(exc),
                    "elapsed_seconds": (
                        time.perf_counter() - start
                    )
                })
            report["runs"].append(result)
            path.write_text(
                json.dumps(
                    report,
                    indent=2
                )
            )
            print(
                task["name"],
                result["status"],
                result["elapsed_seconds"]
            )

if __name__ == "__main__":
    main()
