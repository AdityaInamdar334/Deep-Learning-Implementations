# Qwen4 + oMLX + Pi companion lab

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./measure.py)
[![Dependencies](https://img.shields.io/badge/Dependencies-Stdlib%20Only-10b981?style=flat-square)](./measure.py)
[![Tests](https://img.shields.io/badge/Tests-5%2F5%20passing-2ea44f?style=flat-square)](./test_measure.py)
[![Stack](https://img.shields.io/badge/Stack-Qwen4%20%7C%20oMLX%20%7C%20Pi-111827?style=flat-square)](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text)

Measure a local endpoint, then give Pi a small Python repair with a test oracle. The two exercises answer different questions about speed and correctness.

| Component | Purpose |
| :--- | :--- |
| [`measure.py`](./measure.py) | Zero-dependency loopback SSE client measuring `first_visible_ms`, `wall_ms`, token/cache usage across `fresh_prefix` vs `repeat_prefix` pairs, plus isolated Pi `models.json` generator. |
| [`test_measure.py`](./test_measure.py) | Unit tests verifying loopback URL guardrails, SSE stream timing/usage parsing, error handling, exclusive Pi config creation, and the starter fixture's 3-pass / 2-fail baseline. |
| [`task/intervals.py`](./task/intervals.py) | Intentionally faulty inclusive interval-merger fixture (`<` instead of `<=`) for the Pi edit-and-test loop. |
| [`task/test_intervals.py`](./task/test_intervals.py) | 5-test `unittest` oracle (3 pass, 2 fail on the starter fixture; 5/5 pass once repaired). |

## Setup

Use an Apple Silicon Mac with macOS 15 or newer, free disk space for the checkpoint and caches, Python 3.11 or newer for the lab, and a Qwen4-capable oMLX build. Install Pi using its official instructions if you want to do the coding exercise. The current npm installation requires Node.js 22.19 or newer.

- [oMLX releases](https://github.com/jundot/omlx/releases)
- [Pi setup](https://github.com/earendil-works/pi#getting-started)
- [Text-only MLX checkpoint](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text)

Start the oMLX app, verify that it listens on loopback, and open http://127.0.0.1:8000/admin. Add `mlx-community/Qwen4-35B-A3B-4bit-text` through model management. If you prefer a terminal download, install Hugging Face's CLI into an isolated Python environment and run:

```bash
hf download mlx-community/Qwen4-35B-A3B-4bit-text --dry-run
hf download mlx-community/Qwen4-35B-A3B-4bit-text \
  --local-dir "$HOME/.omlx/models/Qwen4-35B-A3B-4bit-text"
```

Use the model directory configured in your oMLX app if it differs from the default. Refresh the model list afterward. In the model settings, pick a context limit appropriate to your Mac and a consistent reasoning level and draft setting. Start with 16,384 tokens of context and a fixed reasoning setting if available. Confirm the choices in the UI. Pi's contextWindow describes the local limit to Pi and does not change oMLX's server limit.

If API authentication is enabled, set `OMLX_API_KEY` in the current shell using your local configuration. Leave it unset for a server with no key. From the extracted lab root:

```bash
python3 measure.py --list-models
MODEL='PASTE_EXACT_ID_FROM_THE_PREVIOUS_COMMAND'
```

For a nondefault port, pass `--base-url http://127.0.0.1:PORT/v1` to the script consistently. The benchmark only permits local loopback HTTP URLs.

## Part A. Benchmark the endpoint

```bash
python3 measure.py --model "$MODEL" --lines 160 --trials 3 > timings-160.jsonl
python3 measure.py --model "$MODEL" --lines 640 --trials 3 > timings-640.jsonl
```

The script warms the model, then sends a marked prompt followed immediately by an identical request. Each pair gets a fresh random marker. This limits reuse across pairs but cannot prevent reuse of the common chat-template prefix. First-visible time includes serving overhead and any hidden reasoning before the content field. Wall time includes the complete stream. If the server exposes usage, the script records token counts and reported cached tokens. Null means the server did not report a metric. If the server rejects stream usage options, retry with `--no-usage`. Timing still works.

A difference between first and repeat requests can be consistent with prefix reuse. Check cache-hit reporting or server logs before assigning a cause. The pairs always run in the same order. Treat them as a diagnostic, not a randomized benchmark. Clear interfering load and repeat if the difference is small.

For **prefill tok/s and generation tok/s**, run oMLX's built-in benchmark from the admin dashboard. Start with one request at a time and record exact context and generation settings, reported prompt lengths, the cache condition, draft settings and peak memory if available. The streaming script measures client-side timings and does not try to derive pure prefill or decode rates from usage totals.

## Part B. Verify a Pi edit and test loop

From the lab root, create a temporary Pi config directory. The script creates a new file and refuses to overwrite an existing one.

```bash
PI_LAB_DIR="$(mktemp -d)"
python3 measure.py --model "$MODEL" --pi-config "$PI_LAB_DIR/models.json"
cd task
python3 -m unittest -v
```

The starter is intentionally faulty. Three tests pass and two fail. Then run this single coding task against the explicitly selected local provider:

```bash
PI_OFFLINE=1 pi --agent-dir "$PI_LAB_DIR" --provider omlx-lab --model "$MODEL" \
  --no-session --tools read,edit,bash --print \
  "Read intervals.py and the tests. Fix the merge of inclusive intervals in intervals.py only. Intervals that share an endpoint merge. Consecutive intervals with distinct endpoints do not. Run python3 -m unittest -v and summarize the result. Do not change tests or install anything."
python3 -m unittest -v
```

Success means all five tests pass and the patch only changes the implementation. Check the patch yourself. Pi can run commands as your user. This is a small fixture directory with separate Pi configuration, not an operating-system sandbox. For another attempt, use a fresh extraction so the test starts from the original bug.

## Record your run

- Date, Mac chip, unified memory, macOS version, Pi and oMLX versions.
- Checkpoint repository, revision, quantization, context cap and reasoning setting.
- Model loaded state, prefix behavior, draft type and settings, active requests.
- Server-measured prefill and decode tok/s, client first-visible and wall times.
- Task wall time, files changed, test result, and whether the agent ran the tests itself.

## Verify the harness locally

Run the harness unit tests from this directory (or the repository root) without needing oMLX or Pi installed:

```bash
python3 -m unittest discover -s . -v
```

This lab was checked against a mock streaming server and a corrected copy of the Python fixture. No Apple Silicon inference results are included.
