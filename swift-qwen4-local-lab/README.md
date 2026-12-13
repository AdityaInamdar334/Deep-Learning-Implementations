# Swift-Qwen4 Local Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./benchmark.py)
[![Dependencies](https://img.shields.io/badge/Client-Stdlib%20Only-10b981?style=flat-square)](./benchmark.py)
[![Tests](https://img.shields.io/badge/Tests-3%2F3%20passing-2ea44f?style=flat-square)](./test_lab.py)
[![Models](https://img.shields.io/badge/Compare-Swift--Qwen4%20vs%20Qwen4-FF9900?style=flat-square)](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B)

Compare local coding models (e.g. `ukisai/Swift-Qwen4-35B-A3B` vs `Qwen/Qwen4-35B-A3B`) using an OpenAI-compatible streaming endpoint. No paid API required. The benchmark client uses only Python's standard library; plotting requires `matplotlib`.

| Component | Purpose |
| :--- | :--- |
| [`benchmark.py`](./benchmark.py) | Streaming OpenAI-compatible client across 3 coding tasks (`merge_intervals`, `longest_unique`, `topological_sort`) with reasoning-token tracking, `--effort` support, and atomic JSON output. |
| [`plot_results.py`](./plot_results.py) | Plots conditional median latency & token usage across paired model runs. |
| [`review.py`](./review.py) | Exports generated candidate code and test assertions for manual, isolated review (intentionally never auto-executes untrusted model code). |
| [`test_lab.py`](./test_lab.py) | Mocked SSE unit tests verifying task compilation, stream parsing, and null-safe missing usage (`3/3` passing in `0.001s`). |
| [`prompts/`](./prompts/) | Multi-turn interactive coding prompts (`solar_system.txt`, `revision.txt`). |

## Setup
Python 3.10+, a compatible local inference server and downloaded model weights are required. See the model cards: [Swift](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B), [original](https://huggingface.co/Qwen/Qwen4-35B-A3B). Check actual checkpoint sizes, runtime architecture support and available memory before downloading. On a 64 GB Mac, investigate a 4-bit MLX checkpoint first; on a GPU use compatible GGUF or specialized runtime. These are suggestions, not tested configurations.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
```
Windows PowerShell activation: `.venv\Scripts\Activate.ps1`.
Start your server on localhost port 8080, verify `/v1/models`, then:
```sh
python benchmark.py --label swift --hardware 'Mac 64GB' --runtime MLX --quant 4bit
```
Stop the server, load the original with matching quantization/runtime/context and repeat with `--label original`. Default effort is server-defined. For servers supporting `chat_template_kwargs`, add `--effort xhigh` or `--effort low` to both runs. Verify effective settings in server logs. If streaming usage is unsupported, use `--no-usage`; unknown token counts remain null. Set `--model` if model discovery is unsupported. Use `--repeats 5` for repeated trials and `--budget 4096` or a larger matched budget within context limits. Use unique labels for each run. One warmup request precedes measurements. No automatic resume; completed rows are saved atomically.

```sh
python plot_results.py results/original_default.json results/swift_default.json
python review.py results/swift_default.json
```
Review exported candidates and tests manually. Never execute untrusted model code directly on the host. Use a disposable restricted VM or container, no network, no secrets, resource limits and a host-side timeout. Record pass/fail and truncation for each task; this lab intentionally does not auto-execute generated code. Plot medians are conditional on stop-completed responses, not correctness; report completion counts and failures separately. Compare paired tasks, not just aggregate medians. Three tasks are a smoke benchmark, not Terminal-Bench. For interactive development, use prompts/solar_system.txt and revision.txt in the same chat, inspect HTML in an isolated environment and record time to usable output and checklist success.

## Validation
Unit tests use mocked streaming responses, not actual model inference. No model weights downloaded or real performance measured. Runtime-specific API parameters are not verified. Missing usage is not zero. Keep hardware, quantization, context, sampling and speculative decoding settings matched; record versions and alternate run order for stronger comparisons.
