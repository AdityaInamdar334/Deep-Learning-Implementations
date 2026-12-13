# Nanbeige Local Agent Companion Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./agent.py)
[![Tests](https://img.shields.io/badge/Tests-6%2F6%20passing-2ea44f?style=flat-square)](./test_tools.py)
[![Measured](https://img.shields.io/badge/Measured-Apple%20M5%20Pro%2064%20GB-111827?style=flat-square)](./results/results.txt)
[![Model](https://img.shields.io/badge/Model-Nanbeige4.3--3B%20Q6__K-FF9900?style=flat-square)](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF)
[![Article](https://img.shields.io/badge/Article-Full%20Walkthrough-2563eb?style=flat-square)](./article.md)

Companion lab and full walkthrough ([`article.md`](./article.md)) testing a local **3B tool-calling agent** (`Nanbeige/Nanbeige4.3-3B-GGUF:Q6_K`) over `llama.cpp` (`llama-server --jinja`) against 5 deterministic business-data retrieval and arithmetic tasks with strict JSON output validation and required tool-grounding checks.

Full plain-text report: [`results/results.txt`](./results/results.txt)

---

## Verified Live Results — Apple M5 Pro (64 GB, Metal, `Q6_K`)

Executed 15 live runs (`5` tasks × `3` repeats, `llama-server 1.1.1`, `-ngl 99 -c 8192 --jinja`, `budget=1024`, saved in [`results/q6.json`](./results/q6.json)):

| Metric | Value |
| :--- | ---: |
| **Total live attempts** | 15 (`5` tasks × `3` repeats) |
| **Completed without runtime error** | **15 / 15 (100.0%)** |
| **Strict JSON + grounded pass rate** | **3 / 15 (20.0%)** |
| **Median latency (strict passes)** | **9.64 s** (`6.80 s – 12.47 s`) |
| **Median latency (all 15 runs)** | **23.22 s** (`6.80 s – 57.47 s`) |
| **Unit tests (`test_tools.py`)** | **6 / 6 passing** (`0.000 s`) |
| **LoopedTransformer demo (`looped_transformer.py`)** | `torch.Size([1, 32, 128])`, `198,272` params |

### Key Finding: Tool Grounding vs. Strict-JSON Contract Compliance
Every single run completed native tool calling and arrived at the correct numbers (`2500`, `5500`, `50`, `9250`, `30`), **yet `12/15` failed strict `json.loads()` validation** — not because of wrong math or failed tool execution, but because `Nanbeige4.3-3B` wrapped its JSON inside markdown code fences (` ```json ... ``` `) followed by explanatory summary tables or prose rather than emitting bare `{"answer": ...}`. This highlights why production local agents need grammar/JSON-schema constrained decoding (`response_format`) instead of prompt-only JSON instructions.

### Per-Task Breakdown

| Task | Expected | Strict Passes (`n=3`) | Tool Steps (range) | Latency Range | Typical Failure Mode |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `january_total` | `2500` | 1 / 3 | 1–3 | 9.64–21.00 s | Fenced JSON or markdown prose |
| `combined_revenue` | `5500` | 0 / 3 | 3–4 | 18.81–26.37 s | Fenced JSON + table or prose |
| `growth_percentage` | `50` | 0 / 3 | 5–6 | 49.40–57.47 s | Fenced JSON + summary table |
| `quarter_total` | `9250` | 0 / 3 | 5–6 | 29.31–39.29 s | Fenced JSON + summary table |
| `refund_period` | `30` | **2 / 3** | 1–3 | 6.80–19.62 s | Fenced JSON + prose (1 trial) |

---

## Figures

![Agent strict success rate](results/agent_success.png)

![Agent successful latency](results/agent_latency.png)

---

## Setup & Follow Along

Requires Python 3.10+ and a recent `llama.cpp` (`llama-server`) or Ollama server with native tool calling.

### 1. Install dependencies & verify tool unit tests

```bash
python3 -m venv .venv
source .venv/bin/activate # Windows PowerShell: .venv\Scripts\Activate.ps1
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s . -v
```

### 2. Start `llama-server` in Terminal 1

```bash
llama-server -hf Nanbeige/Nanbeige4.3-3B-GGUF:Q6_K --jinja -ngl 99 -c 8192 --host 127.0.0.1 --port 8080
```

- For 8 GB machines, try `Q4_K_M` and `-c 4096` (or lower). For CPU-only, use `-ngl 0`.
- Model card: [Nanbeige/Nanbeige4.3-3B-GGUF](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF).
- For an already running Ollama server, set `LOCAL_LLM_URL=http://127.0.0.1:11434/v1` (and `LOCAL_LLM_MODEL` if multiple models are served).

### 3. Run the interactive agent & 5-task benchmark in Terminal 2

```bash
python3 chat.py
python3 agent.py
python3 benchmark.py --label q6 --hardware "Apple M5 Pro 64GB" --quant Q6_K --repeats 3
python3 plot_results.py results/q6.json
```

Try asking `agent.py`: `What was the percentage increase in revenue from January to March?` (Expected answer: `50`.)

### Notes & Limitations

- Repeat with `Q4_K_M` and `Q8_0` after restarting the server with each checkpoint; quantization labels are metadata only.
- Use `--thinking on` or `--thinking off` only if your server supports and applies the template settings; keep context, cache precision, and token budget fixed.
- Latency plots include strict-passing tasks only. No arbitrary code execution is exposed in `tools.py`.
- The optional [`looped_transformer.py`](./looped_transformer.py) demo requires `torch` and is conceptual, not an exact model implementation.
