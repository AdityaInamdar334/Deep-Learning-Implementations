# Harness evolution with a frozen executor

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./experiment.py)
[![Dependencies](https://img.shields.io/badge/Core-Stdlib%20Only-10b981?style=flat-square)](./experiment.py)
[![Tests](https://img.shields.io/badge/Tests-5%2F5%20passing-2ea44f?style=flat-square)](./test_experiment.py)
[![Paper](https://img.shields.io/badge/Inspired%20By-Harness%C2%B2%20(arXiv%3A2610.14224)-B31B1B?style=flat-square)](https://arxiv.org/abs/2610.14224)

Deterministic CPU-only toy experiment inspired by [Harness²](https://arxiv.org/abs/2610.14224). No LLM calls, model weights, API costs, or external dependencies. It is not an implementation or replication of Google's framework.

---

## Verified Results (`results/summary.json`, `30` Seeds × `90` Tasks = `2,700` Tasks / Policy)

| Policy | Familiar (`1,800`) | Shifted (`900`) | Overall (`2,700`) | Mean Executions / Task |
| :--- | ---: | ---: | ---: | ---: |
| `static` | 0.00% | 0.00% | 0.00% | 1.0 |
| `task_only` | 33.67% | 33.56% | 33.63% | 3.0 |
| **`persistent`** *(with invalidation)* | **89.44%** | **73.33%** | **84.07%** | 3.0 |
| `trace_router` *(diagnostic oracle)* | 100.00% | 100.00% | 100.00% | 3.0 |

- **Unit tests:** `5 / 5` passing in `0.014s` ([`test_experiment.py`](./test_experiment.py)).

## Run

Python 3.10+.

```sh
python experiment.py
python -m unittest -v
python experiment.py --seeds 100 --out results_100
```

Across 30 seeds, each policy sees the same 90 tasks per seed: 60 familiar and 30 shifted. Every task contains exactly one constructively generated defect. Each of the three possible edits solves one defect. The static baseline is deliberately weak (0% by construction). Task-only refinement receives a random candidate ordering; persistent refinement tries a previously supported edit for the task's domain. The correspondence between domain and defect rotates in the shifted phase. A failed remembered edit invalidates the lesson. All three refining policies use three executor calls per task: baseline execution, one candidate probe, successor execution. The diagnostic-router reference uses the trace directly to select a candidate, making it a deliberately strong hand-designed comparator.

The observable proxy is a count of parse errors, duplicate inclusions and inactive inclusions. The separate grader checks correct integer-cent totals and exact unique included IDs after the policy has updated its state. This deliberately simple proxy is highly aligned with the grader; it does not represent open-world qualitative judgments. No LLM performs editing or reflection. Persistent library entries are generated during each stream and exported to JSON; the next seed starts with an empty library.

## Results

Default overall exact success: static 0%, task-only 33.63%, persistent 84.07%, diagnostic router 100%. Persistent familiar / shifted: 89.44% / 73.33%. The values are deterministic synthetic results, not real agent capability estimates. The router is an intentional demonstration that a good explicit diagnostic can beat the memory strategy.

Files: experiment.py, test_experiment.py, results/trials.csv, results/summary.json, results/final_states.json.
