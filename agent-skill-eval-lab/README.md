# Agent Skill Evaluation Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./skill_eval.py)
[![Dependencies](https://img.shields.io/badge/Core-Stdlib%20Only-10b981?style=flat-square)](./skill_eval.py)
[![Tests](https://img.shields.io/badge/Tests-5%2F5%20passing-2ea44f?style=flat-square)](./test_skill_eval.py)
[![Cases](https://img.shields.io/badge/Paired%20Runs-192%20(48%20×%204)-111827?style=flat-square)](./results/summary.json)

CPU-only, standard-library Python 3.10+. A deterministic mock-agent teaching example showing why **aggregate pass rates hide regressions** and **why redundant skill instructions inflate operational cost**. Not an evaluation of Claude Code, Codex, or another LLM; the example `SKILL.md` files under [`skills/`](./skills/) document the policies represented in code and are not interpreted by a real model.

---

## Verified Reference Results (`results/summary.json`, 48 Stratified Cases × 4 Policies = 192 Runs)

| Policy | Passed / 48 | Overall Pass Rate | Gains | Regressions | Net Delta | v1 Pass Rate | v2 Pass Rate | Mean Ops |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`baseline`** | 24 / 48 | 50.0% | 0 | 0 | 0.0 pp | 50.0% | 50.0% | 4.0 |
| **`stale_skill`** | 24 / 48 | 50.0% | +12 | **-12** | **0.0 pp** | **100.0%** | **0.0%** | 3.5 |
| **`version_aware`** | **48 / 48** | **100.0%** | **+24** | **0** | **+50.0 pp** | **100.0%** | **100.0%** | **6.0** |
| **`verbose_skill`** | 48 / 48 | 100.0% | +24 | 0 | +50.0 pp | 100.0% | 100.0% | **11.0 (+83%)** |

- **Key Takeaways:**
  1. **Aggregate pass rates hide silent regressions:** `stale_skill` reports the exact same `50.0%` aggregate pass rate (`0.0 pp` net delta) as `baseline`, masking `+12` wins on `v1` and `-12` total breakage on `v2`.
  2. **Same pass rate, nearly double the cost:** `verbose_skill` matches `version_aware`'s `100.0%` pass rate while nearly doubling logical operations (`11.0` vs. `6.0` mean ops).
  3. **Unit tests:** `5 / 5` passing in `0.006s` ([`test_skill_eval.py`](./test_skill_eval.py)).

---

## Run Locally

```bash
python3 skill_eval.py
python3 -m unittest discover -s . -v
```

48 synthetic cases (12 per version/cleanliness stratum), four paired policies, 192 executions. The expected artifact is generated independently from canonical source fixtures. Use `--seed` or `--per-stratum` to alter fixtures.

---

## Outputs & Limitations

- **`results/summary.json`**: overall and version (`v1` / `v2`) breakdowns.
- **`results/outcomes.csv`**: paired task rows and logical operation traces.
- **`results/cases.json`**: synthetic fixtures including independently generated expected outputs.
- **`skills/`**: `stale-export/SKILL.md`, `version-aware-export/SKILL.md`, `verbose-export/SKILL.md`.

Results are constructed by design, not generalizable model performance estimates. Operation counts are logical trace events, not measured tokens, API requests, or wall-clock latency. No network, model API, GPU, or package installation is required.

To extend with an actual coding model, replace `run_policy` with a sandboxed agent adapter, hide expected artifacts from the model, keep the external verifier, pair tasks and model/harness settings, and log token counts, latency, costs, and output artifacts across multiple seeds and realistic holdout tasks.
