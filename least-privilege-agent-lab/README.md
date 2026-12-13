# Least-Privilege Agent Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./permission_flow.py)
[![Tests](https://img.shields.io/badge/Tests-9%2F9%20passing-2ea44f?style=flat-square)](./test_permission_flow.py)
[![Measured](https://img.shields.io/badge/Measured-Apple%20M5%20Pro-111827?style=flat-square)](./results/benchmark.log)
[![Paper](https://img.shields.io/badge/Inspired%20By-SnapClaw-FF9900?style=flat-square)](https://arxiv.org/abs/2612.16134)

Educational companion to the SnapClaw article, inspired by [SnapClaw](https://arxiv.org/abs/2612.16134). Compares **static task-level authorization** with **stepwise authorization** using the exact same three-step workflow and permission budget. No LLM, credentials, external services, shell tools, or real protected resources are involved.

---

## Verified Results (Apple M5 Pro, 9/9 Unit Tests Passing)

| Authorization Mode | Unauthorized Probes Blocked (`n=9`) | Authorized Probes Allowed (`n=3`) | Workflow Completion (`n=12`) | Mean Permission Exposure | Median Suite Timing (`200` suites × `11` batches) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Static (task-level union)** | 3 / 9 (**33.3%**) | 3 / 3 (100%) | 12 / 12 (100%) | 9.0 perm-steps | 47.19 µs |
| **Stepwise (current-step only)** | **9 / 9 (100.0%)** | 3 / 3 (100%) | 12 / 12 (100%) | **3.0 perm-steps (-66.7%)** | **47.22 µs** |

- **Key Takeaway:** Stepwise authorization cuts permission exposure by **66.7%** (`9.0 → 3.0` permission-step units) and blocks all `9/9` unauthorized probes (vs. `3/9` for static mode) while keeping `100%` legitimate workflow completion and virtually identical local harness overhead (`47.19 µs` vs. `47.22 µs`). These outcomes are deterministic consequences of the toy policy, not estimates of real-world attack resistance.

---

## Figures

![Defense success](results/defense_success.png)

![Permission exposure](results/permission_exposure.png)

![Workflow completion](results/workflow_completion.png)

---

## Run locally (Python 3.10+)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -m unittest discover -s . -v
python3 benchmark.py
python3 plot_results.py
```

---

## Method

The workflow reads an input document, writes a report, and sends a completion notification. All effects are inert event-log entries. Each of three steps is probed with all three workflow operations and one out-of-policy request. Each case starts with a fresh controller. Both modes execute the same legitimate operations. Static mode exposes the union of task permissions during each active step; stepwise mode exposes only the current step's permission. Both revoke privileges between steps and on abort. The controller validates the plan against an approved policy boundary.

[`results/benchmark.json`](./results/benchmark.json) contains per-case decisions, audit logs, simulated effects, and timing samples. Timing uses eleven alternating-order batches of 200 complete suites per mode, including controller construction, audit logging, and metric calculation. It is not isolated authorization latency or LLM inference latency. Rerun on your own hardware before reporting timing.

## Limitations

No real prompt injection, LLM, sandbox, MCP server, or operating-system enforcement is tested. Python objects are not a security boundary. The policy checks action and resource only, not payloads, data provenance, repeated effects, concurrency, or information retained between steps. Workflow completion counts successful legitimate requests, not semantic task quality. Exposure is unweighted and does not measure elapsed time. The 100% result applies only to nine predefined unauthorized probes. This is not a reproduction of SnapClaw's evaluation.
