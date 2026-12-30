# Beautiful Code Lab: An Invariant Is Stronger Than an Instruction

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./run_lab.py)
[![Dependencies](https://img.shields.io/badge/Core-Stdlib%20%2B%20SQLite-10b981?style=flat-square)](./architecture.py)
[![Tests](https://img.shields.io/badge/Tests-6%2F6%20passing-2ea44f?style=flat-square)](./test_lab.py)
[![Checks](https://img.shields.io/badge/Checks-54%20(3%20×%2018)-111827?style=flat-square)](./results/summary.json)

Educational CPU-only experiment using Python 3.10+ and its built-in SQLite driver. Compares three architectures for a toy multi-tenant order writer across 3 entry points and 6 fixtures (`18` checks per design, `54` total), plus a direct SQLite storage-layer fault-injection test. No model, API, GPU, third-party packages, network, real accounts, or real transactions.

---

## Verified Results

### 1. Architecture Comparison (`results/summary.json`, 3 Entry Points × 6 Fixtures = 18 Checks Each)

| Architecture | Passed / 18 | Valid Written / 3 | Invalid Persisted / 15 | SQL Insert Sites |
| :--- | ---: | ---: | ---: | ---: |
| **`scattered`** | 13 / 18 (`72.2%`) | 3 / 3 | **5 leaked** | 3 |
| **`centralized`** | **18 / 18 (`100.0%`)** | 3 / 3 | **0** | **1** |
| **`centralized_with_constraints`** | **18 / 18 (`100.0%`)** | 3 / 3 | **0** | **1** |

### 2. Storage-Layer Fault Injection (`results/storage_layer_checks.json`, Bypassing Application Layer)

| Direct SQL Write Case | Without DB Constraints | With SQLite `CHECK` Constraints |
| :--- | :---: | :---: |
| `valid` | Persisted | Persisted |
| `negative_amount` | Persisted | **Blocked** |
| `over_limit` | Persisted | **Blocked** |
| `bad_currency` | Persisted | **Blocked** |
| `wrong_tenant` | Persisted | Persisted *(cannot authenticate caller)* |
| `boolean_amount` (`True`) | Persisted | Persisted *(SQLite integer coercion)* |

- **Unit tests:** `6 / 6` passing in `0.017s` ([`test_lab.py`](./test_lab.py)).

---

## Run Locally

```bash
python3 run_lab.py
python3 -m unittest discover -s . -v
```

---

## Outputs & Honest Limitations

- **`results/summary.json`**: aggregate pass/leak/insert-site counts by architecture.
- **`results/outcomes.csv`**: all 54 per-entry-point, per-fixture outcomes.
- **`results/storage_layer_checks.json`**: direct SQLite fault-injection results with and without `CHECK` constraints.

The `scattered` implementation intentionally omits selected checks; it is a constructed teaching example, not a sample of defects in real AI-generated software. Each test uses a fresh in-memory database, verifying whether the intended row was persisted and whether denial produced an error without changing state. Insert sites are literal SQL write statements in the toy classes, not a measure of general attack surface. One logical boundary does not require one network service, and a Python private attribute is not a security sandbox. Production systems must restrict database credentials, cover maintenance/import paths, implement authenticated identity and explicit authorization, design concurrency/transaction semantics, and test all relevant invariants. This is not production-ready order or payment code.
