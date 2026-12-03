# Post-Quantum Cryptography Research Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![OpenSSL 3.5+](https://img.shields.io/badge/OpenSSL-3.5%2B%20PQC-721412.svg)](https://www.openssl.org/)
[![Tests](https://img.shields.io/badge/Tests-unittest-238636.svg)](#verification)

A local, disposable-key educational companion to [`article.md`](./article.md). Covers toy mathematical **RSA** and **LWE** mechanics, `30` **ML-KEM** (`512/768/1024`) encapsulation/HKDF/AES-GCM round-trips with modified-ciphertext implicit-rejection checks, `50` **RSA-3072 / ML-DSA / SLH-DSA** signature trials with tamper rejection, and verified loopback **TLS 1.3** handshakes negotiating `X25519` and hybrid `X25519MLKEM768`.

> **Scope & security note:** Uses the system OpenSSL 3.5+ provider (recorded on Linux with OpenSSL `3.5.5`) — does **not** implement PQC primitives from scratch, and is **not** a production protocol, FIPS validation, or side-channel audit. CLI timings include process startup and file I/O.

---

## Key Recorded Results (`results.json` & `tls_results.json`, 10 Repeats / Scheme)

### 1. Key Encapsulation Mechanisms (`ML-KEM`, 30 Trials)

| Parameter set | Ciphertext bytes | Shared secret | Median CLI keygen / encap / decap (ms) |
| --- | ---: | ---: | ---: |
| `ML-KEM-512` | `768 B` | `32 B` | `5.39 / 5.19 / 4.71` |
| `ML-KEM-768` | `1,088 B` | `32 B` | `5.29 / 5.21 / 4.80` |
| `ML-KEM-1024` | `1,568 B` | `32 B` | `5.32 / 5.19 / 4.85` |

![ML-KEM encapsulation, HKDF, and AES-GCM flow](figures/03_kem_flow.png)

### 2. Digital Signatures (`RSA-3072`, `ML-DSA`, `SLH-DSA`, 50 Trials)

| Scheme | Raw signature size | Median CLI keygen / sign / verify (ms) |
| --- | ---: | ---: |
| `RSA-3072` (PSS + SHA-256) | `384 B` | `255.27 / 7.09 / 4.93` |
| `ML-DSA-44` | `2,420 B` | `5.52 / 6.09 / 4.84` |
| `ML-DSA-65` | `3,309 B` | `5.79 / 6.53 / 5.09` |
| `ML-DSA-87` | `4,627 B` | `5.66 / 7.64 / 5.28` |
| `SLH-DSA-SHA2-128s` | `7,856 B` | `46.58 / 316.25 / 5.82` |

![Post-quantum vs classical signature sizes](figures/01_signature_sizes.png)

### 3. Loopback TLS 1.3 Handshakes (`tls_results.json`)

Both loopback sessions (`127.0.0.1`, `TLSv1.3`, `TLS_AES_256_GCM_SHA384`, `CN=localhost` certificate + hostname verification enabled) succeeded:
- Classical group: `X25519` (`253` bits) — `Verification: OK`
- Hybrid PQC group: **`X25519MLKEM768`** — `Verification: OK`

![TLS 1.3 key share sizes (RFC 10024)](figures/02_tls_key_shares.png)

![Illustrative harvest-now-decrypt-later migration risk](figures/04_migration_risk.png)

---

## Quickstart

Requires **Python 3.10+** and **OpenSSL 3.5+** with ML-KEM / ML-DSA / SLH-DSA provider support on `PATH`:

```bash
openssl version
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 -m unittest -v
python3 lab.py --repeats 10
python3 tls_demo.py
python3 figures.py
```

## Verification

[`test_lab.py`](./test_lab.py) runs 5 unit tests covering toy RSA modular inversion & recovery, toy LWE modular noise arithmetic, `ML-KEM-768` (`1,088 B` ciphertext / `32 B` secret), `ML-DSA-65` (`3,309 B` signature), and `SLH-DSA-SHA2-128s` (`7,856 B` signature).

## Files

| Path | Description |
| --- | --- |
| [`lab.py`](./lab.py) | Toy RSA/LWE plus OpenSSL 3.5+ ML-KEM, ML-DSA, SLH-DSA, and RSA-3072 trials |
| [`tls_demo.py`](./tls_demo.py) | Loopback TLS 1.3 `X25519` and `X25519MLKEM768` handshake demo |
| [`figures.py`](./figures.py) | Regenerates all 4 PNG plots |
| [`test_lab.py`](./test_lab.py) | Unit test suite (5 tests; OpenSSL 3.5+ required for PQC provider tests) |
| [`results.json`](./results.json) & [`tls_results.json`](./tls_results.json) | Recorded per-trial timings, sizes, and verified TLS transcripts |
| [`figures/`](./figures) | All 4 generated figures (`01_signature_sizes.png` – `04_migration_risk.png`) |
| [`article.md`](./article.md) | Companion technical essay |
