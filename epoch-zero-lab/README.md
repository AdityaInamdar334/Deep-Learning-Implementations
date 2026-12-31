# Epoch-zero: when invariance suppresses a useful feature

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./experiment.py)
[![Tests](https://img.shields.io/badge/Tests-4%2F4%20passing-2ea44f?style=flat-square)](./test_experiment.py)
[![Paper](https://img.shields.io/badge/Inspired%20By-arXiv%3A2612.48837-B31B1B?style=flat-square)](https://arxiv.org/abs/2612.48837)

An independent, analytic demonstration inspired by Bazukina et al. (2026),
[Between Randomness and Meaning](https://arxiv.org/abs/2612.48837). This is NOT
a reproduction of their neural-network experiments or a full implementation of SimCLR/VICReg.

## Run on CPU

Python 3.10+; no network, model downloads, or GPU are needed after dependencies are installed.

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python experiment.py
python -m unittest -v
```

The default runs five seeds (42–46). Each seed uses 8,000 paired views per
augmentation condition, 2,000 independent labeled probe-training examples,
and 2,000 independent labeled test examples. Input width = 8, projection width = 4.
Both binary labels are known only to the logistic regression probes. All input
coordinates are independent standard normals; labels are x0 > 0 and x4 > 0.
The pretraining views independently resample the non-shared coordinates and
add small independent measurement noise (standard deviation 0.03).

The projection minimizes the average squared distance between two projected
views under an orthonormal-column constraint. The exact optimum is the set
of eigenvectors of the view-difference second-moment matrix with smallest
eigenvalues. Orthonormality precludes a collapsed zero projection. The random
baseline uses QR to sample an orthonormal subspace. There is no gradient
training or downstream-based checkpoint selection. The raw baseline uses all
eight features, while all others use four. Classification is evaluated via
fixed logistic regression on frozen representations.

## Outputs
- `results/per_seed.csv`: accuracy, projection energy in the detail coordinate,
  and mean squared projected difference on both view policies.
- `results/summary.csv`: means and sample standard deviations across seeds.
- `results/metadata.json`: versions and parameters.

Drop-view losses are computed on the original training pairs from the
detail-dropping view generator for every method; keep-view losses use the
other generator. Scores across differently sized raw/projected representations
are not normalized per coordinate; raw is a reference, not a matched-width
comparison. The key comparison is between the three width-four projections.

The test data are generated independent of the pairs and probe train sets.
The label is a deterministic threshold on one coordinate, not a noisy label.
This is intentionally constructed to expose a possible information loss
mechanism under augmentation. It cannot establish how frequently this occurs
in real-world neural networks. It does not measure fine-tuning, nonlinear
probe performance, or LLM generation. The printed SD is across five seeds,
not a confidence interval. Run more seeds via `--seeds 42 43 44 45 46 47 48 49`.

## Verified Default CPU Results (`results/summary.csv`, 5 Seeds `42–46`, Mean ± Sample SD)

| Method | Dim | Signal Acc (%) | Detail Acc (%) | Detail Energy Retained | Drop-View Loss | Keep-View Loss |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` *(reference)* | 8 | 99.38 ± 0.25 | 99.46 ± 0.12 | `1.0000` | 8.011 | 8.045 |
| `random` *(QR)* | 4 | 76.05 ± 10.22 | 66.85 ± 10.35 | `0.2843` | 3.315 | 4.352 |
| **`learned_drop_detail`** | 4 | **99.58 ± 0.24** | **49.64 ± 0.92** *(chance)* | **`2.36e-7`** | **0.0072** | 4.025 |
| **`learned_keep_detail`** | 4 | **99.56 ± 0.11** | **99.64 ± 0.07** | **`1.0000`** | 4.022 | **0.0072** |

- **Unit tests:** `4 / 4` passing in `0.021s` ([`test_experiment.py`](./test_experiment.py)). See [`results/metadata.json`](./results/metadata.json) for the software environment. Results may vary slightly with library versions.
