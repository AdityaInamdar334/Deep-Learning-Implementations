# Looped ConvNet teaching lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./loop_lab.py)
[![Tests](https://img.shields.io/badge/Tests-5%2F5%20passing-2ea44f?style=flat-square)](./test_loop_lab.py)
[![Paper](https://img.shields.io/badge/Inspired%20By-arXiv%3A2612.37755-B31B1B?style=flat-square)](https://arxiv.org/abs/2612.37755)
[![Runs](https://img.shields.io/badge/Runs-9%20(3%20variants%20×%203%20seeds)-111827?style=flat-square)](./results/runs.csv)

Inspired by Yang, Moon and Bhattad (2026), [ConvNets Beat Transformers in Parameter-Matched Looped Vision Models](https://arxiv.org/abs/2612.37755).

This is an original NumPy CPU experiment, not a reproduction of ConvNeXt, ImageNet, DINO, or image generation. It demonstrates theoretical convolutional reach, shared-weight gradients, analytical block costs, and a deliberately easy center-readout learning task.

---

## Verified Results (`results/runs.csv`, 3 Seeds `42–44`, 18 Epochs)

| Variant | Parameters | Passes | Conv MACs | Accuracy (3 Seeds) | Mean Loss |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`single`** | 11 | 1 | 1,521 | 50.0% (`0.50 / 0.50 / 0.50`) | `0.6932` *(chance)* |
| **`shared3`** *(looped)* | **11** | 3 | 4,563 | **100.0% (`1.00 / 1.00 / 1.00`)** | **`0.0297`** |
| **`independent3`** | 29 | 3 | 4,563 | **100.0% (`1.00 / 1.00 / 1.00`)** | `0.0298` |

- **Key Takeaway:** Reusing the exact same 9-weight 3×3 kernel three times (`shared3`, `11` total params) expands receptive-field reach from radius `1` to `3`, jumping from `50.0%` chance to **`100.0%`** accuracy (`0.0297` loss) and matching the `29`-parameter unshared `independent3` baseline (`0.0298` loss).
- **Unit tests:** `5 / 5` passing in `0.056s` ([`test_loop_lab.py`](./test_loop_lab.py)).

## Run

Python 3.10+, NumPy.

```bash
python -m pip install numpy
python -m unittest -v
python loop_lab.py --out results
```

Nine runs: single, shared three-pass and independent three-pass linear cross-correlation models, each with three seeds. The dataset contains one active pixel on a 13×13 map. Positives have Chebyshev radius 2–3, negatives 4–5. The readout sees only the center. Training and test sets are separately generated, but may share positions, so the task does not evaluate unseen-position generalization.

One kernel has nine parameters; the scalar readout has two. The unused slots in the padded NumPy parameter storage are not model parameters. MAC counts assume dense 3×3 correlation at every map cell and exclude the readout. Independent kernels are initialized with separate draws from the same distribution. The stage-cost calculations use the paper's equations, omitting stem, transitions and head.

- results/report.json: learned weights, accuracy, loss, support sizes, and block costs.
- results/runs.csv: per-seed metrics.
- test_loop_lab.py: five tests including finite differences for the tied gradient.

No GPU or real-image inference benchmark is claimed.
