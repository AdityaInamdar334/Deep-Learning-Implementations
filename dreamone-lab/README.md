# DreamOne-Inspired Endpoint Learning Lab

A compact, synthetic mechanism lab inspired by **DreamOne** ([arXiv:2612.51192](https://arxiv.org/abs/2612.51192)). It isolates one core idea: when a frozen inverse-dynamics decoder already maps visual displacements to actions, **filtering generated visual candidates by goal proximity** can adapt a biased policy to novel goals with zero new action labels.

> **Scope note:** This is a 2-D synthetic mechanism demonstration, not a replication of DreamOne or a video diffusion model.

## Mechanism

1. **Frozen inverse-dynamics decoder:** An unknown linear actuator map $M \in \mathbb{R}^{2 \times 2}$ generates 1,000 noisy source `(action, displacement)` pairs. A linear least-squares decoder $D$ is fitted once on these source pairs and held fixed.
2. **Novel visual goals:** 24 unit-circle target endpoints are evaluated with a biased weak prior ($\hat{p} = 0.42\,g + \varepsilon$).
3. **Candidate generation & selection:** For each goal, $N$ candidate endpoints (default `50`) are sampled from a mixture of good ($30\%$) and prior-biased ($70\%$) draws with Gaussian noise ($\sigma = 0.24$).
4. **Three arms at matched sample budget** (evaluated over 100 noisy rollouts per goal with shared execution noise, $\sigma = 0.045$, success threshold $< 0.25$):
   - **`baseline`**: Execute the biased prior directly.
   - **`random`**: Average $k$ randomly chosen candidates (where $k$ matches the accepted count of `filtered`).
   - **`filtered`**: Average the $k$ candidates accepted by an idealized goal-distance checker ($\|c - g\|_2 < 0.32$).

## Results (`results.json`, 5 seeds × 24 goals × 100 rollouts = 12,000 rollouts/arm)

| Arm | Success Rate (`< 0.25`) | Mean Endpoint Error |
|---|---:|---:|
| `baseline` | `3.48%` (`0.0348`) | `0.5993` |
| `random` (matched budget) | `15.63%` (`0.1563`) | `0.4227` |
| `filtered` (goal-verified) | `99.74%` (`0.9974`) | `0.0877` |

- **Mean candidate acceptance rate:** `25.52%` (`0.2552`, ~12.8 of 50 candidates per goal)
- **Seeds:** `42, 43, 44, 45, 46`

## Run

Requires Python 3.10+ and NumPy.

```bash
python -m pip install -r requirements.txt
python run.py
python run.py --candidates 10 --out results_10.json
python run.py --seeds 42 43 44 45 46 --candidates 50 --out results.json
```

## Limitations

- The goal-distance checker is an idealized verifier with access to target coordinates, not a learned video critic.
- The actuator-to-observation map is linear and 2-D; this toy cannot validate real-world generalization, physical feasibility, or learned latent transfer.
- It specifically demonstrates the value of selecting informative visual supervision when an accurate action decoder already exists.

## Reference

- Primary paper: https://arxiv.org/abs/2612.51192
