# Split Conformal Prediction and Coverage

A CPU-only companion lab for constructing prediction intervals from held-out errors. The experiment separates training, calibration, and evaluation, then measures what happens when the noise distribution changes.

## Run

Requires Python 3.10 or newer. No packages or downloads are needed.

```bash
cd conformal_prediction_lab
python3 conformal.py
python3 conformal.py --alpha 0.05 --seed 19
python3 -m unittest discover -s tests -v
```

## The calculation

Fit a line on the training set. For each of $n$ calibration examples, compute the absolute residual $s_i = |y_i - \hat y_i|$. For target miscoverage $\alpha$, set $k = \lceil(n+1)(1-\alpha)\rceil$ and take the $k$th smallest score as $q$. If $k>n$, use an infinite radius. The interval for a new input is $[\hat y-q, \hat y+q]$.

With exchangeable calibration and test examples, and a model fitted independently of calibration, split conformal prediction provides at least $1-\alpha$ marginal coverage. The guarantee concerns the probability over calibration and test draws. It does not promise that every subgroup or one fixed calibration set achieves the target.

The lab also includes a classification helper that returns all labels with nonconformity score $1-p_y$ at most $q$. Calibrate $q$ using the true-label scores on a separate calibration set.

## Explore

- Change `--alpha` and compare interval width and empirical coverage.
- Compare coverage for $|x|<1$ and $|x|\geq1$. The synthetic noise increases with $|x|$, so a constant-width interval can cover the groups differently.
- Increase the noise multiplier for the shifted test data in `conformal.py`. Explain which exchangeability assumption has changed.
- Try a residual scale model fitted on training data and calibrate normalized residuals. Evaluate subgroup coverage and interval widths on held-out data.

## Scope

The data are synthetic and the shifted test distribution deliberately violates exchangeability. Observed coverage varies with the seed. Marginal coverage does not imply conditional coverage, and the classification helper does not train a classifier.

## Files

- `conformal.py` contains the finite-sample quantile, line fit, intervals, classification sets, and coverage demo.
- `tests/test_conformal.py` checks quantile ranks, infinite intervals, prediction sets, and invalid inputs.

For background, see [A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](https://arxiv.org/abs/2107.07511).
