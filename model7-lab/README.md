# Model 7 article companion

Two independent mathematical demonstrations discussed in the article. Neither runs Anthropic's unreleased Model 7 or measures LLM performance.

## Run

Python 3.10+ (standard library only).

```sh
python checks.py
```

The script writes coupon.csv and figure_eight.csv in its directory.

- Coupon collector: exact rational dynamic programming over sets of covered vertices for the graph process described by Deng & Wang (2026), https://arxiv.org/abs/2611.11345. Twelve vertices in four triangles versus three squares have different expected stopping times. This is a small explicit counterexample to the extremal claim, not a reproof of their general theorem.
- Figure-eight: computes the normalized logarithm of the positive product-sum formula at roots of unity, in log space to prevent overflow. See Murakami (2010), https://arxiv.org/abs/1002.0126, section 3.2. The known limit is ~2.0298832. Finite values illustrate convergence, not a proof, and the satellite-knot counterexample is not simulated.
