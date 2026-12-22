# Gradient Accumulation and Effective Batch Size

A CPU-only companion lab for understanding how several small batches can produce one optimizer update. A logistic regression model makes every gradient visible and lets you verify the result with finite differences.

## Run

Requires Python 3.10 or newer. No packages or downloads are needed.

```bash
cd gradient_accumulation_lab
python3 accumulation.py
python3 accumulation.py --microbatch 5
python3 -m unittest discover -s tests -v
```

## The calculation

For a batch of size $N$, the mean gradient is $g = \frac{1}{N}\sum_i \nabla \ell_i$. Split the batch into microbatches of sizes $n_j$ with mean gradients $g_j$. Then

$$g = \frac{\sum_j n_j g_j}{\sum_j n_j}.$$

All microbatch gradients must be evaluated at the same weights. An equal average of the microbatch means gives the same result when the microbatches have equal sizes. A short final batch changes its contribution.

The demo compares the full gradient with weighted and unweighted accumulation. It also compares one clipped update with updates after every microbatch. The latter changes the weights between batches and performs more optimizer steps, so it answers a different training question.

## Explore

- Run with microbatch sizes 1, 8, and 37. Predict which unweighted averages match the full gradient.
- Move clipping inside the microbatch loop and compare the resulting gradient with clipping once after accumulation.
- Extend the example to variable-length sequences. Weight each mean loss by its number of valid target tokens when the intended objective is a token mean.

## Scope

The example uses plain SGD and a deterministic model. Real neural networks can differ because of dropout, batch normalization, floating-point reduction order, optimizer state, or distributed gradient reduction. Accumulation can reduce activation memory by processing microbatches sequentially, but this demo does not measure GPU memory or throughput. In a training loop, zero gradients once per effective batch and step the optimizer once after accumulation.

## Files

- `accumulation.py` contains the loss, analytic gradients, clipping, update, and comparison.
- `tests/test_accumulation.py` verifies gradient parity, finite differences, and edge cases.
