# What If the Fastest Way to Run a Large Language Model Is to Let a Smaller One Guess?

*From speculative execution to exact rejection sampling and parallel diffusion drafting: the science of accelerating language models without changing their output distribution, with three reproducible experiments.*

Imagine that you have spent a week optimizing an inference server. You have quantized the weights, tuned the batch size and enabled a KV cache. Yet the model still has to run another expensive forward pass every time it generates another token.

Now imagine a different approach. Instead of asking the large model what comes next, ask a much smaller model to guess several tokens. Let the large model check those guesses together. Keep the correct prefix, repair the first mistake, and continue.

The large model is still in charge. Its weights have not changed. With the correct verification algorithm, even its sampling distribution is preserved.

This sounds like a contradiction. How can we ask a weaker model to do part of the work without weakening the result?

In 2023, two independent research groups at Google and DeepMind demonstrated how to resolve this contradiction. The Google study reported 2–3× acceleration for T5-XXL in its evaluated configuration (Leviathan et al., 2023). The underlying idea has since evolved from small autoregressive draft models into tree verification, learned prediction heads and, more recently, parallel diffusion-based drafting (Chen, Liang and Liu, 2026).

I wanted to investigate the idea from the perspective of someone actually implementing it. So I built three experiments: an exact sequence-distribution test, a simulated adaptive-length controller, and a pair of tiny causal transformers trained from scratch.

The transformer experiment revealed a particularly useful surprise. At draft length eight, the number of target forward passes fell from 1,536 to 724, and all generated sequences remained identical to greedy baseline generation. Yet the CPU implementation became slower, not faster.

That result is not a failure of the algorithm. It is a reminder that **reducing expensive model calls and reducing wall-clock time are different engineering objectives.**

This article is about understanding both.

![Draft, verify and commit](figures/04_algorithm.png)

*Figure 1. The central mechanism: draft several candidates, score them with the target, and discard everything after the first rejected proposal. Original explanatory illustration.*

---

## Abstract

Autoregressive language-model inference has a sequential dependency that limits parallelism across generated tokens. Speculative decoding replaces some sequential target-model invocations with cheaper candidate generation and batched verification. Exact speculative sampling preserves the target distribution through acceptance-rejection correction. We derive the correctness identity, distinguish conditional acceptance from aggregate acceptance, and generalize the speedup model to account for nonconstant verification costs. Three original experiments investigate sequence-level correctness, adaptive draft length, and a trained miniature transformer implementation. Correct speculative sampling approximates the exact joint distribution over 81 possible sequences; an incorrect correction rule produces substantial distributional bias. An adaptive policy improves modeled throughput by 14.61% over the best fixed length under explicitly simulated assumptions. On a CPU implementation without KV caching, speculative greedy decoding reduces target invocations by 52.86% at K = 8 but increases wall-clock time. These results separate algorithmic exactness, computational savings and deployment performance.

## Contents

1. Why language generation is inherently sequential
2. Why GPUs can verify multiple tokens together
3. The origins of speculative decoding
4. Draft, verify, commit: the algorithm
5. The mathematics of exact sampling
6. Measuring acceptance correctly
7. Deriving the break-even condition
8. Why drafting too far ahead can hurt
9. The research evolution: draft models, trees, heads and diffusion
10. Experiment 1: testing the complete output distribution
11. Experiment 2: adapting speculation to workload variation
12. Experiment 3: training and testing two real miniature transformers
13. Implementing and profiling a production inference system
14. A reproducible benchmark protocol
15. Limitations and practical conclusions
16. References

---

## 1. Why language generation is inherently sequential

A language model does not generate an entire answer by independently selecting words. It learns a distribution over sequences using conditional probabilities. For a sequence x₁, x₂, …, xₙ, the probability is the product of the probability of each token given its prefix.

In plain notation:

**P(x₁, …, xₙ) = P(x₁) × P(x₂ | x₁) × … × P(xₙ | x₁, …, xₙ₋₁)**

This is the same factorization that makes next-token prediction such a convenient training objective. During training, the sequence is known, so causal masking lets a transformer compute many next-token predictions in parallel without looking into the future (Vaswani et al., 2017).

Inference changes the situation. We do not know x₂ until we have generated x₁. We do not know x₃ until x₂ is committed. The dependency is not an implementation accident. It is part of the probabilistic model.

If an answer contains 500 tokens, ordinary autoregressive decoding performs roughly 500 sequential next-token decisions. Batch processing can serve multiple independent requests together, but it does not remove the causal dependency within one request.

A KV cache helps by storing the key and value projections of previously processed tokens. Rather than recalculating the entire prefix, the model can compute the new token's projections and attend to cached history. This reduces redundant work, but the model still needs to access weights, compute activations and read cached keys and values.

The question speculative decoding asks is different: can we exploit the fact that the unknown future is often predictable enough to propose it before committing to it?

## 2. Why GPUs can verify multiple tokens together

There are two useful phases in language-model inference.

**Prefill** processes an existing prompt. Many input positions are already known, so matrix operations can exploit parallelism. **Decode** generates new positions incrementally, often processing only one newly committed token per sequence at each step.

The GPU hardware does not necessarily become fully utilized during decode. At low batch sizes, many operations have low arithmetic intensity: the amount of computation per byte transferred from memory is small. Reading weights can dominate the time needed to execute a forward pass.

The roofline model (Williams et al., 2009) provides a useful mental model. Achievable arithmetic performance is bounded by the smaller of peak compute throughput and memory bandwidth multiplied by arithmetic intensity.

Consider an idealized dense model with eight billion parameters and four bits per weight. Its raw weights occupy approximately four billion bytes. Reading those bytes at one terabyte per second would take at least four milliseconds, assuming perfect utilization and no compression metadata or other traffic. This is an illustrative bandwidth lower bound, not an estimate of the speed of a specific GPU.

If we could reuse the same weight reads to evaluate four known positions rather than one, we might increase the computation performed for each memory transfer. The target verification operation is useful precisely because the candidate positions are known when it begins.

This is not an assertion that verifying four tokens costs exactly the same as verifying one. Attention costs, activation storage, dequantization, kernel launch behavior, batch size and cache movement all influence the result. At high concurrency, the system may already have enough work to keep the GPU occupied, leaving less spare capacity for verification.

Speculation exploits available parallelism. It cannot manufacture unlimited hardware resources.

## 3. The origins of speculative decoding

Computer architecture offers a helpful analogy. Modern processors sometimes predict the result of a branch and execute instructions before the branch is resolved. If the prediction is correct, useful work has already happened. If it is wrong, speculative state is discarded. The committed result must respect the original program semantics.

Language-model speculation has a similar structure, but its correctness requirement is probabilistic rather than simply architectural. A sampling algorithm must preserve the distribution defined by the target model, not just generate plausible text.

Leviathan, Kalman and Matias introduced Fast Inference from Transformers via Speculative Decoding in a preprint in 2022, later published at ICML 2023. Their insight was that a challenging generation task contains many locally predictable decisions. A cheaper approximation can propose those decisions and a larger model can verify them together. Their T5-XXL experiments reported 2–3× acceleration against T5X in the studied setup.

Chen et al. (2023) independently developed speculative sampling for accelerating large language models. Both lines of work tackle the problem of preserving the original sampling distribution despite using an imperfect proposal distribution.

This is important: the draft is not replacing the target with a cheaper approximation. It is providing candidates for an exact algorithm. The quality of those candidates changes efficiency, not the mathematical target distribution.

## 4. Draft, verify, commit: the algorithm

Suppose the current committed prefix is C. We want to generate several more tokens.

1. Ask the draft model to propose K tokens autoregressively.
2. Evaluate the target on the proposed continuation, using a causal mask to compute the appropriate conditional distributions.
3. Walk through the proposals in order. Accept each proposal according to the verification rule until the first rejection.
4. At the rejection position, sample a corrected token. Discard all later proposals because they depended on a prefix that has changed.
5. If every proposal is accepted, sample an additional bonus token from the target.

Each round produces between one and K + 1 committed tokens, unless an end-of-sequence token or output limit terminates generation. The correction and bonus are alternative outcomes, not two additional tokens on the same round.

For greedy decoding, verification is particularly intuitive. Suppose the draft proposes A, B, C, D. The target agrees with A and B, but its greedy choice at the next position is X. We commit A, B, X and discard C and D. D cannot be reused blindly because it was computed conditional on C rather than X.

For stochastic decoding, comparing argmax tokens is not enough. The target may legitimately generate many different tokens. We need a verification procedure that produces the correct probabilities even when the proposal model has a different distribution.

That is where the mathematics becomes interesting.

## 5. The mathematics of exact sampling

Let p(x) be the target distribution for the next token and q(x) the draft distribution, both conditioned on the same prefix. The vocabulary is shared for this derivation.

First, sample a proposal X from q. Accept it with probability:

**a(x) = min(1, p(x) / q(x))**

If the proposal is rejected, sample from the positive residual distribution:

**r(x) = max(p(x) − q(x), 0) / Z**

where Z is the sum of the positive residual masses over the vocabulary. Tokens with q(x) = 0 cannot be proposed, but can still occur in the correction distribution. If Z = 0, the distributions are identical and rejection is impossible.

Why does this preserve p?

The unconditional probability of emitting x through acceptance is:

**q(x) × min(1, p(x) / q(x)) = min(p(x), q(x))**

The probability of rejecting a proposal is Z. Consequently, the unconditional probability of emitting x through correction is:

**Z × r(x) = max(p(x) − q(x), 0)**

Add the two mutually exclusive ways a token can be emitted:

**P(output = x) = min(p(x), q(x)) + max(p(x) − q(x), 0) = p(x)**

This identity is the heart of exact speculative sampling. A draft that overproduces a token has some of its probability mass rejected. A token the draft underproduces receives the missing mass through the correction step.

### A numerical example

Imagine a vocabulary containing just three tokens: A, B and C.

- Target probabilities: 0.50, 0.30, 0.20.
- Draft probabilities: 0.70, 0.20, 0.10.
- Accepted probability mass: 0.50, 0.20, 0.10.
- Residual mass: 0, 0.10, 0.10.

The total probability of accepting a proposal is 0.80. When a proposal is rejected, we sample B or C with equal probability. The resulting probabilities are exactly 0.50, 0.30 and 0.20.

Notice that sampling from p itself after rejection would not work with this acceptance rule. It would add probability to A even though A already received all its required mass through acceptance. This is a subtle implementation mistake that our first experiment will demonstrate.

### Why the proof extends to sequences

The same argument applies at every committed prefix. The verifier conditions on the prefix of accepted proposals; once a correction changes that prefix, later candidates are invalidated. The next emitted token has the appropriate conditional target distribution. By the chain rule, the resulting sequence follows the target joint distribution.

This statement assumes correct numerical implementation, the same target sampling transforms, properly normalized probabilities and valid cache state. It does not imply that identical random seeds produce identical sampled strings, because two algorithms may consume random numbers in different orders.

Greedy decoding is a special case in which the intended next token is deterministic, subject to numerical precision and tie-breaking.

## 6. Measuring acceptance correctly

The single-position acceptance probability has an elegant connection to total variation distance.

**α = Σₓ min(p(x), q(x)) = 1 − TV(p, q)**

Here TV is half the sum of absolute probability differences across the vocabulary. This means that a draft is useful when it approximates the *target's distribution*. Its own general benchmark accuracy is not the quantity that directly determines acceptance.

For a full round, let A be the number of accepted proposals before the first rejection. If each position has the same conditional probability α of surviving, given that all earlier positions survived, then:

**P(A ≥ j) = αʲ**

The expected number of emitted tokens follows from the tail-sum identity:

**E[A + 1] = 1 + α + α² + … + αᴷ**

When α is not one, this geometric series equals:

**E[A + 1] = (1 − αᴷ⁺¹) / (1 − α)**

When α = 1, the result is K + 1.

The assumption is constant conditional survival; independence is sufficient but not necessary. For variable conditional acceptance, use the product of the position-specific conditional probabilities instead of powers of one global α.

There is a common measurement trap here. If K = 4 and α = 0.8, the expected accepted prefix is 2.3616 tokens. The aggregate accepted/proposed fraction is 2.3616 / 4 = 0.5904, not 0.8. Tokens after the first rejection have not survived verification, even if they might individually have matched a hypothetical continuation.

An inference engineer should record both the accepted-prefix-length histogram and the total number of proposals. Do not substitute a server's accepted/proposed metric directly for conditional α in a geometric model without checking its definition.

## 7. Deriving the break-even condition

Normalize the wall-clock cost of an ordinary target decode step to one. Let ρ be the cost of one draft step, v(K) the verification cost, and h(K) any additional overhead, all measured relative to that baseline step.

The normalized cost per speculative round is:

**C(K) = Kρ + v(K) + h(K)**

The expected speedup for a fixed-length workload under these simplifying assumptions is:

**S(K) = E[A + 1] / C(K)**

Speculation is beneficial when S(K) exceeds one. A fixed K of zero represents ordinary decoding, with cost one and yield one.

The familiar formula from the original analysis arises when v(K) = 1 and h(K) = 0:

**S(K) = (1 + α + α² + … + αᴷ) / (1 + Kρ)**

For K = 1, the condition is simply α > ρ. Under this ideal model, if α is no greater than ρ, no positive draft length is beneficial: the sum of K terms αʲ cannot exceed Kα. If α > ρ, drafting one token already improves the ratio.

For K = 4 and ρ = 0.15, the break-even conditional acceptance is approximately 0.37995. At α = 0.8, the modeled speedup is 2.101×; at 0.5, it is 1.211×; at 0.4, it is 1.031×.

There is no universal threshold of 50%. If verification is more expensive than assumed, the crossover changes. If the draft is extremely cheap, even modest acceptance can be worthwhile.

![Break-even curves with nonlinear verification cost](figures/01_break_even.png)

*Figure 2. Modeled speedup for several draft lengths with C(K) = 1 + 0.15K + 0.025K². This plot uses a different, explicitly nonlinear cost model from the ideal numerical example above. Original analytical illustration, not a hardware measurement.*

## 8. Why drafting too far ahead can hurt

Each additional proposed position creates an opportunity to commit another token. But it also creates additional work that may be wasted.

Under the simple constant-verification-cost model, increasing the length from K to K + 1 adds expected yield αᴷ⁺¹ and incremental cost ρ. The new length improves the ratio only when its marginal yield divided by its marginal cost exceeds the current average yield per cost.

As long as α is below one, that marginal yield decreases geometrically. Long blocks can therefore become inefficient even if the first few proposed positions are very reliable.

In a production system, the cost of verifying another position may itself rise with K. The target must process additional activations, reserve cache slots and potentially compete with unrelated requests. The draft and target may contend for the same memory bandwidth. A separate draft checkpoint also consumes memory that might otherwise be used to serve longer contexts or more concurrent sequences.

An adaptive controller should estimate the benefit of a proposal length, not blindly maximize the number of accepted tokens.

One can write the choice as:

**K* = argmax over K of expected emitted tokens / expected round cost**

Include ordinary decoding as a candidate. A production controller additionally needs to account for its own inference or measurement overhead, changing batch sizes and the latency objective. Maximizing each round's ratio is a useful heuristic, not in general a proof of globally optimal throughput across heterogeneous rounds.

## 9. The research evolution: draft models, trees, heads and diffusion

The original speculative decoding framework gives us a useful design vocabulary: reduce draft cost, improve candidate quality, increase useful verification parallelism, or reduce wasted verification work. Subsequent methods attack different combinations of these terms.

### Independent draft models

The original approach uses a separate approximation model. It is easy to understand and can reuse existing checkpoints, provided the implementation handles tokenizer compatibility, sampling transformations and cache management. But the draft still generates tokens sequentially, and maintaining another set of weights adds memory pressure.

### Tree verification: SpecInfer and EAGLE-2

A linear draft proposes only one possible future. If the first choice is wrong, the remainder is wasted. Tree-based approaches explore several continuations and let the target verify a structured set of candidates using an appropriate attention mask. SpecInfer (Miao et al., 2024) is a foundational example. EAGLE-2 (Li et al., 2024) investigates context-aware dynamic draft trees. The trade-off is that evaluating additional branches consumes computation and cache resources; a larger tree is not automatically better.

### Medusa and multi-token prediction

Medusa (Cai et al., 2024) attaches additional decoding heads to predict future tokens, avoiding a fully separate draft language model. Multi-token prediction work by Gloeckle et al. (2024) investigates training models to predict several future tokens as an auxiliary objective. Suitable prediction heads can subsequently support inference acceleration. A multi-token training objective is not itself an exactness guarantee: that depends on the verification algorithm used during inference.

### EAGLE and feature-level drafting

EAGLE (Li et al., 2024) explores autoregression over features associated with future tokens. Instead of treating the drafter solely as a separate language model predicting token IDs, it leverages internal representations of the target. EAGLE-3 (Li et al., 2025) changes the drafting representation and training strategy to improve proposal effectiveness. Such learned approaches may achieve better agreement than unrelated draft models, but usually require compatible auxiliary weights or training.

### Lookup, suffix and lookahead approaches

Some workloads already contain their own proposals. A code-editing task might copy a function from the input. Extraction tasks often reproduce source text. N-gram and suffix-based methods exploit these repetitions, avoiding neural drafting altogether. Lookahead decoding (Fu et al., 2024) explores parallel generation without an external draft network. These methods may be especially attractive when the additional model would not fit into memory.

### Dynamic speculation lookahead

DISCO (Mamou et al., 2024) investigates changing the draft length rather than assigning every context the same K. This addresses the variation we saw in the geometric model. A model's confidence alone is not a guarantee of agreement with its target; the controller should be calibrated on relevant workloads.

### DFlash: making the drafter itself parallel

By 2026, a new bottleneck had become an explicit research target: even if the verifier is parallel, a traditional draft model still spends K sequential steps proposing K tokens.

DFlash (Chen, Liang and Liu, 2026) uses a lightweight block diffusion model for parallel drafting. The authors report over 6× lossless acceleration across selected models and tasks and improved speedups relative to EAGLE-3 in their experiments. These are reported study results, not expected performance on every GPU. The key conceptual development is that the drafter can propose a block in parallel rather than relying on one autoregressive invocation for every candidate.

Further work on block diffusion draft trees and DFlare (2026) investigates candidate structure and richer conditioning on target features. The vLLM project also describes support for parallel drafters including P-EAGLE, DFlash and DSpark in its July 2026 engineering article.

The trajectory is fascinating. First, researchers made target verification parallel. Then they began making the process that constructs the proposals parallel as well. The next useful question is not which method has the largest reported speedup, but which mechanism improves the limiting cost in your serving environment.

---

## 10. Experiment 1: testing the complete output distribution

A single-token experiment can demonstrate a probability identity. It does not exercise the main implementation difficulty of multi-token speculation: preserving the distribution as the context changes.

For this laboratory, I defined two three-state Markov models, P and Q. The conditional probability of the next token depends on the last committed token. They have deliberately different transition matrices.

```python
import numpy as np

P = np.array([
    [0.75, 0.20, 0.05],
    [0.15, 0.65, 0.20],
    [0.30, 0.10, 0.60],
])

Q = np.array([
    [0.90, 0.08, 0.02],
    [0.35, 0.45, 0.20],
    [0.05, 0.80, 0.15],
])
```

Starting from state zero, there are 3⁴ = 81 possible four-token continuations. We can calculate the exact target probability of every continuation by multiplying the appropriate transition probabilities. This gives a ground-truth distribution, rather than an approximate empirical reference.

The implementation compares three algorithms:

- Ordinary autoregressive sampling from P.
- Exact speculative sampling using Q, maximum draft length three, and residual correction.
- An intentionally incorrect speculative sampler that uses the same acceptance rule but samples from P after rejection rather than from the residual.

Each generated 60,000 four-token sequences, for 180,000 sequences in total. The metric is total variation distance between empirical frequencies and the analytically enumerated target joint distribution.

The essential correction in the implementation is:

```python
residual = np.maximum(p_row - q_row, 0)
corrected = sample(residual / residual.sum(), rng)
```

The actual results were:

- Ordinary sampling: TV = 0.00915.
- Correct speculative sampling: TV = 0.01179.
- Incorrect speculative sampling: TV = 0.21962.

![Joint distribution experiment](figures/02_joint_distribution.png)

*Figure 3. Observed total variation distance from the exact sequence distribution. Each algorithm generated 60,000 sequences. Lower is better. Original executed experiment.*

The incorrect sampler's deviation is far larger than the empirical deviations of the two correct methods. The small difference between baseline and exact speculation is compatible with ordinary finite-sample variation; it is not evidence that the exact algorithm changes the distribution.

This experiment makes the abstract proof tangible. A plausible-looking correction rule can produce the wrong joint distribution. Tests that merely confirm that a generated answer is grammatical would not detect the bug.

Seven unit tests in the companion repository additionally exercise identical distributions, disjoint supports, exact probability-mass reconstruction, normalized sequence probabilities, output length and the no-speculation fallback.

## 11. Experiment 2: adapting speculation to workload variation

A fixed draft length assumes that a single configuration is suitable for every request. To investigate the consequences of that assumption, I created a simulated workload containing three equally likely acceptance regimes: 0.12, 0.60 and 0.92.

These are deliberately selected synthetic conditions, not observed model acceptance values. Each round has a sequence of uniform random numbers that determine prefix survival. Every strategy uses the same underlying simulated rounds, making comparisons paired.

The normalized cost function is:

**C(K) = 1 + 0.15K + 0.025K²**

The quadratic term represents illustrative growth in verification overhead. It is not a fitted GPU cost curve. The baseline costs one.

The experiment evaluates 120,000 rounds, comparing all fixed lengths from zero to twelve, a policy using a noisy estimate of the regime, and a privileged policy with access to the true regime. The noisy estimate adds Gaussian noise with standard deviation 0.13 and clips the result to the interval from zero to one.

```python
def cost(k):
    return 1 + 0.15 * k + 0.025 * k * k


def expected(alpha, k):
    return sum(alpha ** i for i in range(k + 1))


def choose(alpha):
    return max(
        range(13),
        key=lambda k: expected(alpha, k) / cost(k),
    )
```

The evaluation aggregates total emitted tokens and divides by total assigned cost. This is not the mean of individual per-round speedups, which would weight cheap and expensive rounds equally.

The best fixed length in the evaluated sweep is K = 2, with modeled speedup 1.3939×. Fixed K = 8 achieves only 0.8981×, below ordinary decoding. The noisy adaptive policy achieves 1.5976×, approximately 14.61% higher than the best fixed configuration. The privileged regime policy reaches 1.6424×.

![Adaptive draft length experiment](figures/03_adaptive.png)

*Figure 4. Modeled throughput for fixed and adaptive lengths on the same 120,000 simulated rounds. The privileged policy is a reference with access to the true regime, not an optimized global upper bound. Original executed simulation.*

The point is not that these are the speedups we should expect on a real LLM. The controller is given a synthetic noisy proxy, and the proxy's cost is not charged. There is no learned confidence estimator in this experiment. In practice, we need to measure how much information a cheap signal carries about future acceptance and how much it costs to obtain that signal.

The result demonstrates a mechanism: when acceptance varies across requests and long blocks have growing costs, a single static length can leave useful performance on the table.

## 12. Experiment 3: training and testing two real miniature transformers

The Markov experiment verifies the probability algorithm. The cost simulation investigates the economics. Neither actually runs a transformer. So the third experiment trains two small causal transformers from scratch on an artificial language with a vocabulary of sixteen tokens.

The language generates predictable next tokens using the sum of the previous two tokens modulo sixteen, with random substitutions on approximately six percent of positions. It is not natural language, but it creates a task with genuine conditional dependencies and an imperfect prediction problem.

The training dataset contains 4,096 sequences, and the held-out dataset contains 256 separately generated sequences. The target uses width 64 and two transformer blocks; the draft uses width 32 and one block. Both use four attention heads and causal masking.

The trained target has 75,152 parameters and the draft has 12,656. Their held-out negative log-likelihoods are 0.5011 and 1.0729 respectively. The smaller draft is a weaker predictor on this synthetic task.

The following is the core of the greedy verification loop, simplified from the executable implementation:

```python
# x is the committed prefix, guessed is the proposed block.
# The causal model emits logits at every input position.
logits = target(torch.tensor([x + guessed]))[0]
predictions = logits[len(x) - 1:].argmax(-1).tolist()

for j, token in enumerate(guessed):
    if predictions[j] != token:
        x.append(predictions[j])
        break
    x.append(token)
else:
    x.append(predictions[-1])
```

The indexing matters. The logit at the last position of the existing prefix predicts the first new token. Subsequent logits predict subsequent candidates. The final logit provides the bonus prediction if the entire draft survives.

I generated 48 tokens for each of 32 held-out prompts, totaling 1,536 tokens per configuration. Every speculative configuration generated exactly the same tokens as ordinary greedy decoding on these prompts.

The baseline needed 1,536 target invocations. Draft lengths one, two, four and eight required 1,051, 916, 817 and 724 target invocations respectively. That is a 52.86% reduction for K = 8.

But wall-clock performance moved in the opposite direction. The baseline generated approximately 2,774 tokens per second, while K = 8 generated approximately 1,157 tokens per second in this run. The K = 8 condition made 4,742 draft invocations, and only 812 of the proposed tokens were accepted. The aggregate accepted/proposed fraction was about 17.12%.

![Transformer calls and CPU throughput](figures/05_transformer.png)

*Figure 5. Actual single-threaded CPU timings and target-call counts normalized to the ordinary greedy baseline. Lower target calls do not necessarily mean greater throughput. Original executed miniature-transformer experiment.*

Why was it slower? This educational implementation has no KV cache. It recomputes the entire prefix on every invocation. The draft makes many sequential calls, and the small CPU target is already cheap. Each extra Python and PyTorch invocation imposes overhead. The experiment is not representative of optimized GPU inference.

This negative result is perhaps the most valuable one in the laboratory. We can preserve greedy outputs, reduce target invocations and still make the system slower. The optimization becomes useful only when the actual cost structure supports it.

---

## 13. Implementing and profiling a production inference system

The next step is to translate these lessons to an actual inference engine. The current vLLM documentation describes speculative decoding for memory-bound workloads at low-to-medium query rates, as well as different drafting methods and dynamic configuration. The relevant documentation is linked in the references.

A generic server command for a compatible draft-model configuration is:

```bash
vllm serve TARGET_CHECKPOINT \
    --served-model-name target \
    --speculative-config '{
        "method": "draft_model",
        "model": "DRAFT_CHECKPOINT",
        "num_speculative_tokens": 4
    }'
```

Replace the checkpoint placeholders with supported models. Confirm the installed version, tokenizer compatibility, available memory and quantization support. Do not assume that a GGUF checkpoint and an AWQ checkpoint are interchangeable formats. This command is an example, not an executed server configuration from this article.

Use the same target checkpoint for the baseline and speculative configuration. Hold the chat template, numerical precision, maximum output length, sampling parameters and hardware constant. A same-family draft can be a sensible starting point, but acceptance depends on the processed distributions rather than family names alone.

### What temperature really changes

Temperature changes the sampling distribution. Acceptance is determined by the overlap between the actual processed target and draft distributions. Higher temperature does not mathematically imply lower overlap: for some distributions, softening them can bring them closer together. Top-k and top-p truncation can change the relationship further. Evaluate the settings your users actually receive.

### What concurrency changes

The cost of verification depends on how much other work is already scheduled. At low concurrency, a target pass may have spare arithmetic capacity for additional positions. At high concurrency, those positions can displace other requests or increase cache pressure. An optimization that improves inter-token latency for one user might reduce aggregate throughput across the server.

Dynamic speculation policies can adapt K to batch size and load. Monitor latency and throughput together. The best configuration for a desktop chat application may be different from the best configuration for a multi-user API.

### What quantization and MoE change

Quantization reduces weight storage and can change memory traffic, numerical predictions and kernel costs. Mixture-of-experts models activate subsets of their weights, so total parameter count does not directly describe draft or verification cost. Expert routing, memory locality and kernel scheduling can all affect the cost ratio. Measure rather than infer it from the ratio of parameter counts.

## 14. A reproducible benchmark protocol

A credible benchmark should make it possible to distinguish a useful algorithm from an unusually favorable configuration.

Start with a fixed held-out workload covering multiple prompt lengths, output lengths and task domains. Include both text that repeats the input and text requiring novel reasoning. Warm up each configuration. Sweep K = 0, 1, 2, 4, 8 and larger supported values. Repeat across multiple concurrency levels and record the hardware, software version, checkpoint revisions, quantization, cache settings and batch configuration.

Measure the following separately:

- Time to first token, which includes prompt processing and scheduling.
- Time per output token after generation begins, using engine-level instrumentation when available.
- End-to-end request latency and its percentile distribution.
- Aggregate generated tokens per second across concurrent requests.
- Accepted prefix length, accepted/proposed counts, failed requests and memory usage.

Streaming chunks are not necessarily individual tokens, so chunk intervals should not automatically be reported as per-token latency. A nonstreaming HTTP call measures end-to-end latency, not decode-only time. Also distinguish the total number of committed output tokens from accepted draft tokens: correction and bonus tokens are part of the output.

The optional benchmark.py in the companion repository sends requests to named local OpenAI-compatible endpoints and records response completion counts, elapsed time and any returned metrics. It is intentionally a small serial end-to-end harness. Use an engine's serving benchmark and profiling tools for streaming, concurrency, GPU memory and robust percentile measurements.

### Run the companion lab

After extracting the repository, use the following commands:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m unittest -v
python lab.py
python transformer_demo.py
python figures.py
```

The first experiment requires NumPy. The transformer experiment additionally requires PyTorch, and the figures require Matplotlib. No external model weights or API keys are needed for these experiments. The optional server benchmark is separate and requires a running compatible endpoint.

The repository contains the complete code, results, execution logs, figure files and README. Readers can reproduce the analysis, change the draft transition matrix, vary the simulated controller noise or train a stronger miniature draft model to investigate how its agreement affects the number of calls.

## 15. Limitations and practical conclusions

The three experiments intentionally isolate distinct questions. The Markov model validates stochastic sampling at sequence level on a small state space. The adaptive experiment illustrates a cost trade-off using assigned costs and a synthetic proxy. The transformer experiment implements greedy verification using trained neural models but lacks KV caching, optimized kernels and production batching. It is one CPU timing run, not a statistically robust GPU benchmark. These distinctions matter more than making every result sound impressive.

The literature contains strong reported speedups, but the conditions differ across methods, models, hardware and workloads. The original draft supplied illustrative RTX 4090 numbers, not executed measurements; they are not presented here as empirical results. The domain-specific anecdotes and universal acceptance thresholds have also been omitted rather than treated as validated evidence.

If you are building a local inference application, start by measuring a clean baseline. Select a draft compatible with your target. Verify correctness against the target's sampling semantics. Sweep proposal lengths, inspect prefix survival, and profile the actual cost of verification and drafting. Repeat at the production concurrency and sampling settings. If there is no improvement in your real latency or throughput objective, disable speculation or try a cheaper drafting mechanism.

The central lesson is that statistical correctness and speed are separate properties. Exact sampling tells us that the algorithm can preserve what the model generates. The hardware and workload determine whether the algorithm saves time.

Speculative decoding is a particularly elegant example of a broader principle in computer science: expensive computation does not always have to be the first computation we perform. Sometimes a cheap guess, followed by a rigorous verification step, is the better algorithm.

And sometimes, as the CPU experiment shows, the better algorithm for a particular machine is still the original one.

---

## References

1. Williams, S., Waterman, A., & Patterson, D. (2009). Roofline: An Insightful Visual Performance Model for Multicore Architectures. Communications of the ACM. [Paper](https://doi.org/10.1145/1498765.1498785).
2. Vaswani, A., et al. (2017). Attention Is All You Need. NeurIPS. [Paper](https://arxiv.org/abs/1706.03762).
3. Leviathan, Y., Kalman, M., & Matias, Y. (2023). Fast Inference from Transformers via Speculative Decoding. ICML. [Paper](https://proceedings.mlr.press/v202/leviathan23a.html).
4. Chen, C., et al. (2023). Accelerating Large Language Model Decoding with Speculative Sampling. [Paper](https://arxiv.org/abs/2302.01318).
5. Miao, X., et al. (2024). SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification. [Paper](https://arxiv.org/abs/2305.09781).
6. Cai, T., et al. (2024). Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads. [Paper](https://arxiv.org/abs/2401.10774).
7. Li, Y., et al. (2024). EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty. [Paper](https://arxiv.org/abs/2401.15077).
8. Li, Y., et al. (2024). EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees. [Paper](https://arxiv.org/abs/2406.16858).
9. Li, Y., et al. (2025). EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test. [Paper](https://arxiv.org/abs/2503.01840).
10. Gloeckle, F., et al. (2024). Better & Faster Large Language Models via Multi-token Prediction. [Paper](https://arxiv.org/abs/2404.19737).
11. Fu, Y., et al. (2024). Break the Sequential Dependency of LLM Inference Using Lookahead Decoding. [Paper](https://arxiv.org/abs/2402.02057).
12. Mamou, J., et al. (2024). Dynamic Speculation Lookahead Accelerates Speculative Decoding of Large Language Models. [Paper](https://arxiv.org/abs/2405.04304).
13. Chen, J., Liang, Y., & Liu, Z. (2026). DFlash: Block Diffusion for Flash Speculative Decoding. ICML. [Paper](https://proceedings.mlr.press/v306/chen26bv.html).
14. Accelerating Speculative Decoding with Block Diffusion Draft Trees (2026). [Preprint](https://arxiv.org/abs/2604.12989).
15. DFlare: Scaling Up Draft Capacity for Block Diffusion Speculative Decoding (2026). [Preprint](https://arxiv.org/abs/2606.02091).
16. vLLM. Speculative Decoding. [Documentation](https://docs.vllm.ai/en/stable/features/speculative_decoding/).
17. vLLM. Dynamic Speculative Decoding. [Documentation](https://docs.vllm.ai/en/latest/features/speculative_decoding/dynamic_speculative_decoding/).
18. vLLM (2026, July 28). Parallel All the Way Down: Beyond Single-Token Generation with Speculative Decoding. [Engineering article](https://vllm.ai/blog/2026-07-28-speculators-parallel-drafting).

**Research integrity:** Original experimental findings are explicitly distinguished from theoretical calculations and published research. The included results and logs are from the executed offline experiments. The optional server harness was not run against a live inference endpoint. Selected publication records and abstracts were verified, rather than all papers being freshly reviewed in full. No production hardware speedup is claimed from these educational experiments.
