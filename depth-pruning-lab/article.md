# How Many Layers Can You Remove From an AI Model Before It Stops Being Intelligent?

*The science of transformer redundancy, why the layers that appear least important may be essential, and how to measure the limits of model compression through reproducible PyTorch experiments.*

In 2024, a group of researchers from Cambridge and NVIDIA reported something that seems almost incompatible with the way we usually think about large language models. They removed approximately a third of the self-attention sublayers in Mistral 7B without reducing its measured MMLU accuracy.

Imagine spending millions of dollars training a neural network and then discovering that some of its expensive computations can be skipped. What were those computations doing in the first place?

That question motivated a smaller experiment. I trained three six-block causal transformers on a synthetic sequence-prediction task. Then I started taking them apart. No weights were changed during the initial pruning sweep. I removed blocks from the beginning, the end, at random, and according to several measures of importance.

The original models had an average held-out perplexity of 1.983. Removing three of their six blocks through an iterative loss-based criterion increased it to 3.286. Removing the same number from the beginning increased it to 6.210.

Then I trained the surviving half for another 80 optimization steps. Perplexity fell back to 2.003. A separate, natively three-block transformer achieved 1.995.

This was not an experiment on Mistral or a reproduction of its benchmark. It was a controlled experiment on a tiny network trained from scratch, with an easily understood objective. And the most useful result was not that pruning worked. It was that the answer depended on which parts of the network were removed, what task we asked it to perform, and whether we let it learn again afterward.

A model can be redundant without being expendable in every setting. A layer can barely change a representation and still be indispensable to the computation. And a small model created by cutting apart a large one is not necessarily better than a small model trained directly.

That is the story of depth pruning.

**[Insert Figure 1: `01_pruning_sweep.png`]**

*Figure 1. Original experiment: equal numbers of deleted blocks produce different perplexity curves. Each point is the mean over three independently trained tiny transformers.*

## Abstract

Transformer depth pruning removes complete residual blocks or individual attention and feed-forward sublayers to reduce inference computation. Research has shown substantial redundancy in pretrained models, but the empirical relationship between representational similarity, causal contribution, downstream accuracy and wall-clock performance is task- and architecture-dependent. This article develops the mathematics of residual transformations, block influence, loss-based ablation and inter-layer interactions; reviews depth-pruning research from residual networks and LayerDrop to 2026 studies of error propagation and reasoning; and presents a reproducible CPU experiment involving three trained causal transformers, six block-selection strategies, separate sublayer ablations, recovery training and a native shallow baseline. On this synthetic task, iterative ablation achieves a better mean perplexity than fixed rankings at several pruning budgets; attention becomes more important than feed-forward computation at aggressive removal ratios; and recovery almost restores baseline perplexity. These findings motivate model-specific, task-specific validation rather than a universal safe pruning percentage.

## Contents

1. Why depth exists in the first place
2. What exactly are we removing?
3. The surprising research history of layer redundancy
4. Cosine similarity and the geometry of residual networks
5. Measuring causal relevance instead of geometric change
6. Why individual layer scores cannot predict a combination
7. What the latest research tells us about attention and reasoning
8. Perplexity, accuracy and the meaning of a pruning cliff
9. Building the experimental laboratory
10. Results: what happens when we remove the layers?
11. Attention versus feed-forward pruning
12. Recovery training and the native smaller model
13. The hardware mathematics: when fewer blocks actually mean lower latency
14. A practical checkpoint-pruning workflow
15. Limitations and open research questions
16. Conclusion and references

## 1. Why depth exists in the first place

In a standard neural network, each layer constructs a representation from the output of the previous layer. Depth lets the network reuse intermediate computations rather than expressing every interaction in a single enormous transformation. In theoretical settings, a function expressible by a deep network can require dramatically greater width in a shallow network (Telgarsky, 2016). That is an expressivity result, not a promise that every layer of a trained transformer is necessary.

Residual networks changed the practical relationship between depth and optimization. Instead of asking a layer to learn an entirely new representation, a residual block can learn an update to an existing one (He et al., 2016).

For a simplified residual block:

```text
h[l+1] = h[l] + F[l](h[l])
```

Here `h[l]` is the incoming hidden state and `F[l]` is a learned transformation. If the best update is approximately zero, the identity path remains available. Backpropagation also has an identity component through that path. Neither observation guarantees that arbitrarily deep networks are easy to train, but both help explain why adding and subsequently removing residual blocks is a meaningful experiment.

A transformer extends this idea. In a pre-normalized decoder block, we can schematically write:

```text
u[l]   = h[l] + Attention(Norm1(h[l]))
h[l+1] = u[l] + MLP(Norm2(u[l]))
```

The attention transformation mixes information between token positions. The feed-forward network transforms the representation of each token, often using a much larger intermediate width. A causal mask prevents a token from attending to future tokens. Layer normalization and the residual pathways help maintain useful numerical behavior. Exact normalization, gating, positional encoding and attention architecture vary between model families.

The residual stream carries information across the stack. Each block may add a feature, retrieve information from another position, transform an existing feature, or make an earlier feature more usable by a later computation. There is no requirement that each block perform a completely independent task. And there is no requirement that every block be equally useful on every input.

Depth therefore gives the model *capacity to perform sequential transformations*. Training decides how much of that capacity is actually used. Pruning asks a different question: which transformations remain necessary once the model has learned a particular function?

## 2. What exactly are we removing?

The word pruning is overloaded. Removing individual weights is not equivalent to removing an attention head, a hidden dimension, or an entire transformer block.

**Unstructured weight pruning** sets individual weights to zero. It can reduce the number of nonzero parameters but may leave tensor shapes unchanged. Real speedups depend on whether the runtime uses an appropriate sparse representation and kernels. SparseGPT is an influential one-shot method in this category (Frantar and Alistarh, 2023).

**Width pruning** removes structured dimensions, neurons or attention heads, changing matrix shapes. It preserves depth but reduces arithmetic and, potentially, weight traffic. SliceGPT uses transformations of representations to enable removal of dimensions (Ashkboos et al., 2024). Tensor-core alignment and kernel selection can matter as much as theoretical operation counts.

**Depth pruning** removes complete blocks. The network still operates at the original hidden dimension, but it executes fewer sequential transformations. This makes it attractive for standard dense hardware. A Python bypass is sufficient to test quality, but a deployment artifact should physically remove the unused modules and save the matching architecture metadata.

**Sublayer pruning** removes attention or the MLP branch independently. If attention is bypassed, the MLP can still transform the residual stream. If the MLP is bypassed, token mixing remains available. In an implementation that truly skips the attention projections and cache allocation, removing attention also removes that sublayer's KV-cache contribution.

These operations have different effects. Suppose a hypothetical model has 32 blocks. Removing eight attention sublayers is a 25% reduction in the *number of attention sublayers*, but not a 25% reduction in total model parameters or whole-block depth. Removing eight full blocks eliminates eight attention modules and eight MLPs. Quantizing every weight to four bits is yet another operation: the model may execute all 32 blocks, but its weights occupy less storage.

Much misleading reporting on model compression starts by conflating these denominators. A responsible pruning result specifies the architecture, unit of deletion, baseline, method, calibration dataset, recovery procedure, evaluation task and runtime.

## 3. The surprising research history of layer redundancy

The idea of removing layers is older than modern LLMs. LayerDrop, introduced by Fan, Grave and Joulin (2019), trains a transformer with stochastic layer removal so that different inference depths become available. It is an important distinction: a network trained to tolerate missing layers has seen a different optimization problem from one whose layers are removed after convergence.

The newer literature asks whether ordinary pretrained networks already exhibit useful redundancy without this explicit training strategy.

ShortGPT (Men et al., 2024/2025) proposed measuring the change in hidden states as they move through a block. It uses a simple geometric score to rank candidate blocks for removal. The striking idea is that expensive model compression need not always begin with a complex optimization problem; sometimes an inexpensive measurement and direct deletion is a competitive baseline.

Gromov et al. (2024/2025) studied similarity between representations at different depths to identify contiguous spans to remove. With their pruning and healing procedure, some tested open-weight models retained much of their question-answering performance after substantial depth reduction, in selected cases approaching half the layers. Their study also employed parameter-efficient recovery. The result is not evidence that every model can lose half its blocks without retraining.

Shortened LLaMA (Kim et al., 2024) examined depth reduction, inference performance and methods for recovering quality. Their results motivate continued pretraining for aggressive pruning rather than assuming a small adapter can reconstruct every lost capability. It also makes a useful comparison against width reduction, which does not necessarily yield efficient matrix shapes.

Siddiqui et al. (2024) explicitly distinguished block pruning from attention and MLP removal. They explored task-aware metrics and lightweight approximations of removed updates. This is where the often-cited Mistral result comes from: in a particular setting, approximately one-third of attention sublayers were removed without reducing reported MMLU accuracy. Their research also demonstrates that optimizing one measurement can hurt another, including mathematical reasoning.

The historical lesson is not that neural networks are universally wasteful. It is that training a model with a given architecture does not prove that architecture is the minimal one capable of a particular measured behavior.

## 4. Cosine similarity and the geometry of residual networks

Imagine observing a hidden vector before and after a transformer block. If the two vectors point in nearly the same direction, the block appears to have done very little. This is the starting intuition behind Block Influence (BI).

For input vector `x` and output vector `y`, cosine similarity is:

```text
cos(x, y) = (x · y) / (||x|| ||y||)
BI[l]    = mean(1 - cos(h[l], h[l+1]))
```

The average is over non-padding token positions and calibration examples. A lower score suggests a smaller angular transformation. Because all blocks' inputs and outputs can be collected in the same evaluation pass, BI is relatively inexpensive.

To understand its limitations, decompose the residual update into a component parallel to the input and a component perpendicular to it. Let `e = x / ||x||` and write:

```text
F(x) = a e + b
where e · b = 0

y = (||x|| + a)e + b
```

When the parallel component leaves the sign unchanged, the angle is governed by:

```text
cos(x, y) = (||x|| + a) / sqrt((||x|| + a)^2 + ||b||^2)
```

For a small perpendicular update relative to the residual magnitude, expanding the denominator gives:

```text
1 - cos(x, y) ≈ ||b||² / (2(||x|| + a)²)
```

This is an angular statement. It says nothing by itself about which coordinates the next layer reads or how the final classifier uses them.

Consider an original two-dimensional counterexample. The residual vector is `x = (1000, 0)`, and a layer adds `(0, 1)`. The cosine distance is approximately 0.0000005. An output rule that predicts one label when the second coordinate exceeds 0.5 and another otherwise changes its decision completely when the block is removed. Increasing the first coordinate makes the angle arbitrarily small without changing this consequence.

The reverse is also possible. Imagine a transformation that rotates a nuisance subspace ignored by the downstream readout. The hidden vector changes substantially, but the output stays the same.

These examples distinguish *observational similarity* from *functional relevance*. They are not a proof that BI is always bad. Geometric similarity can correlate with redundancy, especially in architectures with large residual streams and small updates. It is simply not a sufficient condition for dispensability.

Hinostroza et al. (2026) make this limitation formal and study it empirically across LLMs. Their ICLR work motivates directly measuring the effect of deletion instead of treating angles as an infallible ranking. A practical engineer can use BI to screen candidates and then verify promising deletions on real tasks.

## 5. Measuring causal relevance instead of geometric change

Let `S` be the set of blocks removed from a model. Write `J(S)` for the held-out negative log-likelihood of the model with those blocks bypassed. For a single block `i`, its deletion cost is:

```text
Δ[i] = J({i}) - J({})
```

A small positive value means removal has little measured cost. A negative value is possible: for example, the block may contribute to overconfidence or interfere with the task. A deletion experiment measures the behavior of the *modified network*, not the abstract importance of a layer independent of all others.

If we care about classification, we can replace NLL with error rate. If we care about structured output, we might use exact constraint violations. For an agentic workflow, task completion, tool authorization and successful recovery could matter more than next-token likelihood.

The cost of ablation is higher than BI. A static single-layer ranking on a model with L blocks requires L+1 evaluations of the calibration set, including the baseline. It therefore makes sense to start with the least expensive useful procedure, then escalate to more accurate measurements where the stakes justify it.

A related approach measures changes in output logits rather than correctness. For a fixed prefix, we can compare the original model's distribution p with the pruned model's distribution q:

```text
KL(p || q) = sum over tokens of p(token) log(p(token)/q(token))
```

This measures deviation from the parent model, not ground-truth correctness. A high-quality student might legitimately improve on an incorrect teacher. It can be useful to combine teacher fidelity and task loss, rather than declaring either one the absolute ground truth of importance.

At production scale, an evaluation should also measure distribution tails. A small average degradation can conceal a catastrophic regression on one language or one type of mathematical problem. In statistical terms, a ranking derived from a finite calibration sample is an estimator with uncertainty, not an intrinsic property of the weights.

## 6. Why individual layer scores cannot predict a combination

Consider two blocks that implement redundant pathways. Either one can produce a useful feature. Removing one seems harmless, but removing both eliminates the feature altogether. This creates an interaction that a one-at-a-time score cannot detect.

Define a pairwise interaction:

```text
I(i,j) = J({i,j}) - J({i}) - J({j}) + J({})
```

If `I(i,j)` is positive, joint deletion is more damaging than the sum of separate deletions. A negative interaction means the deletions are less damaging together than expected from additive costs. Neither sign is guaranteed in a nonlinear network.

This suggests an adaptive procedure. Start with no deleted layers. At each step evaluate all remaining candidates conditioned on the current deletion set. Remove the candidate that minimizes the new calibration loss. Repeat until the resource budget is reached.

```python
removed = []
remaining = list(range(num_blocks))

while remaining and len(removed) < budget:
    best = min(
        remaining,
        key=lambda i: calibration_loss(removed + [i])
    )
    remaining.remove(best)
    removed.append(best)
```

This is greedy subset selection. It is not globally optimal. A combination of two moderately relevant blocks could be preferable to a combination containing the individually least relevant block. If all depths are explored, the number of greedy candidate evaluations grows approximately quadratically with L; selecting k layers costs `kL - k(k-1)/2` candidate evaluations. Exact subset search at fixed k requires `C(L,k)` evaluations. With 32 blocks and eight removals, that is 10,518,300 possible subsets.

A game-theoretic alternative is the Shapley value. Define a utility U for retained subsets. The contribution of one layer is its average marginal utility over different coalitions, with appropriate combinatorial weights. The expensive part is evaluating the model across those coalitions. Recent research, *Pruning as a Cooperative Game* (2026), proposes a surrogate model to estimate these contributions more efficiently (see reference below). This is a promising approach to interactions, not a guarantee that learned importance scores transfer to every deployment.

Another interpretation comes from error propagation. Removing block i introduces a perturbation to its output. For small perturbations in a differentiable model, the later transformations approximately propagate that error through their Jacobians:

```text
δ[h[l+1]] ≈ (I + J_F[l]) δ[h[l]]
```

An upper bound on the norm of the accumulated error is the product of operator norms of the downstream Jacobians times the initial perturbation norm. In practice those bounds may be extremely loose; the direction of the error matters. Basu, Basu and Deb (2026) investigate empirical contraction and amplification profiles for transformer compression and report a 1.22× wall-clock gain from physical depth deletion in their setting. Their work is useful because it puts the *propagation* of compression errors, not simply their local size, at the center of the analysis.

Removing a layer near the beginning can affect many downstream computations. Removing one at the end can instead immediately disrupt the final readout. This is why reverse-order removal is worth benchmarking but not a theorem about all transformers.

## 7. What the latest research tells us about attention and reasoning

A particularly interesting direction is finding useful criteria that require little or no calibration data. Saikumar and Varghese (2025) propose Gate-Norm, a weight-only ranking based on query-key coupling. On their tested LLaMA-13B variants, the removal of up to 16 of 40 attention sublayers is associated with throughput gains up to 1.30× and mean zero-shot accuracy within 1.5 percentage points of baseline across the selected tasks. It is a separate experiment from the Mistral result, with a different architecture and evaluation suite. It cannot be used to establish a universal 40% limit.

Why might attention be removable? In some large pretrained models, attention updates at certain depths may be small, redundant with earlier computations, or compensable through remaining blocks. An MLP may also perform much of the local transformation needed for a given task. But attention supplies the mechanism for mixing information between positions. A task that cannot be solved from a single token is an important counterexample to a universal attention-redundancy rule.

A different line of 2026 work, *Reassessing Layer Pruning in LLMs*, explores a straightforward tail-pruning approach followed by targeted fine-tuning of the output head and remaining final layers. That is a useful reminder that the best *unhealed* deletion and the best *recoverable* deletion need not coincide.

An even more consequential warning comes from Wang et al. (2025/2026). Their research examines whether models can still benefit from additional inference-time reasoning after depth pruning. They report that deleting as few as one or two layers can seriously impair long-chain reasoning and test-time scaling in studied models, even when conventional knowledge and shallow-reasoning evaluations remain comparatively stable. Standard supervised fine-tuning did not reliably restore the lost scaling behavior in their study.

This changes what an inference engineer should measure. It is not sufficient to check whether a compressed model can answer a multiple-choice question with a familiar prompt. We also need to measure its ability to follow long instructions, handle long contexts, benefit from extra reasoning tokens, recover from intermediate errors, and remain reliable on the hard cases where our product depends on it.

Think about a coding agent. The same model might answer syntax questions accurately after pruning, yet fail a twenty-step debugging trajectory. If a cheaper model needs more attempts to obtain a correct solution, token-level throughput is only half of the economics. A 1.3× faster model can be more expensive per successful task if its success probability falls sufficiently.

For example, if a baseline costs one unit per attempt and succeeds 90% of the time, the idealized expected cost of repeated attempts is 1/0.9 = 1.11 units. A pruned model costing 0.77 units but succeeding 60% of the time costs 0.77/0.6 = 1.28 units per success under independent retries. Real retries may be correlated, and evaluation may not reliably detect success. The simple calculation still shows why the target metric should reflect the product, rather than the fastest token stream.

## 8. Perplexity, accuracy and the meaning of a pruning cliff

For a sequence of N predicted tokens, average negative log-likelihood is:

```text
NLL = -(1/N) sum_t log p(x[t] | x[<t])
PPL = exp(NLL)
```

Perplexity measures the geometric inverse probability assigned to observed tokens. On a common vocabulary and dataset, smaller is better. It is sensitive to probability calibration even when the most likely token remains unchanged.

Suppose the baseline NLL is 2.0 and the pruned model's NLL is 2.1. Perplexity increases by a factor of `exp(0.1)`, or approximately 1.105. If NLL increases by 1.0, perplexity increases by a factor of 2.718. A plot in perplexity space can therefore look increasingly steep even if NLL changes linearly. A steep curve is not automatically evidence of a genuine phase transition.

A useful operational definition of a pruning cliff is a point where an additional deletion causes an unacceptable loss of a predefined capability, after accounting for measurement variability. It is not a universal percentage. A useful plotting practice is to show NLL, perplexity and task accuracy side by side, examine per-step differences, and repeat the measurement across datasets and model seeds.

On an evaluation set of paired examples, a confidence interval for the difference can be obtained by resampling examples or documents, preserving pairing between the original and pruned model. Language tokens within a sequence are correlated, so treating each token as an independent sample can give an overly narrow interval. If you compare many layer subsets on the calibration set, you must reserve independent examples for the final report. Otherwise repeated optimization can select a model that appears safe only because the measurement is noisy.

The relevant question is not whether a change is statistically significant in the abstract. It is whether the uncertainty around a capability regression is compatible with the application's tolerance. A team should define the quality floor before choosing a candidate, especially when evaluating safety-related behavior.

## 9. Building the experimental laboratory

For the companion implementation I wanted a small experiment that can actually be executed without a cloud API, a large GPU or an expensive checkpoint. We use a fully trained causal transformer on a synthetic sequence process where the importance of token-to-token mixing is easy to reason about.

### 9.1 The data-generating process

Our vocabulary contains twelve symbols, numbered zero to eleven. The first two tokens of a sequence are sampled uniformly. For subsequent tokens, the regular rule is:

```text
x[t] = (x[t-2] + 1) mod 12
```

At each subsequent position, with probability 0.10 we replace the rule's output with a uniformly sampled token. The replacement can coincide with the rule. At test time, a second distribution increases that replacement probability to 0.30. The data generator is intentionally simple so that readers can reason about what a model needs to learn. No public natural-language data is used.

The target is next-token prediction. The first next-token target is intrinsically ambiguous because the second symbol is sampled independently. Every later target can in principle use the preceding context to infer the regular rule, subject to noise. This is a good test for causal attention because information from the previous position is useful for most predictions.

### 9.2 The network and training protocol

The transformer has six pre-normalized blocks, a hidden dimension of 32, four attention heads and a feed-forward width of 64. Learned token and positional embeddings are followed by a final normalization and an untied vocabulary projection. It has 52,608 trainable parameters.

We use three independent seeds (0, 1 and 2), 180 AdamW updates per full model, a batch size of 24, learning rate 0.002, gradient clipping at one, and no dropout. For each seed, the train, calibration, held-out test and shifted test contain 2048, 128, 256 and 256 independently generated sequences, respectively. Sequences may coincide by chance; they are independent draws, not guaranteed distinct strings.

Each model learns from length-16 input sequences and predicts sixteen next tokens. We compute teacher-forced NLL and exact next-token accuracy over the same held-out examples for all strategies. We use the calibration set for ranking and never use held-out outcomes to construct a removal ordering. The three training seeds offer a small measure of robustness; they do not justify sweeping statistical claims about large models.

### 9.3 Implementing residual bypass and physical deletion

The actual model is in `lab.py` in the companion repository. The central operation is conceptually this:

```python
for i, block in enumerate(self.blocks):
    if i not in skip:
        x = block(x)
```

The bypass makes it easy to score candidate sets without mutating the original network. For final complete-block measurements, copy the model and retain only selected modules:

```python
import copy
from torch import nn

def physical(model, skip):
    candidate = copy.deepcopy(model)
    candidate.blocks = nn.ModuleList(
        b for i, b in enumerate(candidate.blocks)
        if i not in skip
    )
    return candidate.eval()
```

The physical deletion should have the same forward function as bypassing the corresponding residual blocks, provided that there are no layer-index-dependent behaviors. One of the unit tests explicitly checks that these two operations agree. Real checkpoint surgery is more complex because KV-cache indexing, layer-specific configuration and serialization metadata also matter.

### 9.4 The comparison

For each seed, the complete-block sweep compares six selection procedures at every deletion count from zero to five:

- Tail: remove final blocks first.
- Head: remove initial blocks first.
- Cosine: rank by ascending Block Influence on calibration inputs.
- Static ablation: rank by ascending single-block calibration NLL increase.
- Random: one reproducible randomly shuffled order per seed.
- Greedy: recompute conditional deletion cost after each removal.

We separately bypass attention or MLP sublayers using a static ablation ranking. Then we remove three complete blocks using the greedy criterion and allow 80 recovery updates. Finally we train a native three-block model from scratch for 180 steps. Recovery and native training are not matched in total training compute; the recovery model inherits the original training.

The experiment records 108 complete-block sweep rows, 42 sublayer rows and 18 physical-depth timing points across the three seeds. Rows include repeated baseline observations, so they should not be counted as independent models. Results are in `results.json` along with the exact removal orders and each seed's metrics.

## 10. Results: what happens when we remove the layers?

The original models achieve a mean test perplexity of 1.983 and next-token accuracy of 85.73%. A uniform predictor would have perplexity 12. The models have learned a substantial portion of the synthetic regularity.

At one block removed, average held-out perplexity is 2.108 for tail deletion, 2.254 for head deletion and 2.254 for cosine-based selection. Both static loss ranking and iterative loss ranking achieve 2.062. Because greedy and static ablation start with the same candidate within each seed, these two methods agree at the first step by construction.

At two blocks removed, the values diverge: 2.591 for tail, 3.674 for head, 2.590 for BI, 2.493 for static ablation, and 2.418 for greedy ablation. At three blocks removed, greedy reaches 3.286, while static ablation and tail reach 3.742, cosine 3.783, random 3.834 and head 6.210.

The differences grow with aggressive pruning. At five removed blocks, leaving just one, even greedy selection reaches 9.148. Random achieves 9.919 and static ablation reaches 10.027. This is not a perfectly flat safe region followed by a universal cliff. It is a gradual deterioration that becomes more severe as the representation loses more capacity. The original claim that the curve must always collapse at a particular ratio is too strong.

Next-token accuracy makes the practical interpretation clearer. Under greedy selection the mean accuracy changes from 85.73% at full depth to 85.25%, 83.42%, 73.30%, 53.66% and 25.97% after deleting one through five blocks. Perplexity is already moving at the early budgets even when the most likely token is usually unchanged. This illustrates why we need both metrics.

### Does cosine similarity predict the actual deletion effect?

Across the six individual blocks in each model, the Spearman rank correlations between calibration BI and held-out deletion NLL are 0.314, −0.314 and 0.143. There are only six points per correlation. They are descriptive and too few for strong inferential claims. The important observation is that cosine-based rankings did not reliably track the actual effect of deleting the block in this specific experiment.

In all three seeds, BI chooses the first block for deletion. The loss-based criterion chooses block 5, 4 and 5 respectively (one-indexed). The two criteria therefore disagree in a particularly interpretable way: a relatively small geometric transformation near the beginning can be functionally important to the downstream computation.

**[Insert Figure 2: `02_cosine_ablation.png`]**

*Figure 2. Each marker represents one transformer block. The x-axis is its calibration Block Influence; the y-axis is the change in held-out NLL upon removal. Labels denote block numbers. Correlations are descriptive, based on six blocks per seed.*

### What happens under distribution shift?

For the greedy configurations, mean perplexity on the noisier test distribution changes from 4.687 to 4.542, 4.637, 5.455, 7.180 and 10.581 as blocks are removed. Interestingly, removing one block improves this shifted metric in the three-seed average while hurting ordinary test perplexity. A possible explanation is that pruning changes confidence under increased noise. We did not isolate the mechanism, so this is a hypothesis rather than a measured causal explanation.

**[Insert Figure 3: `06_shift.png`]**

*Figure 3. The same greedy deletion order evaluated on the original 10% replacement process and the shifted 30% replacement process. The selection was based only on original-distribution calibration NLL.*

The result demonstrates a point frequently lost in compression benchmarks: redundancy is defined relative to a task and distribution. Even when the architecture and weights are unchanged, changing the evaluation distribution can change which pruning budget appears best.

## 11. Attention versus feed-forward pruning

The original Mistral research suggests attention sublayers can sometimes be removed more aggressively than MLP sublayers. Does our small experiment agree?

At three sublayers removed, mean perplexity is 2.352 for attention bypass and 2.223 for MLP bypass. When all six attention sublayers are bypassed, perplexity reaches 33.246. With all six MLP sublayers bypassed, it reaches 3.791.

**[Insert Figure 4: `03_sublayers.png`]**

*Figure 4. Attention and feed-forward bypasses ranked by single-sublayer calibration loss. Bands show the minimum and maximum across seeds; the y-axis is logarithmic.*

This is not evidence that Mistral's research is incorrect. The task is different. In our model, the previous token is crucial to the recurrence. Without attention, all remaining transformations operate independently at each sequence position, so there is no mechanism for retrieving that previous token. Positional embeddings do not encode the content of a different position. Some regularity might still be exploitable from marginal statistics, but the principal contextual signal has disappeared. Perplexity can exceed vocabulary size when the surviving model is confidently wrong; 33.246 is not a mathematical impossibility on a 12-symbol alphabet.

With the MLPs bypassed, attention, residual paths, norms and the readout remain. The network can still combine information across positions, although it has less nonlinear processing capacity. It is therefore unsurprising that aggressive attention removal is particularly harmful here.

A subtle detail: the sublayer experiment measures functional bypass, not the latency of a serialized, physically compact attention-pruned checkpoint. It compares equal counts of sublayers, not necessarily equal compute or parameter removal. This distinction matters when translating the observation to GPU hardware.

The more useful conclusion is that the capability being evaluated determines which computation is indispensable. A model trained on factual recall, long-context retrieval, synthetic recurrence or coding may have very different sensitivity profiles.

## 12. Recovery training and the native smaller model

Removing a block changes the distribution of inputs to its successors. Even if the lost transformation was modest, the remaining network was optimized under the assumption that it existed. Fine-tuning can adapt the remaining computation to the new interface.

In the lab, the three-block greedy-pruned model has mean perplexity 3.286 before recovery. After 80 additional AdamW updates at learning rate 0.001, its mean perplexity is 2.003. That is close to the full six-block baseline of 1.983. The reduced model has 26,976 parameters, about 48.72% fewer than the parent.

But the native three-block model trained from scratch for 180 updates achieves 1.995. This is an important control. The larger parent is not automatically the best route to a smaller model, at least for this simple task. The recovery path used 180 full-model updates plus 80 shallow-model updates, whereas the native model used only 180 shallow-model updates. We have not performed a compute-matched scaling study; the result establishes only that native training is competitive in this particular experiment.

**[Insert Figure 5: `04_recovery.png`]**

*Figure 5. Mean held-out perplexity before and after recovery, alongside a separately trained three-block baseline. Error bars represent population standard deviation across three seeds, not confidence intervals.*

For pretrained LLMs, the economics can be different. The parent model may already contain capabilities that would be prohibitively expensive to train again. We might exploit the original weights as an initialization and distill its behavior into a smaller architecture. A common distillation objective combines supervised loss on target labels and divergence from teacher outputs (Hinton et al., 2015):

```text
L_student = (1 - λ) CE(y, student) + λ T² KL(p_teacher,T || p_student,T)
```

Here T is the temperature used to soften teacher and student distributions, not sequence length. The temperature-squared factor is a conventional scaling for the distillation gradient. It is possible to include hidden-state alignment as another objective, but layer correspondence becomes nontrivial after pruning.

Minitron research (Sreenivas et al., 2024) compares different structural compression approaches together with distillation. Shortened LLaMA also shows why recovery strategy matters. These studies motivate benchmarking the whole recipe, including the cost of healing, rather than comparing parameter count alone. If the application is reasoning-intensive, ordinary supervised recovery may not be enough; the test-time-scaling results discussed earlier are particularly relevant.

## 13. The hardware mathematics: when fewer blocks actually mean lower latency

So far we have considered quality. The second half of the engineering decision is latency and memory.

Suppose baseline inference time is decomposed into a block-dependent part and other work: tokenization, sampling, embeddings, output head, scheduler and memory allocation. Let f be the fraction of baseline latency attributable to the removed class of repeated computation. If a fraction r of that work is eliminated, and its cost is uniform, an Amdahl-style estimate gives:

```text
S = 1 / (1 - f r)
```

If block operations represent 80% of latency and one quarter of them are eliminated, the idealized speedup is 1/(1 − 0.8 × 0.25) = 1.25×. Removing half the repeated work gives 1.67×, not 2×. These are illustrative predictions, not hardware measurements. Actual f depends on prompt length, batch size, cache layout and the device.

During autoregressive decode with batch one, weight traffic can dominate. Removing full blocks reduces the bytes that need to be accessed as well as the arithmetic. In other words, **being memory-bandwidth bound is not a reason depth pruning cannot help**. It may be exactly why eliminating weight-bearing layers helps. In a high-batch regime, many operations become compute-bound; removing depth may reduce total FLOPs, but kernel fusion and utilization determine the actual latency change.

For a transformer with hidden dimension d, grouped-query attention with query head count H and KV head count G, head dimension d_h = d/H, the attention projection parameter count (ignoring biases) is approximately:

```text
P_attention = 2 d² + 2 d G d_h
```

This counts the query and output projections of size d-by-d and two KV projections of size d-by-Gd_h. For a gated MLP with intermediate width m, the dominant parameter count is approximately `3 d m`. A non-gated two-matrix MLP uses `2 d m`. A full block removes both terms. Attention-only pruning removes one term while leaving the other. Embedding and output-head parameters may remain untouched, so removing half the blocks need not halve the total parameter count.

The uncompressed KV-cache size for batch B and sequence length n is approximately:

```text
Bytes_KV = 2 B n L_attn G d_h b
```

Here `b` is bytes per cached element; the factor two accounts for keys and values. For a hypothetical 32-attention-layer GQA model with eight KV heads of width 128, an 8192-token context, batch one and FP16 cache, this is 1 GiB. Removing eight attention sublayers reduces the ideal dense-cache footprint to 0.75 GiB. Paged allocation, cache quantization, sliding-window attention, tensor parallelism and reserved capacity change actual allocator measurements. The model implementation must really omit the cache entries to realize the saving.

### Actual measured CPU latency

In the toy experiment, physical depth deletion was benchmarked on CPU with two PyTorch threads, batch one, a 16-token input, four warmup runs and 21 timed forward passes per configuration. The mean of the per-seed median-latency ratios is 1.23× after deleting one block, 1.39× after two, 1.77× after three, 2.57× after four and 4.24× after five. The speedup calculation is paired within each seed. It is a local forward-pass microbenchmark, not generated tokens per second and not an LLM server benchmark.

**[Insert Figure 6: `05_tradeoff.png`]**

*Figure 6. Measured CPU forward-pass speedup against mean held-out perplexity for greedy-selected physical models. Each point represents the number of blocks retained.*

The six-block model contains 52,608 parameters, and the three-block model contains 26,976. This helps explain why inference becomes cheaper, but it does not alone predict the measured timing. Especially with very small matrix multiplications, Python overhead, framework dispatch and CPU cache behavior matter. At production scale, one should separately measure time to first token, inter-token latency, aggregate throughput, peak memory, quality and cost per successful task.

The proper comparison is a quality-constrained resource frontier. A 1.77× speedup at 3.286 perplexity may be unacceptable if the application needs 2.1 or better. A 1.23× speedup at 2.062 may be the better operating point. If recovery is allowed, the frontier moves again; recovery training has its own cost.

## 14. A practical checkpoint-pruning workflow

The companion repository includes an optional `hf_sweep.py` for conventional local Llama or Mistral checkpoints. The core CPU experiment is complete; the real-checkpoint script is syntax checked but has not been run on a pretrained model in this environment. It does not automatically quantize or export a deployment artifact. Its purpose is to provide a clean starting point for measuring actual pretrained checkpoints.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
python lab.py
python figures.py
```

To extend the experiment, download a licensed model separately, prepare independent calibration and test text files, install compatible Transformers dependencies, and use a local model directory:

```bash
pip install transformers sentencepiece
python hf_sweep.py \
  --model /path/to/local-model \
  --calibration cal.txt \
  --test test.txt \
  --counts 0 1 2 \
  --device cpu \
  --strategy ablation
```

Start with a small checkpoint. The optional script loads FP32 weights on CPU and FP16 on CUDA or MPS. Seven billion FP16 parameters alone require roughly 14 GB in decimal units, before caches and runtime overhead. A quantized model may fit in less memory, but it requires a suitable backend and model format. Q4_K_M GGUF, bitsandbytes NF4 and AWQ are distinct quantization approaches and should not be treated as interchangeable command-line settings.

The script performs complete-block deletion in memory and disables KV caching for evaluation. It reports active parameter count, nonoverlapping-window NLL and synchronized forward latency. The original modules are retained for resetting the sweep, so it does not measure actual memory released. It does not claim to measure decoding throughput. For a production candidate, use this workflow instead:

1. Establish baseline metrics on independent calibration, validation and test datasets. Fix model revision, tokenizer, quantization, context limits and prompt format.
2. Pick a pruning unit. Test tail removal, BI screening, random control and actual loss-based deletion at equal budgets. Protect layers when the architecture has special routing or a nonuniform attention pattern.
3. Verify important candidates with a capability suite. Include general knowledge, instruction following, structured output, code, long-context retrieval, reasoning, multilingual tasks, and safety where applicable. Use paired intervals and a declared tolerance for regressions.
4. If recovering, train on data that do not overlap the final test. Track the full training compute and compare to a natively smaller model.
5. Physically export the retained modules with consistent configuration and state-dict indices. Update per-layer attention cache indexing and any other layer-specific metadata. Reload the checkpoint from disk and compare logits with the in-memory pruned model. Verify cached generation, serialization, quantization and long-context behavior independently.
6. Benchmark real inference at the batch sizes, prompt lengths and concurrency of the intended application. Report warmup, hardware, software versions, median and tail latencies, output token counts and peak memory. Include an equal-quality comparison against an unpruned smaller model and a quantized baseline.
7. Choose the least expensive model satisfying the task-specific quality constraints, not the largest possible deletion count. Keep the original checkpoint available for rollback.

This is where depth pruning becomes an engineering discipline rather than a demo. There is no reason to stop at a model that merely runs faster if the application quietly stopped doing what it was designed to do.

## 15. Limitations and open research questions

Our experiments train tiny networks on a synthetic process with one main contextual dependency. Three seeds, 256 test sequences per seed and six layers are not a basis for claims about billions of parameters or natural-language reasoning. The sweep does not contain a live Mistral, WikiText-2, MMLU, CUDA or commercial inference runtime experiment. The optional Hugging Face script is not validated against a real checkpoint here.

The ranking strategies optimize calibration NLL. Other criteria, tasks and distributions may produce a different ordering. The same random baseline uses one permutation per seed, not an exhaustive random-subset distribution. Greedy search uses far more calibration evaluations than cosine scoring, and we have not measured the wall-clock cost of ranking itself. Recovery and native shallow training are not compute-matched. We report means and descriptive variability across seeds rather than formal confidence intervals for every comparison. The timing microbenchmark is short and hardware-dependent. All of these limitations are important precisely because the goal is to produce a reproducible demonstration, not to manufacture an impressive compression claim.

There are several research directions worth investigating. Can depth-pruning criteria be conditioned on the input, as in early-exit networks or dynamically routed layers? Can a model skip redundant computations on simple requests while retaining full depth for reasoning? LayerSkip (Elhoushi et al., 2024) connects early-exit training and self-speculative decoding, suggesting ways that shallow computation and full-depth verification can cooperate. Such methods should not be conflated with permanently deleting weights: a verifier may still need the original computation and full cache.

Can we quantify redundancy across attention heads, MLP features and entire residual blocks jointly? Can a cheaply evaluated surrogate estimate the Pareto frontier without thousands of ablations? Can distillation preserve the ability to improve when additional test-time computation is supplied? Can pruning be performed during pretraining, when the surviving layers still have time to adapt, rather than after all training is complete?

Perhaps most interestingly, can we develop benchmarks that distinguish storing a fact, retrieving it, composing it with another fact and repeatedly transforming a partially solved problem? A model may appear unchanged on one of these dimensions while degrading severely on another. Understanding which transformations contribute to each capability is as much a scientific problem as it is a compression problem.

## 16. Conclusion

When a language model survives the removal of a layer, it is tempting to call the layer useless. That conclusion is too broad. What we have established is that a particular modified network retains a particular measured behavior under a particular evaluation distribution.

The distinction matters. A representation can change very little while encoding a crucial decision. Individually redundant pathways can become jointly essential. Attention can be expendable for some benchmark questions and indispensable for a contextual dependency. Healing can recover a capability without proving that the original computation was unnecessary. And cheaper inference can be offset by lower success rates.

The reproducible experiment in this article is deliberately small, but it illustrates several of these distinctions. Long-chain reasoning and multi-layer interactions are discussed through the published literature and mathematical examples. It also gives us a constructive result: there are ways to measure the trade-off rather than guess it. Start with the architecture. Define the capability. Separate calibration from evaluation. Delete and measure. Compare against a native smaller model. Then decide how much quality you can afford to exchange for speed.

The most important question is not how many layers a transformer has.

**It is how much of its learned computation you can remove before you remove the behavior you actually need.**

---

## References

1. Vaswani, A., et al. (2017). *Attention Is All You Need*. NeurIPS. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762).
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385).
3. Telgarsky, M. (2016). *Benefits of Depth in Neural Networks*. COLT. [PMLR](https://proceedings.mlr.press/v49/telgarsky16.html).
4. Fan, A., Grave, E., & Joulin, A. (2019). *Reducing Transformer Depth on Demand with Structured Dropout*. ICLR 2020. [arXiv:1909.11556](https://arxiv.org/abs/1909.11556).
5. Hinton, G., Vinyals, O., & Dean, J. (2015). *Distilling the Knowledge in a Neural Network*. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531).
6. Frantar, E., & Alistarh, D. (2023). *SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot*. ICML. [arXiv:2301.00774](https://arxiv.org/abs/2301.00774).
7. Ashkboos, S., Croci, M. L., do Nascimento, M. G., Hoefler, T., & Hensman, J. (2024). *SliceGPT: Compress Large Language Models by Deleting Rows and Columns*. ICLR. [arXiv:2401.15024](https://arxiv.org/abs/2401.15024).
8. Men, X., et al. (2024; published 2025). *ShortGPT: Layers in Large Language Models are More Redundant Than You Expect*. Findings of ACL 2025. [ACL Anthology](https://aclanthology.org/2025.findings-acl.1035/) · [Preprint](https://arxiv.org/abs/2403.03853).
9. Gromov, A., Tirumala, K., Shapourian, H., Glorioso, P., & Roberts, D. A. (2024; published 2025). *The Unreasonable Ineffectiveness of the Deeper Layers*. ICLR 2025. [arXiv:2403.17887](https://arxiv.org/abs/2403.17887).
10. Kim, B.-K., et al. (2024). *Shortened LLaMA: Depth Pruning for Large Language Models with Comparison of Retraining Methods*. [arXiv:2402.02834](https://arxiv.org/abs/2402.02834).
11. Siddiqui, S. A., Dong, X., Heinrich, G., Breuel, T., Kautz, J., Krueger, D., & Molchanov, P. (2024). *A Deeper Look at Depth Pruning of LLMs*. ICML TF2M Workshop. [arXiv:2407.16286](https://arxiv.org/abs/2407.16286) · [Official implementation](https://github.com/shoaibahmed/llm_depth_pruning).
12. Sreenivas, S. T., et al. (2024). *LLM Pruning and Distillation in Practice: The Minitron Approach*. [arXiv:2408.11796](https://arxiv.org/abs/2408.11796).
13. Elhoushi, M., et al. (2024). *LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding*. [arXiv:2404.16710](https://arxiv.org/abs/2404.16710).
14. Saikumar, D., & Varghese, B. (2025). *Data-Free Pruning of Self-Attention Layers in LLMs* (Gate-Norm). [arXiv:2512.20636](https://arxiv.org/abs/2512.20636).
15. Hinostroza, C., et al. (2026). *Rethinking Layer Relevance in Large Language Models Beyond Cosine Similarity*. ICLR 2026. [arXiv:2605.14075](https://arxiv.org/abs/2605.14075).
16. Basu, A., Basu, K., & Deb, K. (2026). *Structural Sensitivity in Compressed Transformers: Relative Error Propagation and Layer Removal*. [arXiv:2603.20991](https://arxiv.org/abs/2603.20991).
17. *Reassessing Layer Pruning in LLMs: New Insights and Methods* (2026). ICLR 2026. [Conference proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/40624bef9a7d22c0c780dfe9291f5843-Abstract-Conference.html).
18. *Pruning as a Cooperative Game: Surrogate-Assisted Layer Contribution Estimation for Large Language Models* (2026). ICLR 2026. [arXiv:2602.07804](https://arxiv.org/abs/2602.07804).
19. Wang, K., et al. (2025/2026). *When Fewer Layers Break More Chains: Layer Pruning Harms Test-Time Scaling in LLMs*. COLM 2026. [arXiv:2510.22228](https://arxiv.org/abs/2510.22228).

## Research integrity and reproducibility

The Mistral, LLaMA, Gate-Norm and reasoning-model results are attributed to their respective published or preprint studies, not to the companion lab. The 2026 research discussion uses primary publication records and selected full-text HTML sections, rather than claiming a complete independent replication. The source draft's firsthand 7B deletion anecdote, universal safe pruning threshold, unverified geometric-profiling and mid-training numerical claims have been omitted. The original toy experiment, all three training seeds, recovery training, native shallow baselines and CPU forward timing measurements were actually executed. Seven unit tests passed. All six figures are generated from the recorded experimental data. No real checkpoint sweep or GPU throughput measurement was performed. Use the included code and raw JSON to reproduce the findings and explore their limits.
