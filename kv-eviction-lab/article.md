# Your LLM Can Keep Only 128 Tokens. Which Ones Should It Forget?

*Why an LLM sometimes needs to remember the beginning of a conversation, even when those tokens contain no useful information, and what a reproducible 2,048-to-128-token attention experiment teaches us about StreamingLLM, H₂O and SnapKV. With memory calculations for Qwen2.5-7B.*

Imagine building a local coding assistant that has been following your work for the past hour.

Early in the session, you mentioned that the production database must be read-only. Much later, you asked the assistant to optimize a query. Between those two messages, the conversation accumulated thousands of tokens.

Now imagine that your inference engine has run out of room for its key-value (KV) cache. It needs to discard some of the old state before it can generate another token.

The obvious answer is to keep the most recent part of the conversation. That is probably where the information relevant to the next response lives.

But what if the most important information was at the beginning?

There is a second, less intuitive problem. Some tokens can be important to the mathematical behavior of attention even when they carry little information relevant to the current task. Discarding them changes how the model distributes attention among everything else.

I built two small NumPy experiments to separate these problems. Both start with 2,048 synthetic token positions and allow the compressed cache to retain only 128. In the first, keeping only recent tokens produces a mean relative attention-output error of 541.26%. Reserving four positions for deliberately constructed attention sinks reduces it to 0.091%. In the second, a policy that remembers previously accessed historical tokens retrieves 100% of repeated targets, but only 0.21% of previously unseen historical targets.

These are deliberately constructed single-head experiments, not language-model accuracy benchmarks. They expose something we need to understand before implementing aggressive KV cache compression.

**Forgetting is not just a memory-management problem. It is a decision about which future computations your model will still be able to perform.**

[Insert hero GIF here.]

## Table of contents

1. Why a running language model keeps growing
2. The arithmetic of a fixed-size cache
3. What actually changes when we delete a key
4. Attention sinks and StreamingLLM
5. Experiment 1: Four tokens change everything
6. H₂O and SnapKV: Remembering selectively
7. Experiment 2: The limits of predicting relevance
8. Implementing the policies in NumPy
9. Why this is harder inside a real transformer
10. Designing a practical memory policy
11. Running the companion lab
12. Conclusion and references

## 1. Why a running language model keeps growing

A transformer does not need to recompute every earlier token's keys and values when generating each new token. Causal attention ensures that an earlier token's representation in an ordinary autoregressive transformer does not depend on later tokens. We can calculate its key and value once and reuse them.

This is the KV cache.

The distinction between keys and values is important. Keys determine how strongly a query selects a position. Values determine what information is contributed after a position has been selected. The cache stores both for every relevant attention layer.

Suppose the model has processed 10,000 tokens. At its next decoding step, a new query is computed. It interacts with all the historical keys allowed by the attention mask, including potentially every previous token, and the resulting probabilities are used to combine their corresponding values (Vaswani et al., 2017).

After another token is generated, the cache grows again.

You can fit a quantized model into your laptop and still run out of memory during long conversations. The parameter memory is approximately constant for a fixed model, but the logical KV payload grows with the context and concurrent requests.

There are several ways to address that pressure:

- **Paging:** organize the same logical cache into blocks and manage physical allocations more efficiently (Kwon et al., 2023).
- **Quantization:** spend fewer bits representing each scalar, while retaining the same positions (Liu et al., 2024).
- **Offloading:** move some of the state to a less expensive memory tier, with associated transfer and latency costs.
- **Eviction:** stop retaining certain positions for future attention, unless they are restored or recomputed.

The first two are subjects of my previous experiments. Today we are changing the set of positions that attention can access.

This is materially different from releasing the cached prefix of a completed request from a server's prefix-cache pool. Here, we are removing positions from a still-active sequence. If we remove the wrong positions, we may change what that sequence can predict.

## 2. The arithmetic of a fixed-size cache

Consider Qwen2.5-7B, using the published [model configuration](https://huggingface.co/Qwen/Qwen2.5-7B/blob/main/config.json): 28 transformer layers, 28 query heads, four key-value heads, and a head dimension of 128. This is grouped-query attention: multiple query heads share each KV head.

For a dense cache of ordinary keys and values in FP16 or BF16, the payload calculation is:

```text
bytes per token = 2 × layers × KV heads × head dimension × bytes per element

                = 2 × 28 × 4 × 128 × 2
                = 57,344 bytes
                = 56 KiB
```

The leading two accounts for storing both keys and values. Notice that we use the number of KV heads, not the number of query heads.

For a single sequence, this gives us:

- 2,048 token positions: 112 MiB.
- 128 token positions: 7 MiB.
- 32,768 token positions: 1.75 GiB.

These numbers describe the ideal tensor payload. They do not include model weights, activation buffers, allocation overhead, padding, or runtime metadata. They also assume the stated uniform dense caching scheme; they are not measurements of a particular inference engine.

If all 28 layers retained just 128 of the original 2,048 positions, the logical KV payload in this example would be reduced by a factor of 16. The selected values would still use the original precision.

The evidence in this article comes from a separate, much smaller synthetic head, not from running Qwen2.5-7B in this configuration. The model calculation shows why the policy is worth studying.

Now suppose all we have room for is 128 positions. Which positions should they be?

One way to answer is to ask what happens to attention when positions are removed.

## 3. What actually changes when we delete a key?

For a single query vector q, the attention operation computes a score for every key kᵢ. Ignoring masks for a moment, the familiar equations are:

```text
sᵢ = q · kᵢ / sqrt(d)

pᵢ = exp(sᵢ) / sumⱼ exp(sⱼ)

y = sumᵢ pᵢ vᵢ
```

Here d is the head dimension. The probabilities sum to one over the available positions.

Suppose we select a subset S of the cache and leave all retained keys, values and query unchanged. The new attention distribution is not just the old distribution with some entries set to zero. Softmax is calculated again over S.

For every retained position:

```text
p'ᵢ = pᵢ / sumⱼ∈S pⱼ
```

Let r be the total original probability assigned to retained positions. Then all the retained probabilities are multiplied by 1/r.

The original output consisted of both retained and discarded contributions:

```text
y = sumᵢ∈S pᵢ vᵢ + sumᵢ∉S pᵢ vᵢ

y' = (sumᵢ∈S pᵢ vᵢ) / r
```

Deleting a token can therefore alter attention in two ways. Its value contribution disappears, and the probabilities assigned to the remaining values are renormalized.

Imagine attention assigned 80% of its probability to an early token whose value vector was zero. The surviving tokens collectively owned the remaining 20%. Removing that early token would make their contributions five times larger, despite the removed value contributing nothing directly.

This is a simplified mathematical example, but it gets at a genuine observation in research: certain positions can behave like places where attention deposits probability mass. The consequences of removing them can be considerably larger than their semantic significance would suggest.

The retained mass r alone cannot completely predict output error: the norms and directions of removed and retained value vectors also matter. Additionally, in a multi-layer transformer, changing prior layers can change subsequent queries themselves. Our equation is exact only for fixed q, k and v in the comparison.

## 4. Attention sinks and StreamingLLM

Xiao et al. (2023) studied what happened when transformer language models were asked to process streams extending beyond the practical length of their full cache. A natural baseline was window attention: retain the most recent tokens and discard older ones.

Their findings made the naive approach surprisingly fragile.

They observed that initial tokens in several pretrained language models could attract unusually high attention, including when those tokens did not carry important semantic information for the prediction. They described these positions as *attention sinks*.

One intuition is that softmax requires attention to distribute a fixed total mass. When a head has little useful information to extract from a context, it may place much of that mass on consistent, relatively uninformative positions. Through training, the earliest positions can become particularly convenient for this behavior.

If the engine removes those initial positions while keeping the recent window, the trained model suddenly encounters a different attention distribution.

StreamingLLM retains a small set of beginning positions alongside a bounded recent window. It can process very long continuous streams without letting the KV cache grow linearly with everything it has consumed.

This is not the same as remembering an arbitrarily long document. A model can process a stream millions of tokens long while being unable to directly attend to a particular sentence that was evicted a long time ago. The length of the stream processed and the size of the directly accessible attention history are two different properties.

It is also not a universal claim that exactly four starting tokens are ideal for every model. The appropriate configuration depends on the model and the implementation.

That is why the first experiment aims to reproduce the normalization mechanism rather than reproduce StreamingLLM's pretrained-model results.

## 5. Experiment 1: Four tokens change everything

I constructed a synthetic attention head with the following settings:

- 2,048 key-value positions.
- 64-dimensional vectors.
- 128 retained positions in each compressed policy.
- 32 independent queries per seed.
- Ten pseudorandom seeds, from 42 through 51.

The first four keys are constructed to produce large logits across queries. Most older positions produce small logits, and the last 124 positions have intermediate logits. The values at the first four positions are zero by construction. This creates a controlled head in which the initial positions attract a large share of attention even though their values contribute nothing directly.

This is not a claim that the first four value vectors of Qwen or any other real model are literally zero. It is an intentionally isolated example of the renormalization mechanism.

I compare three different ways of caching these positions:

- Full attention: keep all 2,048 positions.
- Recent only: keep the latest 128.
- Sink plus recent: keep the first four and the latest 124.

All configurations calculate attention using the same underlying queries and the same numerical precision. Nothing about the retained values is quantized or retrained.

Here is the core calculation:

```python
def softmax(x):
    shifted = x - x.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def attention(q, k, v):
    scores = q @ k.T / np.sqrt(k.shape[1])
    return softmax(scores) @ v


full_output = attention(q, k, v)
recent = np.arange(len(k) - 128, len(k))
with_sinks = np.r_[np.arange(4),
                   np.arange(len(k) - 124, len(k))]

recent_output = attention(q, k[recent], v[recent])
sink_output = attention(q, k[with_sinks], v[with_sinks])
```

We measure the relative L2 error of the output array against full attention. For each seed, we divide the L2 norm of the output difference across all queries and dimensions by the L2 norm of the full output. Then we average the seed-level ratios.

The results:

- Full cache: **0% error**; 100% of original attention mass retained.
- Recent only: **541.26% error**; 15.34% of original attention mass retained.
- Sink plus recent: **0.091% error**; 99.92% of original attention mass retained.

The four initial positions received an average of 84.58% of the original attention mass in this constructed workload.

Yes, a relative error can exceed 100%. It is a ratio of vector norms, not a classification error rate. In this experiment, discarding the sinks dramatically increases the contribution of the surviving values. The output moves much further away than the magnitude of the original output.

Keeping those four positions restores almost the entire original probability mass. Both compressed policies consume exactly 128 position slots, yet they behave very differently.

The absolute numbers are specific to the chosen synthetic logits and values; we designed the experiment to make the mechanism visible. We should not expect errors of this magnitude in every pretrained transformer, or even in a different synthetic distribution.

The useful result is the distinction between **keeping semantically important values** and **preserving the probability allocation that a trained attention head expects**.

Now consider a different problem: retrieving information that was actually contained in the old values.

## 6. H₂O and SnapKV: Remembering selectively

We cannot keep only the first few and latest few positions when important evidence is scattered across a long prompt.

For example, if I give an agent an API specification and later ask it to implement a function mentioned on page three, the necessary historical detail may have little to do with the first four tokens. A streaming window will not intentionally protect that detail.

Zhang et al. (2023) explored a different approach in H₂O, or Heavy-Hitter Oracle. Their proposal is motivated by the observation that a relatively small number of historical tokens can attract a large share of attention in large language models. A dynamic eviction policy retains recent tokens alongside frequently important historical positions, using information accumulated during generation.

There is a meaningful tradeoff here. Recency is a cheap heuristic requiring very little knowledge about a workload. Attention-based importance is more adaptive, but its usefulness depends on whether past attention predicts future attention.

Li et al. (2024) explore a related idea with SnapKV. Instead of treating all historical positions equally when compressing a long prompt, their method uses an observation window near the prompt's end to identify which earlier positions are important for generation. Selection is performed per attention head, with clustering of important positions to retain nearby information.

The question at the end of a long prompt often provides valuable evidence about what the model will need next. A document question about one company's financial results might place attention on its revenue section rather than the hundreds of paragraphs describing unrelated topics.

That makes selective retention attractive for question answering and other tasks with a reasonably stable objective.

It also suggests the right way to test a simple selection policy. We need one workload where observations predict future queries and another where they do not. Testing only the first one would hide the most important limitation.

## 7. Experiment 2: The limits of predicting relevance

In the second experiment, I create 2,048 normalized random key vectors. A query is generated by selecting a target key, adding a small independent noise vector and normalizing. We can then measure which original position receives the highest attention score.

It's a synthetic associative lookup task, not language generation. A successful lookup means the attention mechanism chose the intended position, not that an LLM produced a correct textual answer.

I create three classes of evaluation queries:

1. **Recurrent historical:** target one of 48 old positions that were queried during a separate observation phase.
2. **Unseen historical:** target old positions that never appeared in the observation phase.
3. **Recent:** target one of the final 64 positions.

The selector observes two independently perturbed queries for each of the 48 recurrent targets. It calculates cumulative attention probability for old positions and retains the top 64, plus the latest 64 positions. The retained indices are frozen before evaluation.

Evaluation query vectors are independently sampled. Recurrent evaluation queries deliberately share target identities with observation queries. Unseen historical evaluation targets instead come from a disjoint pool of old positions. This distinction is the central experimental variable.

For comparison, I use four compressed strategies and the full cache:

- Recent only: last 128 positions.
- Sink plus recent: first four and last 124.
- Uniform plus recent: 64 evenly spaced historical positions and last 64.
- Observation plus recent: highest scoring 64 historical positions and last 64.

There are 96 queries per category per seed, giving 960 evaluated queries in each category across ten seeds. In the results below, a successful top-1 retrieval means the original index of the highest-scoring retained key matches the intended target.

**Recurrent historical targets:**

- Full: 100%.
- Recent: 0%.
- Sink plus recent: 0%.
- Uniform plus recent: 2.71%.
- Observation plus recent: 100%.

**Previously unseen historical targets:**

- Full: 100%.
- Recent: 0%.
- Sink plus recent: 0%.
- Uniform plus recent: 3.13%.
- Observation plus recent: 0.21%.

**Recent targets:** all five policies achieve 100%.

Target retention and top-1 retrieval happened to agree for every evaluated policy in this run. The full-cache baseline had 100% retrieval because the target is deliberately constructed to have a strong matching score.

The contrast between the two categories matters more than the perfect recurrent result.

By spending half the memory on positions that had previously attracted attention, the observation policy retained the 48 recurrent historical positions. It consequently resolved every recurrent lookup. But when the workload changed to targets that had never appeared in the observation phase, that same policy performed worse than uniform sampling.

Selective retention is useful when the selection signal predicts future demand. It does not create information about a future query that has not yet taken place.

## 8. Implementing the policies in NumPy

The companion lab includes the complete experiment, seven tests, CSV summaries and raw per-seed outputs. The approach is deliberately compact enough to read in one sitting.

First, we calculate scores from a collection of observation queries:

```python
logits = observations @ keys.T / np.sqrt(keys.shape[1])
probabilities = softmax(logits)

importance = probabilities.sum(axis=0)
```

The cumulative probability is simply a heuristic score. It is not a proof of semantic importance. A token could receive attention because it is a sink, because it is genuinely useful, or for another head-specific reason.

Next, we protect the latest 64 positions and rank only the positions preceding that recent window:

```python
budget = 128
recent_count = budget // 2
history_count = budget - recent_count

history_end = len(keys) - recent_count

history = np.argsort(
    -importance[:history_end],
    kind="stable"
)[:history_count]

recent = np.arange(history_end, len(keys))

retained = np.sort(np.concatenate([history, recent]))
assert len(retained) == budget
```

Sorting the final indices restores their order in the original sequence. By itself, however, sorting does not solve the positional-encoding problems encountered when implementing the method inside an actual transformer.

Finally, the evaluation uses entirely separate query vectors and records both whether the requested index is still in the cache and whether that index actually wins the attention lookup:

```python
target_retained = np.isin(targets, retained)

compressed_scores = queries @ keys[retained].T
prediction = retained[compressed_scores.argmax(axis=-1)]

top1_correct = prediction == targets
```

This separation of retention from retrieval is important. A real system could preserve an earlier token yet fail to use it for the correct answer. A token being available is a necessary condition for directly attending to its value, but it is not sufficient for reasoning correctly.

The lab is inspired by work such as H₂O and SnapKV, but it implements neither paper in full. It does not simulate online generation, attention-dependent representation changes, clustered selection, or efficient GPU kernels. Instead, it holds the full synthetic snapshot during selection and explicitly compares predictions after static selection.

That means it evaluates what is retained, not whether the algorithm saves actual process memory or improves latency. We would need a genuine bounded-memory implementation to measure those things.

## 9. Why this is harder inside a real transformer

At first glance, implementing eviction on GPU might appear as simple as choosing a subset of tensor rows. But that is only the beginning.

**Attention is different across heads and layers.** One head might specialize in local relationships, another might attend farther back, and another could be strongly influenced by initial positions. You may need different selection policies for different layers or heads. In grouped-query attention, several query heads share a KV head, so independently selecting a different KV cache for every query head could lose much of the original memory-sharing advantage.

**Position still matters.** In a model with rotary positional embeddings (RoPE), cached keys incorporate positional information (Su et al., 2024). When removing positions, the physical cache index and the original logical token position need not coincide. Treating compressed indices as new absolute positions without a compatible positional strategy can change the meaning of the attention scores. Streaming approaches must manage positional information deliberately.

**Past attention is not free to collect.** Modern attention implementations such as FlashAttention avoid materializing the entire attention matrix in high-bandwidth memory (Dao et al., 2022). A naive importance selector that requests every attention weight from every layer could undo a significant part of the memory and performance benefits. Efficient selection needs appropriate kernels, estimators, or observation stages.

**Eviction affects later queries.** In our first experiment, the queries remain fixed. In a full model, deleting positions changes attention outputs, subsequent hidden states, later keys and queries, and potentially the generated text itself. The effect can compound throughout autoregressive decoding. A real benchmark must examine end-to-end prediction behavior.

**Not all sliding windows are compression.** Some architectures are designed and trained with sliding-window attention, or combine sliding-window and full-attention layers. Their native caches should follow the model architecture. Arbitrarily shrinking the cache of an otherwise full-attention model is a different operation.

The [Hugging Face cache documentation](https://huggingface.co/docs/transformers/kv_cache) distinguishes cache implementations and model-native sliding-window behavior. It is a useful starting point before changing the underlying runtime.

The companion lab also contains an optional attention-inspection script for Qwen2.5-0.5B. It extracts the last-query attention distribution for each layer and measures the probability assigned to the first four and last 64 positions. This is an exploratory diagnostic, not an eviction test or a replication of either paper. I have syntax-checked that script but have not executed the model inspection.

## 10. Designing a practical memory policy

Imagine we are now designing the coding assistant from the opening example.

There are several different kinds of information we might want it to preserve:

- The structural beginning of the sequence, when the specific model benefits from retaining sink positions.
- The latest messages, which usually contain the current instructions and immediate task.
- Relevant historical evidence, such as code definitions or earlier requirements.
- Critical instructions that must outlive a temporary context change.

Those categories are not necessarily disjoint. Some important instructions may be at the beginning; others may appear in later conversation turns. A generic attention heuristic cannot reliably understand their operational importance.

A possible experimental policy would reserve some budget for beginning positions, some for recent context, and some for adaptively selected historical positions. The allocation should depend on the model and task, rather than be copied from this synthetic setup. This is a design hypothesis, not a validated recommendation for production.

For critical facts, an external source of truth is better than assuming the model's live cache will preserve them. Store structured constraints, project settings, current task state and document references in a recoverable form. Reintroduce relevant information when needed, and enforce safety or permission requirements outside the language model itself.

That external memory is not the same thing as the KV cache. Summarizing or retrieving text changes the input the model sees, while retaining a KV entry preserves a previously computed intermediate state. Recomputing missing state may be possible if the original input and required dependencies remain available, but it carries a cost and may be sensitive to how the sequence has changed.

Likewise, if your primary bottleneck is physical allocation rather than logical cache size, paging may be a better first optimization. If precision reduction provides acceptable numerical behavior, quantization can preserve more positions at the same budget. If the missing history is expensive to recompute but frequently needed, offloading might be preferable. There is no reason to discard information merely because the allocator is inefficient.

For a meaningful experiment on your inference server, keep the model, prompts, decoding parameters and hardware fixed. Measure memory, prefill latency, decode throughput, per-request latency, and task quality. Include long-context tasks with important evidence at varying distances, repeated requests and abrupt topic changes. Do not rely exclusively on aggregate throughput or perplexity.

The central lesson of our second experiment is that a policy evaluated only on stable topics could appear excellent while failing as soon as a user asks something unexpected.

## 11. Running the companion lab

The lab requires Python and NumPy, not model weights or a GPU. It can run on a standard laptop, including Apple Silicon or an RTX 3060 system, because the primary calculation uses CPU arrays.

Download the companion ZIP, extract it, and run these commands from the lab directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python lab.py
python -m unittest discover -v
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead.

The default run reproduces the experiment with all ten seeds. The `results/` directory contains a JSON record of the settings, environment and seed-level data, as well as separate CSVs for the sink and lookup experiments.

Try changing the budget while leaving the context length fixed:

```bash
python lab.py --budget 64 --out results_budget64
python lab.py --budget 256 --out results_budget256
```

The generator adjusts both recent allocations and the synthetic experiment design with the budget, including the constructed recent-logit region and recurrent pool size. These commands are explorations of the corresponding settings, not a controlled benchmark holding the entire workload constant across budgets. To do a strict budget-only sweep, generate a single fixed workload once and evaluate all budgets on that same set of queries and keys.

The included tests verify the position budgets, stable softmax, mathematical renormalization identity, sink retention and recurrent lookup behavior.

For a follow-up project, I would implement a genuine eviction policy on a small pretrained model such as Qwen2.5-0.5B, compare always-retained versus evicted historical spans, and measure exact-match retrieval and next-token divergence at matched cache budgets. A layer-aware policy would be a natural extension. Crucially, the follow-up should validate the handling of masks, original token positions and incremental generation against the uncompressed baseline.

## 12. Conclusion

We often describe the KV cache as a memory optimization. It saves redundant computation, and if we compress it, it saves storage.

But once we start discarding entries from a running conversation, the optimization becomes something else. We are deciding which parts of the computation we are willing to approximate.

StreamingLLM reminds us that a position may matter because of how attention is normalized, not because of the semantic information it carries. H₂O and SnapKV suggest that some historical positions are more useful than others and that patterns of attention can guide retention.

Our first experiment shows a case in which a handful of initial positions are essential for preserving the numerical behavior of attention. The second shows how historical selection can work remarkably well when future requests repeat the past and fail when that assumption breaks.

The different policies all operated under the same 128-position constraint. Their performance depended on what we expected the cache to do.

The next time you see a claim about an LLM processing an unlimited stream, ask one additional question.

How much of that stream can it still directly attend to?

## References

- Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* NeurIPS. [Paper](https://arxiv.org/abs/2205.14135).
- Kwon, W., et al. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP. [Paper](https://arxiv.org/abs/2309.06180).
- Li, Y., Huang, Y., Yang, B., Venkitesh, B., Locatelli, A., Ye, H., Cai, T., Lewis, P., & Chen, D. (2024). *SnapKV: LLM Knows What You are Looking for Before Generation.* [Paper](https://arxiv.org/abs/2404.14469).
- Liu, Z., et al. (2024). *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache.* ICML. [Paper](https://arxiv.org/abs/2402.02750).
- Su, J., et al. (2024). *RoFormer: Enhanced Transformer with Rotary Position Embedding.* Neurocomputing. [Paper](https://arxiv.org/abs/2104.09864).
- Vaswani, A., et al. (2017). *Attention Is All You Need.* NeurIPS. [Paper](https://arxiv.org/abs/1706.03762).
- Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2023). *Efficient Streaming Language Models with Attention Sinks.* Preprint; published at ICLR 2024. [Paper](https://arxiv.org/abs/2309.17453).
- Zhang, Z., et al. (2023). *H₂O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models.* NeurIPS. [Paper](https://arxiv.org/abs/2306.14048).
- Qwen Team. (2024). *Qwen2.5-7B.* [Configuration](https://huggingface.co/Qwen/Qwen2.5-7B/blob/main/config.json); [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B).
- Hugging Face. *Transformers: Cache strategies.* [Documentation](https://huggingface.co/docs/transformers/kv_cache).
