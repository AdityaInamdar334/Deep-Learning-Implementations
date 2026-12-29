# Your LLM Remembers the Conversation. So Why Does It Keep Getting Slower?

*A deep dive into the KV cache, using Qwen2.5-0.5B to calculate memory costs and a reproducible NumPy experiment to investigate long-context decoding. Run it on your laptop, then test the actual model on CUDA or Apple Silicon.*

Imagine running a language model locally and asking it a question about a small Python script. The words appear almost immediately. Later, in that same conversation, you paste an entire stack trace, several files, and dozens of previous messages. You ask another short question. The model has not gained a single parameter. You are using the same hardware. Yet the response may take longer to arrive, and its tokens may stream more slowly.

There is something strange about this. Modern language models keep a key-value cache precisely so they do not have to recompute everything they have already seen. If the model has already processed your conversation, why does its length still matter?

Because **saving the result of a computation is not the same thing as making that result free to access.**

Take Qwen2.5-0.5B, a model with approximately 490 million parameters. At 32,768 tokens, its uncompressed 16-bit key-value cache alone contains 384 MiB of tensor data for a single sequence. That is independent of the memory needed for its weights.

In a small experiment accompanying this article, I also isolate the attention operation itself. With inputs held constant in shape except for context length, a single CPU attention query went from a median 17.02 microseconds at 256 tokens to 711.65 microseconds at 32,768 tokens. That is approximately 42 times longer. It is a synthetic CPU microbenchmark, not a measurement of Qwen's end-to-end generation performance, but it exposes the mechanism we want to understand.

The difference lies in how much of the model's memory must be accessed each time it produces a new token.

[Insert hero GIF here, below the opening.]

## Table of contents

1. Two phases of LLM inference
2. What exactly is stored in the KV cache?
3. Deriving the memory cost of Qwen2.5-0.5B
4. Why the cache does not make decoding constant-time
5. Building cached attention from scratch
6. A controlled experiment on context length
7. Why modern attention architectures reduce KV memory
8. Four ways to make a long-context model faster
9. Measuring your own model
10. Practical engineering decisions and limitations
11. Conclusion and references

## 1. Two phases of LLM inference

It helps to stop thinking of inference as one operation. An autoregressive language model usually performs two different kinds of work.

**Prefill** processes the prompt. All prompt tokens are available at once, so many of their transformations can be computed in parallel. The model constructs an internal representation of the prefix, produces the logits needed for the first generated token, and builds the initial cache.

**Decode** repeatedly takes the latest generated token, processes it through the network, and predicts another token. The next token cannot be known until the current prediction is available.

That distinction matters to a hardware engineer. A prefill operation can multiply matrices with many input rows; a single-request decoding step has just one new row. The latter may reuse very little of its model weights before another forward pass is needed.

There are two different latency metrics as a result:

- Time to first token (TTFT) measures the delay before generation begins, including such things as scheduling and prompt processing.
- Time per output token (TPOT), or inter-token latency, describes the cadence of generation afterward. Real services may measure these somewhat differently; document your definition.

A longer prompt can increase both, but for different reasons. Prefill needs to process additional input positions. During subsequent decoding, each new token needs to attend to a growing set of past positions.

The Transformer (Vaswani et al., 2017) gives us the mathematical machinery to understand this distinction.

## 2. What exactly is stored in the KV cache?

Consider one attention head. Its input is a matrix X containing token representations. Three learned projection matrices transform those representations:

```text
Q = X Wq       # query
K = X Wk       # key
V = X Wv       # value
```

A query represents what a token is looking for. A key represents information that can be matched against a query. A value supplies the information to aggregate once the matching weights have been computed. These are learned vectors, not literal words or stored passages of a conversation.

The standard attention computation is:

```text
scores = Q Kᵀ / sqrt(d)
weights = softmax(scores + causal_mask)
output = weights V
```

Here d is the head dimension. In causal self-attention, a token cannot use information from positions that have not occurred yet.

Now suppose the model has already processed positions 1 through t−1. When it receives token t, the representations of the earlier positions in an ordinary deterministic causal Transformer do not change simply because a future token exists. New tokens cannot travel backward through the causal mask and revise those earlier representations.

That allows the model to store their projected K and V vectors in every attention layer and reuse them on the next pass (Hugging Face, n.d.-a).

The new operation becomes:

```text
K_cache = append(K_cache, k_t)
V_cache = append(V_cache, v_t)

y_t = softmax(q_t K_cacheᵀ / sqrt(d)) V_cache
```

In practice, the data structure might be a growing tensor, a preallocated buffer, or a pool of memory blocks. The mathematical operation is the same for ordinary full causal attention. Only the latest query is needed to produce the newest attention output; we do not need a persistent cache of old queries.

Importantly, each layer maintains its own keys and values. Keys computed in layer 1 are not interchangeable with keys computed in layer 24. The cache is therefore a collection of tensor buffers across the decoder stack.

A typical layout is batch × KV heads × tokens × head dimension, although real kernels use different strides, layouts and block arrangements.

## 3. Deriving the memory cost of Qwen2.5-0.5B

Suppose a model has:

- B simultaneously stored sequences, all of length T for simplicity.
- L attention layers using full-context KV storage.
- Hkv key-value heads per layer.
- d elements in each head.
- s bytes per cached element.

Both K and V must be stored. Therefore the logical tensor payload is:

```text
KV cache bytes = 2 × B × L × T × Hkv × d × s
```

The factor of two is essential: we store both keys and values.

We can apply the formula to a real model instead of an imaginary architecture. According to the official Qwen2.5-0.5B configuration and model card (Qwen Team, 2024), the base model has 24 layers, a hidden dimension of 896, 14 query heads, two key-value heads and a maximum configured context of 32,768 tokens.

The head dimension is 896 / 14 = 64.

Assume a single sequence and uncompressed FP16 or BF16 KV storage, with two bytes per element.

```python
def cache_bytes(tokens, batch=1):
    layers = 24
    kv_heads = 2
    head_dim = 64
    element_bytes = 2

    return (
        2 * batch * layers * tokens
        * kv_heads * head_dim * element_bytes
    )

print(cache_bytes(32768) / 2**20)
# 384.0 MiB
```

The cache grows by 12,288 bytes, or 12 KiB, per additional token:

- 1,024 tokens: 12 MiB.
- 4,096 tokens: 48 MiB.
- 8,192 tokens: 96 MiB.
- 16,384 tokens: 192 MiB.
- 32,768 tokens: 384 MiB.

Four independent 32,768-token sequences require 1.5 GiB of logical KV payload if there is no sharing. The calculation is about stored context at the configured limit; you cannot start generating beyond that limit without managing the context or using a model/runtime configured for a longer one.

This is not a VRAM forecast by itself. Allocator overhead, padding, temporary workspaces, weights, logits, metadata, and how the runtime reserves memory all affect actual consumption.

There is an important consequence for people running quantized models locally. Reducing the memory occupied by the model's weights does not automatically reduce a separate, 16-bit KV cache. A model that fits comfortably at a short context can still become memory-constrained as the number of stored tokens or active requests increases.

## 4. Why the cache does not make decoding constant-time

Let us focus on a single head and the current query q. It has d components. The cached keys form a T × d matrix.

Computing the attention scores requires T dot products, each over d elements. The weighted aggregation reads the corresponding values. Ignoring the softmax and smaller operations, the approximate arithmetic work is:

```text
Query-key products:  2 × T × d FLOPs
Weighted values:     2 × T × d FLOPs
Total:               4 × T × d FLOPs
```

Here a multiply-add counts as two floating-point operations. The work of this attention operation is linear in T. By contrast, recomputing a dense attention matrix for all T query positions would involve T² query-key dot products.

The cache trades recomputation for memory, but it does not eliminate the need to retrieve past keys and values.

For a simple single-head, single-query, 16-bit example, reading K and V once would involve approximately 4Td bytes of logical input data. The idealized arithmetic intensity of those two matrix-vector operations is therefore approximately one FLOP per byte. This excludes scores, queries, outputs, softmax, cache effects and additional reads or writes.

That is a very different workload from a large, well-tiled matrix multiplication. On a bandwidth-limited system, moving these tensors can become more important than the nominal FLOP count.

There is another useful way to see the problem. Let P be the prompt length and N the number of one-token decode steps. For ordinary full-context attention, post-append lengths run from P+1 through P+N. The total count of visited key positions per query head is:

```text
(P + 1) + (P + 2) + ... + (P + N)
= N × P + N × (N + 1) / 2
```

Each individual step is linear in the context, but the attention work across a growing generated sequence has a quadratic term in N. The formula is a count of positions, not a complete end-to-end compute or memory model.

Batched inference complicates matters. Model weights can be reused across the requests in a batch, while private KV data grows with the number of sequences. The balance between reading weights, reading cached state, doing arithmetic, and launching kernels can change dramatically with batch size and context length.

## 5. Building cached attention from scratch

Before testing a pretrained model, we can establish whether caching changes the mathematical result of attention.

The companion lab constructs 64 synthetic token representations with dimension 32 and three fixed random projection matrices. The experiment has two paths:

1. For every prefix, project all its tokens and calculate a dense causal attention matrix. Take the final row.
2. Project only the newly inserted token, write its key and value into preallocated arrays, and calculate attention with its query against the available cache.

The essential cached path is small:

```python
# x is a sequence of embeddings; wq, wk, wv are fixed
# NumPy projection matrices.
keys = np.empty_like(x)
values = np.empty_like(x)

for t in range(1, len(x) + 1):
    h = x[t - 1]

    keys[t - 1] = h @ wk
    values[t - 1] = h @ wv
    q = h @ wq

    scores = q @ keys[:t].T / np.sqrt(keys.shape[-1])
    scores -= scores.max()  # stable softmax
    probs = np.exp(scores)
    probs /= probs.sum()

    output = probs @ values[:t]
```

The reference implementation explicitly computes a full causal attention matrix. The lab then compares the final output at every prefix length.

In the actual run (seed 42, float64), the maximum absolute difference across all positions and output components was 8.88 × 10⁻¹⁶.

That is consistent with floating-point numerical error, not a meaningful difference in this experiment.

We also counted query-key dot products. For a dense masked full-prefix reference repeated over 64 prefixes, the count is 89,440. For the cached version, the count is 2,080. That is a 43-fold reduction in this narrowly defined operation count, not a 43-fold measured speedup. A reference designed to calculate only its final query, or a triangular computation that skips masked products, would have a different count.

This experiment isolates a single layer and head, not an entire Transformer. It leaves out residual connections, positional encoding, the MLP, normalization, multiple layers and generation. Its purpose is to verify the equivalence of the two attention paths under fixed projections and causal prefix access.

## 6. A controlled experiment on context length

The next question is independent of the correctness experiment: once all keys and values are present, does a longer cache affect the time needed for one attention query?

I measured a single-head float32 NumPy implementation. The head dimension was 64. At each length, K and V were allocated outside the timing loop; one fixed query attended to them. There were five warm-up calls, followed by nine timing groups of 20 calls each. The reported value is the median of the nine group-average latencies.

The recorded environment was Linux x86-64, AMD EPYC 9V74, Python 3.12.16 and NumPy 2.3.5, with single-thread BLAS settings requested before importing NumPy. The benchmark used seed 42 and synthetic random arrays.

These are the actual measurements:

- 256 tokens: 17.02 µs; 128 KiB of logical K/V input.
- 1,024 tokens: 23.06 µs; 512 KiB.
- 4,096 tokens: 65.72 µs; 2 MiB.
- 16,384 tokens: 203.56 µs; 8 MiB.
- 32,768 tokens: 711.65 µs; 16 MiB.
- 65,536 tokens: 2,403.29 µs; 32 MiB.

The last measurement deliberately extends beyond the Qwen model's configured context. This experiment is not running Qwen; the array length is simply an experimental parameter.

At the largest Qwen-compatible context length in the experiment, the logical payload grew 128-fold relative to 256 tokens and the median observed time grew approximately 41.8-fold. Across the nine timing groups, the middle half at 32,768 tokens lay between 559.62 and 803.48 µs.

The shape of the observed trend is informative, but these numbers should not be generalized to GPU kernels or interpreted as a direct measurement of memory bandwidth. CPU caches, BLAS implementation, allocations of intermediate arrays, scheduling, and processor frequency all influence this result. The timing samples reuse the same arrays within each group. Different machines will produce different timings.

The experiment nevertheless illustrates the distinction between having information already computed and being able to access it at constant cost. The amount of logical K/V data increases linearly. The actual latency is determined by a much more complicated memory hierarchy.

## 7. Why modern attention architectures reduce KV memory

You may have noticed that Qwen2.5-0.5B has fourteen query heads but only two KV heads.

This is not an accident.

Traditional multi-head attention uses separate Q, K and V projections for each head. As the number of heads increases, so does the amount of key-value data to cache.

In 2019, Shazeer proposed multi-query attention (MQA): let many query heads share a single set of keys and values. Less cached state has to be stored and fetched. However, reducing KV heads may affect the model's representational flexibility, and the effect depends on the architecture and training.

Ainslie et al. (2023) introduced grouped-query attention (GQA) as an intermediate design. Multiple query heads share a KV head, but there are still several independent groups.

Qwen2.5-0.5B uses GQA. Its 14 query heads are grouped across two KV heads, or seven queries per group.

Imagine a counterfactual version with all other dimensions fixed, but 14 independent KV heads. Its 32,768-token FP16 cache payload would be:

```text
384 MiB × (14 / 2) = 2,688 MiB = 2.625 GiB
```

This is seven times the KV storage of the actual architecture. It is an analytical comparison, not a trained alternative Qwen checkpoint or a measured speedup. Changing the architecture would also change the projection parameters and potentially the model quality.

The benefit is particularly important when a model serves multiple long requests concurrently. An optimized GQA kernel can reuse a shared set of keys and values across query heads. A naive implementation might expand K and V to match the number of query heads, losing some of the physical bandwidth or allocation benefit.

## 8. Four ways to make a long-context model faster

Several techniques are often discussed together as though they were solving the same problem. They are not.

### FlashAttention and Flash-Decoding: make attention's data movement efficient

FlashAttention (Dao et al., 2022) uses tiling and online softmax to avoid materializing large intermediate attention matrices in accelerator memory. It does not make ordinary full attention cease to depend on the sequence length.

Decode-time attention has a different shape: one or a few query positions and a long cache. With this shape, there may be insufficient parallel work along the query dimension to keep the GPU busy.

Flash-Decoding (Dao et al., 2023) addresses this by dividing the key-value sequence into splits, computing partial attention results in parallel, then combining them with the appropriate normalization. The design targets parallelism and data movement for long-context inference without changing the exact mathematical attention rule.

### PagedAttention: allocate the cache more efficiently

Another problem arises when requests have different lengths and finish at different times. Reserving a large contiguous cache in advance may waste capacity.

PagedAttention, introduced with vLLM (Kwon et al., 2023), organizes a sequence's KV state into logical blocks mapped to physical blocks, drawing on virtual-memory concepts. Blocks can be allocated as needed, and common state can be shared in suitable cases.

The principal benefit is improved memory management and serving capacity. Paging is not a way to make full attention ignore all the previous tokens.

### KV quantization: store fewer bytes per element

The memory equation contains s, the number of bytes per element. Reducing s can directly reduce the logical cache representation.

An ideal densely packed four-bit cache would use one-quarter the element payload of a 16-bit cache. In reality, scale metadata, padding, residual high-precision regions, layout and conversion costs change the total. Quantization also introduces numerical approximation.

KIVI (Liu et al., 2024) investigates low-bit KV-cache quantization and finds different useful quantization granularities for keys and values. Its results are specific to its method, models and workloads; a generic low-bit cache cannot be assumed to produce the same quality or throughput.

### Sliding windows and restricted attention: access fewer positions

Instead of reading every prior token, some architectures or inference policies restrict the accessible history. A window of W positions caps the amount of past state that a windowed layer needs once T exceeds W.

This changes what the attention operation can access. It can be a reasonable architectural trade-off, but turning arbitrary full attention into a sliding window after training is not mathematically equivalent. The model may lose access to relevant older information. Some architectures mix full-context and restricted layers.

These optimizations target different variables: the efficiency of accessing state, how state is allocated, bytes per element, and the number of positions examined. Their effects can complement one another.

## 9. Measuring your own model

If you want to reproduce the controlled experiment, extract the companion ZIP, enter the directory, and run:

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
pip install -r requirements.txt
python lab.py
python -m unittest -v
```

The lab requires only NumPy. It writes raw timing groups, summary statistics, analytical cache calculations and environment details into `results/results.json` and `results/decode.csv`. Four unit tests check equivalence, operation counts, payload calculations and a simple uniform-attention case.

To test an actual pretrained model, the archive also includes a separate optional script for **Qwen/Qwen2.5-0.5B**. Install the appropriate PyTorch build for your accelerator first, then the optional Transformers dependency.

```bash
pip install -r requirements-model.txt

# A CUDA laptop, such as an RTX 3060
python benchmark_qwen.py --device cuda --contexts 256 1024 4096

# Apple Silicon
python benchmark_qwen.py --device mps --contexts 256 1024 4096
```

The script prefills a batch of one synthetic token-ID sequence and separately times subsequent greedy decode steps, including the backbone, the final-token vocabulary projection and argmax. It synchronizes accelerator execution when timing, avoids materializing prompt-wide vocabulary logits, records each sample, and includes the actual growing cache length range for each measurement.

By default, it uses three untimed decode steps and 20 timed steps per prompt. On CPU it selects float32; on CUDA and MPS it uses float16. Start with the modest default lengths, especially on a 6 GiB laptop GPU, before trying longer prompts.

**I did not execute the optional pretrained-model script in the experiment environment.** Torch and the downloadable model weights were not available there. The script is provided for local replication, with its Python syntax checked, but its measured CUDA and MPS results remain to be collected. The CPU experiment above is the only measured performance result included here.

## 10. Practical engineering decisions and limitations

If a production LLM seems slower at longer contexts, resist the temptation to change everything at once.

First, separately measure prefill latency and decode latency at fixed context sizes. On a serving system, record queueing, concurrent requests, model version, precision, GPU configuration and actual output lengths.

Second, inspect the architecture. Compute the logical KV bytes per token from the number of layers, KV heads, head dimension and cache dtype. Then compare the estimated payload with memory reported by the chosen framework. The difference may include allocator reservations, shared blocks, padding or non-cache tensors.

Third, investigate the attention backend. A dynamic cache can incur append or copying costs, depending on its implementation. A static cache can reserve unused capacity. A paged cache introduces its own block layout and kernel requirements. Kernel-level profiling is needed to distinguish these effects.

Fourth, don't confuse token throughput with individual latency. A serving engine may admit more concurrent requests after reducing KV capacity requirements. Aggregate tokens per second can rise even if a single request is not proportionally faster.

Finally, prefix reuse is a runtime policy, not a universal property of a chat interface. The KV cache discussed here persists within an autoregressive generation session. A new HTTP request may reprocess its conversation history unless the server supports compatible cross-request prefix caching or maintains session state. You should not infer the implementation of an online chatbot merely from the speed of its responses.

Different models also have different attention architectures. The straightforward formula here assumes conventional per-layer K/V storage; sliding windows, shared cache state, latent KV representations, quantization and heterogeneous layers require adjustments. CPU kernel timings do not measure CUDA memory traffic, and the synthetic experiment has no claim about language quality.

## 11. Conclusion

There is an appealing simplicity to the phrase "we cache the previous tokens." It suggests that the past has already been handled.

But a Transformer does not merely remember whether a token occurred. It stores a collection of learned key-value representations and uses them to condition new predictions. The information is computed once, yet it remains part of the workload for as long as the attention mechanism can access it.

Caching solved an expensive recomputation problem. In doing so, it made another systems problem more visible: efficiently storing and reading a growing, request-specific memory.

The next time you look at a language model's parameter count or a GPU's advertised FLOP rate, ask one more question.

How much information does the model have to move to produce its next token?

That question is often the beginning of a much better explanation of inference performance.

## References

- Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245). EMNLP 2023.
- Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135). NeurIPS 2022.
- Dao, T., Haziza, D., Massa, F., & Sizov, G. (2023). [Flash-Decoding for long-context inference](https://pytorch.org/blog/flash-decoding/). PyTorch Blog.
- Hugging Face. (n.d.-a). [How caching works](https://huggingface.co/docs/transformers/cache_explanation). Transformers documentation.
- Hugging Face. (n.d.-b). [Cache strategies](https://huggingface.co/docs/transformers/en/kv_cache). Transformers documentation.
- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & Stoica, I. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180). SOSP 2023.
- Liu, Z., Yuan, J., Jin, H., Zhong, S., Xu, Z., Braverman, V., Chen, B., & Hu, X. (2024). [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750). ICML 2024.
- Qwen Team. (2024). [Qwen2.5-0.5B base model](https://huggingface.co/Qwen/Qwen2.5-0.5B), with [model configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/config.json). Hugging Face.
- Shazeer, N. (2019). [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150). arXiv:1911.02150.
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). NeurIPS 2017.
