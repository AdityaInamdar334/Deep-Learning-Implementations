# One Token Can Break Your LLM's Prompt Cache

*How automatic prefix caching works, why repeated documents are not necessarily reusable, and how moving one synthetic token changed cache reuse from 0.76% to 97.48%. Reproduce the experiment in Python, then try Qwen2.5-0.5B on vLLM.*

Imagine you are building an AI assistant for a company's internal documentation. Every employee sends the assistant the same product manual, the same tool descriptions, and the same system instructions. Only their question and a small amount of user-specific metadata change.

The manual is thousands of tokens long. You have enabled prefix caching in your inference engine. Surely most of that prompt has already been processed.

Now imagine that the application inserts the employee's ID near the beginning of each request.

Suddenly, almost none of the shared document can be reused by an ordinary exact-prefix cache.

I wanted to isolate this behavior without spending thousands of GPU hours or confusing model quality with serving performance. So I built a small, deterministic simulator of a block-based prefix cache and submitted 100 synthetic requests. Every prompt contained the same 8,192 common token IDs and 128 request-specific token IDs. Only the position of one personalized token changed.

When that token appeared after the first 64 common tokens, the cache reused only 0.76% of all submitted prompt positions. When I moved the same token after all 8,192 common tokens, reuse rose to 97.48%. The simulator counted approximately 39.3 times fewer prompt positions requiring fresh prefill.

These are simulation results, not a measured 39-fold GPU or time-to-first-token speedup. But the difference reveals a surprisingly important fact about language-model computation: **the cache identifies a token by the history that precedes it, not just by the token itself.**

[Insert hero GIF here.]

## Table of contents

1. What exactly is a prefix cache?
2. Why identical documents can produce different KV tensors
3. How vLLM identifies reusable blocks
4. Building the simulator
5. The experiment that moved one token
6. Why available cache capacity also matters
7. What RadixAttention and CacheBlend change
8. A real model's memory cost
9. How to reproduce and measure the effect locally
10. What this means for RAG and agent developers
11. Limitations, conclusion, and references

## 1. What exactly is a prefix cache?

In the previous article, we explored why a Transformer needs to read its growing key-value cache during autoregressive generation. That cache eliminates the need to recompute earlier key and value projections on every single decoding step.

But the ordinary KV cache and an automatic prefix cache solve related, distinct problems.

**The ordinary KV cache** remembers previous computation inside a generation request or a continuing stateful session.

**Cross-request prefix caching** allows an inference engine to reuse compatible KV blocks produced by previous requests, even when the requests are otherwise independent.

Consider two requests:

```text
Request A:
[company policy] [product documentation] [question A]

Request B:
[company policy] [product documentation] [question B]
```

If the actual token sequences at the beginning match, the second request may not need to execute the entire Transformer over the policy and documentation again. It can retrieve the cached state for that shared prefix and carry out prefill for the uncached suffix, subject to the engine's cache policy and available blocks.

This primarily reduces work before generation starts. It does not eliminate the need for the new query to attend to the relevant cached context. Nor does it guarantee that the answer is already known.

An exact-prefix cache is not a response cache, and it is not a semantic similarity cache. It stores intermediate numerical state. Two completely different questions can share a KV prefix if all earlier token IDs and required cache metadata are compatible.

The idea follows directly from causal attention, introduced as part of the Transformer architecture (Vaswani et al., 2017).

## 2. Why identical documents can produce different KV tensors

Suppose two prompts contain the same document tokens.

```text
Prompt A: [User: Alice] [Document D] [Question]
Prompt B: [User: Bob]   [Document D] [Question]
```

Why cannot the engine simply look up a cache entry for document D?

A token in a causal Transformer receives information from preceding positions. For attention layer l, the key and value projections at position t are:

```text
k_t^(l) = h_t^(l-1) W_K^(l)
v_t^(l) = h_t^(l-1) W_V^(l)
```

The hidden representation h entering that layer is itself the result of earlier transformations and attention over the causal prefix.

Although the document's token IDs may be identical, the document positions can attend to Alice or Bob in earlier layers. As a consequence, at deeper layers, the key-value state for document tokens may differ.

Positions also matter. RoPE and other positional schemes can cause the representations used by attention to depend on token positions. So even placing the same document at different offsets adds another constraint.

This isn't just an abstract possibility. The companion lab includes a numerical demonstration. I created a tiny, randomly initialized, two-layer causal-attention model, with one head per layer, head dimension 16, residual connections, and float64 tensors. It omits positional embeddings and the MLP on purpose, so differences can arise from causal context alone.

I compared two input sequences:

```text
Sequence A: [0, 2, 3, 4, 5, 6]
Sequence B: [1, 2, 3, 4, 5, 6]
```

The five document tokens have identical IDs and occupy identical positions. The first token differs.

I measured the maximum absolute difference over the document's key and value tensors. With seed 42, the results were:

- Layer 1: 0.0.
- Layer 2: 1.1934782748.

The first-layer projections are identical because the document embeddings are identical. By layer 2, those representations have attended to different earlier information.

For a second control, I changed only the final token and compared the earlier prefix. The maximum difference was zero in both layers.

These are numerical results from a toy model, not measurements of a trained Qwen checkpoint. They demonstrate the directional dependency that makes exact-prefix reuse straightforward but arbitrary cross-context reuse difficult.

In a causal model, modifying the future does not change the past. Modifying the past can change the future.

## 3. How vLLM identifies reusable blocks

Real LLM engines do not necessarily keep a separate contiguous array for every possible prompt. PagedAttention, introduced with vLLM, organizes KV memory into blocks so dynamically growing sequences can be managed efficiently (Kwon et al., 2023).

Automatic prefix caching builds on that idea. The documented hash-based design in vLLM identifies each complete block using its token IDs, information representing its preceding prefix, and additional compatibility information such as adapter or multimodal identities and cache isolation values (vLLM, n.d.-a).

A simplified way to think about block identity is:

```text
root = hash(cache_namespace)

key_1 = hash(root, tokens_in_block_1)
key_2 = hash(key_1, tokens_in_block_2)
key_3 = hash(key_2, tokens_in_block_3)
```

Block 3's identity depends on block 2's identity, and therefore on the entire earlier prefix. The same local token IDs are not enough to produce the same key.

Suppose we represent three consecutive blocks as A, B, and C. We change the first one but leave the others unchanged.

```text
Request 1: A  → B → C
Request 2: A' → B → C

Hashes:
h(A),  h(A,B),  h(A,B,C)
h(A'), h(A',B), h(A',B,C)
```

The later blocks inherit the first mismatch. A collision-resistant hash makes those different histories extraordinarily unlikely to be confused accidentally, while a well-designed production key must also encode every relevant namespace and compatibility constraint.

An engine can look up complete blocks from the start of the incoming prompt and stop when it encounters a miss. With a block size of b tokens and p identical leading tokens, the simplest block-aligned reusable length is:

```text
reusable = floor(p / b) × b
```

This assumes those blocks are resident and compatible. It is not a guarantee of a hit in a real engine. Cache policies, hybrid architectures, partially filled blocks, scheduler decisions and final-token/logit computation can introduce additional conditions.

With a 16-token block, matching the first 65 tokens may yield only 64 reusable tokens. One token changing before that boundary invalidates the block containing it.

The position of variability matters far more than the number of changed fields.

## 4. Building the simulator

I wanted to test the consequences without conflating the results with a particular GPU's bandwidth or runtime version.

The simulator implements:

- Fixed-size blocks, with 16 token IDs per block by default.
- Parent-chained SHA-256 digests.
- A bounded least-recently-used (LRU) cache of complete blocks.
- Contiguous prefix lookup from position zero.
- Sequential requests, with all complete blocks inserted or refreshed on request completion.
- A configurable cache namespace that prevents sharing across different namespaces in the simulation.

It does not store real KV arrays, model active requests or run any Transformer for the workload experiment. Its output is a count of reusable prompt positions, not a latency benchmark.

The essential lookup can be implemented using an ordered dictionary:

```python
def matched_prefix(keys, cached, block_size):
    matched_blocks = 0

    for key in keys:
        if key not in cached:
            break
        matched_blocks += 1

    return matched_blocks * block_size
```

The trick is building the keys correctly.

```python
import hashlib
import struct

def block_keys(token_ids, block_size, namespace):
    parent = hashlib.sha256(namespace.encode()).digest()

    for i in range(
        0, len(token_ids) - block_size + 1, block_size
    ):
        block = token_ids[i:i + block_size]
        encoded = struct.pack(f">{block_size}I", *block)
        parent = hashlib.sha256(parent + encoded).digest()
        yield parent
```

The fixed-length digest and fixed-width token encoding avoid ambiguous concatenation in this simple implementation. The namespace acts as a root identity; a namespace difference changes every descendant key.

The actual companion lab includes cache eviction, partial-block handling, parameterized workloads, raw output and unit tests. No real production cache should be implemented by simply taking this educational code and exposing it to unrelated tenants.

We measure three quantities for each submitted request:

```text
total prompt positions
reused prompt positions
new prefill positions = total - reused
```

A cache hit eliminates the need to rerun the prefix positions under our model of reuse. The remaining suffix still attends over earlier cached state, so the number of uncached positions does not translate directly into FLOPs, bytes transferred, or wall-clock latency.

## 5. The experiment that moved one token

Here is the controlled workload.

Each of 100 requests contains 8,192 common IDs and 128 unique IDs. Every resulting prompt has length 8,320. The first 64 common IDs represent a fixed system header. The remaining 8,128 represent shared documentation.

One unique ID represents a personalized field. The other 127 unique IDs represent a request-specific question or suffix.

We compare two layouts:

```text
Early personalization
[64 fixed] [1 personalized] [8,128 fixed] [127 unique]

Late personalization
[64 fixed] [8,128 fixed] [1 personalized] [127 unique]
```

For each request, both layouts contain exactly the same multiset of token IDs. They differ only by moving one token. In an actual application, reordering content can affect the model's answer or instruction interpretation; the simulation deliberately does not evaluate that.

The cache begins empty for each condition. I use 2,048 blocks of capacity, 16 tokens per block, and a fixed namespace. The requests execute sequentially. Both workloads submit exactly 832,000 positions.

### Layout A: personalization before the document

The first request is entirely new and requires 8,320 prefill positions. Each of the next 99 requests shares the first 64 token IDs but has a different personalized ID. The chain differs starting with the fifth block.

```text
Reused positions = 99 × 64
                 = 6,336

New positions = 832,000 - 6,336
              = 825,664

Reuse fraction = 0.7615%
```

Most of the shared document appears again, byte for byte in our synthetic representation, but its preceding history differs. Its KV cache cannot be directly reused through the exact-prefix lookup rule.

### Layout B: personalization after the document

Again, the first request is cold.

Now the next 99 requests share the complete 8,192-token prefix, so every lookup can reuse those 512 full blocks in this condition.

```text
Reused positions = 99 × 8,192
                 = 811,008

New positions = 832,000 - 811,008
              = 20,992

Reuse fraction = 97.4769%
```

The complete deterministic simulation produced exactly these counts, giving a ratio of 825,664 / 20,992 = 39.332.

That means 39.33 times as many positions needed fresh prefill in the early-personalization case as in the late-personalization case. It does **not** mean the second system is 39.33 times faster.

To test the position dependence, I moved the personalized token to several zero-based offsets in the common sequence, keeping everything else fixed.

- Offset 0: 0 reusable positions across all requests.
- Offset 64: 6,336 reusable positions.
- Offset 512: 50,688 reusable positions.
- Offset 2,048: 202,752 reusable positions.
- Offset 4,096: 405,504 reusable positions.
- Offset 8,192: 811,008 reusable positions.

Every tested offset was block-aligned. At sufficient cache capacity, the relationship in this specific workload is predictable: the shared complete prefix length, multiplied by the number of warm requests.

There is nothing probabilistic about this experiment. A second run with the same configuration produces the same counts. I did not time a GPU or pretend to measure throughput.

## 6. Why available cache capacity also matters

Prompt ordering is only half the story. The shared prefix must survive between requests.

I repeated the late-personalization workload at several capacities. A request contains 520 full blocks, of which 512 belong to the common prefix and eight are unique. The simulator refreshes complete blocks in request order at completion, evicting the least recently used entries.

The measured simulation results were:

- 256 blocks: 0% reuse.
- 512 blocks: 0% reuse.
- 520 blocks: 97.48% reuse.
- 600 blocks: 97.48% reuse.
- 2,048 blocks: 97.48% reuse.

Why does 512 blocks yield zero, even though the common prefix is exactly 512 blocks?

When the first request finishes, the 520 submitted keys have been processed. Only the last 512 remain. The first eight prefix blocks have been evicted to make room for the unique suffix. The subsequent lookup stops immediately at its missing first block.

At 520 blocks, the full previous request can remain resident. Its next user's shared prefix is refreshed and the new unique suffix evicts older unique suffix blocks.

This all-or-nothing behavior belongs to our particular sequential LRU simulator. Production systems manage live-request references, use free-block queues, apply specific eviction policies, and may recompute or retain blocks differently. It would be wrong to infer that a vLLM deployment must exhibit the exact same threshold.

The broader lesson is that useful cached state competes for finite memory with other requests. Prefix hit rate depends on the workload's locality, cache size, request ordering and runtime policy. It is not an inherent property of the model.

## 7. What RadixAttention and CacheBlend change

Hash-chained blocks are not the only representation for exact prefix reuse.

SGLang introduces RadixAttention, using a radix tree to organize reusable KV prefixes for language-model programs (Zheng et al., 2024). A radix tree represents shared initial paths compactly, allowing multiple requests to branch after a shared sequence.

For example, an assistant might use a fixed system prompt, followed by a fixed tool catalog and a conversation prefix. Multiple subsequent agent branches can reuse some of those states if the corresponding tokens and other cache conditions match.

A radix tree and a hash-chained block cache differ in data structures and management. But an ordinary exact-prefix approach still relies on the causal history associated with the stored state.

The frontier becomes especially interesting for retrieval-augmented generation (RAG).

Imagine a system retrieves the same three documents in different orders.

```text
Request A: [Doc 1] [Doc 2] [Doc 3] [question A]
Request B: [Doc 3] [Doc 1] [Doc 2] [question B]
```

A conventional prefix cache may find little reuse even though the document collection is identical. Reusing independently precomputed document states without modification can lose contextual interactions between the chunks.

CacheBlend (Yao et al., 2024) investigates this problem by reusing cached states for text that need not occur at the beginning and selectively recomputing parts to account for missing contextual information. That is a different approach from exact-prefix lookup, with its own assumptions, computation trade-offs, and quality evaluation.

The research points toward a wider question: can an engine reuse more internal state than exact prefix matching permits, while retaining the information introduced by the new context?

It also shows why we should distinguish:

- Exact reuse of state from a compatible prefix.
- Reuse with selected recomputation or approximation.
- Semantic retrieval of an earlier answer.

These techniques share vocabulary, but they are not interchangeable.

## 8. A real model's memory cost

To connect the abstract blocks to an actual model, consider Qwen2.5-0.5B.

Its published configuration uses 24 decoder layers, two KV heads, 14 query heads and a hidden dimension of 896, yielding a head dimension of 64 (Qwen Team, 2024).

Assuming conventional uncompressed 16-bit KV storage, one token occupies:

```text
2 × 24 layers × 2 KV heads × 64 × 2 bytes
= 12,288 bytes
= 12 KiB
```

An 8,192-token cached prefix would therefore have:

```text
8,192 × 12 KiB = 96 MiB
```

In a conceptual model where each logical block holds 16 token positions across all layers, it occupies 192 KiB of tensor payload. A 2,048-block pool would represent 384 MiB of payload.

These figures are analytical estimates of K and V storage only. Actual memory usage and allocation granularity depend on vLLM's model-specific cache layout and other runtime overhead.

If 100 requests can reuse one 96 MiB set of immutable prefix tensors rather than each holding a separate copy of it, the potential memory-management benefit is clear. This is conceptual rather than a claim that 100 concurrent Qwen requests ran in our lab; live-request sharing, suffix lengths and scheduler behavior determine the actual saving.

Prefix caching is therefore fundamentally a memory/computation exchange. It spends storage capacity to prevent redundant execution. A hot prefix is valuable when its lookup and reuse produce more benefit than using that memory for other active or cached work.

## 9. How to reproduce and measure the effect locally

Extract the companion ZIP. The main experiment uses Python and NumPy and runs entirely on CPU.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python lab.py
python -m unittest -v
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

The lab stores the complete results in `results/results.json`, including per-request counts, offset and capacity sweeps, and the numerical two-layer demonstration. CSV copies of both sweeps are included.

The reference execution used Python 3.12.16 and NumPy 2.3.5 on Linux x86-64. All seven tests passed, covering block ancestry, namespaces, partial blocks, eviction, token multiset equality, analytical reference counts and the toy causal-attention behavior.

To investigate actual GPU behavior, I have included an optional offline vLLM script using **Qwen/Qwen2.5-0.5B**. Install a compatible CUDA build of vLLM using its [official installation instructions](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/), and use a fresh process for each layout.

```bash
python benchmark_vllm.py --layout early --requests 20 \
    --output results/vllm-early.json

python benchmark_vllm.py --layout late --requests 20 \
    --output results/vllm-late.json
```

The script submits synthetic valid-vocabulary token IDs and generates one token per request. The default shared length is 8,192; try `--shared-tokens 1024` first on a constrained CUDA laptop. It enables prefix caching, performs an unrelated warm-up request, then records the offline wall time and the number of cached tokens if exposed by the installed vLLM version (vLLM, n.d.-b).

This optional script was syntax-checked and its prompt construction verified, but it was not executed with the model or a CUDA device. Running a real engine may require different memory settings or an appropriate supported vLLM version. No unmeasured GPU timings appear in this article.

When you run it, record the model revision, cache configuration, vLLM/PyTorch versions, GPU, actual shared token counts and whether the cache is cold or warm. Compare first-request and subsequent-request latency separately.

The offline wall time includes engine overhead and generation of one token. If you want a production serving metric, benchmark streamed time-to-first-token through the serving API separately, controlling for network transport and queueing.

## 10. What this means for RAG and agent developers

A few practical changes follow from this architecture.

### Put stable information before variable information when semantics permit

System instructions, stable tool schemas, fixed examples, and shared documentation can form a reusable prefix.

Request-specific identifiers, timestamps, and question-specific inputs can often follow them. But never reorder an actual conversation or policy hierarchy blindly. Keep authorization and instruction boundaries intact, and verify that the modified prompt still produces acceptable outputs and respects access controls.

In some applications, a user-specific field must appear first or at a particular location for correct behavior. In that case, correctness wins over cache hit rate.

### Examine the actual token sequence

The API payload is not necessarily what the model receives. Chat templates insert role markers and separators. Tokenization can change at text boundaries. Tool dictionaries may serialize differently if keys or whitespace are unstable. A hidden timestamp or nondeterministic delimiter can appear near the beginning of the final sequence.

To understand prefix reuse, inspect the post-template token IDs, not only the visible text of the input.

Ensure that stable serialization is intentional and deterministic. Do not alter meaningful content simply to make strings look alike.

### Treat cache position as a measured systems variable

A long, identical prefix on paper is not evidence of a high cache hit rate in practice. If the required blocks are evicted, the engine may calculate them again.

Track cache hit tokens, total submitted prompt tokens, prefill latency, TTFT, evictions and throughput with representative concurrency. A workload with repeated manuals has different locality from one in which every retrieval query selects new chunks in a different order.

### Isolate private state

Sharing computation across customers can create privacy and isolation risks. For example, cache hits can influence observable latency. vLLM documents cache salting as one mechanism for controlling prefix reuse scopes in multi-tenant environments (vLLM, n.d.-c).

Use tenant-aware or stricter namespaces where appropriate, enforce authorization independently of the cache, and avoid exposing cache membership as a public signal. The cache is not a permission mechanism. Higher cache hit rates are not worth weakening data separation.

### Measure quality when prompt order changes

Rearranging the personalized field in the simulation preserves token membership, but language models are not bag-of-words functions. Actual answers may vary with order, position, template structure or context.

For a real product, compare outputs on a representative dataset with the cache-friendly layout versus the original. Evaluate instruction compliance, task accuracy, privacy boundaries and behavior on long documents. Only then weigh operational improvements.

## 11. Conclusion

Prefix caching looks like a simple systems optimization: if the model already processed something, avoid processing it again.

The detail that makes it interesting is that computations in a causal Transformer are tied to the sequence that produced them.

An identical document is not necessarily an identical internal state. Its representations depend on its position, preceding context and how the model has processed that context.

Our controlled simulation showed how large the consequence can be in a workload dominated by shared documents. The same 100 requests, with exactly the same per-request token multisets, required 825,664 fresh prefill positions in one arrangement and only 20,992 in the other.

Production systems are more complicated. They have different schedulers, memory layouts, cache eviction policies, tokenization, concurrency and kernel performance. The simulation is useful because those complications have been deliberately removed, leaving a single mechanism we can reason about.

The next time you optimize your model serving stack, don't start only with the GPU or the weights.

Look at the first few dozen tokens of your prompts.

You might discover that what appears to be a model performance problem actually begins in the application assembling its input.

## References

- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & Stoica, I. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180). SOSP 2023.
- Qwen Team. (2024). [Qwen2.5-0.5B model](https://huggingface.co/Qwen/Qwen2.5-0.5B) and [model configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/config.json). Hugging Face.
- Vaswani, A., et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). NeurIPS 2017.
- vLLM. (n.d.-a). [Automatic Prefix Caching design](https://docs.vllm.ai/en/v0.20.1/design/prefix_caching/) and [feature documentation](https://docs.vllm.ai/en/v0.35.0/features/automatic_prefix_caching/).
- vLLM. (n.d.-b). [RequestOutput API documentation](https://docs.vllm.ai/en/stable/api/vllm/outputs/).
- vLLM. (n.d.-c). [Security: prefix cache timing side-channel mitigation and cache salting](https://docs.vllm.ai/en/v0.29.0/usage/security/).
- Yao, J., Li, H., Liu, Y., Ray, S., Cheng, Y., Zhang, Q., Du, K., Lu, S., & Jiang, J. (2024). [CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion](https://arxiv.org/abs/2405.16444). Preprint.
- Zheng, L., Yin, L., Xie, Z., Sun, C., Huang, J., Yu, C. H., Cao, S., Kozyrakis, C., Stoica, I., Gonzalez, J. E., Barrett, C., & Sheng, Y. (2024). [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104). NeurIPS 2024.
