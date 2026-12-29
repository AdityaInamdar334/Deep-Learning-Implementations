# Your LLM Server Has Free Memory. So Why Can't It Fit Another Request?

*How PagedAttention solves KV-cache fragmentation, why one simulated allocator rejected an 18 MiB request with 24 MiB free, and what 20,000 synthetic requests reveal about serving long contexts. Reproduce the experiments on any laptop.*

Imagine you are running a local language-model server. Several requests finish, and you expect the newly available memory to be enough for another user. But the next request cannot be admitted.

You inspect the memory budget. There is room for thousands of additional tokens. The incoming request asks for fewer than that. What exactly is the problem?

In a small simulation I built for this article, I created a KV-cache pool with 4,096 token positions. Four requests occupied 1,024 positions each. Then two nonadjacent requests finished.

The pool had 2,048 free positions. A new request needed only 1,536.

A contiguous allocator rejected it. A paged allocator accepted it.

If we express those token counts using the uncompressed 16-bit KV-cache dimensions of Qwen2.5-0.5B, the first allocator rejected an 18 MiB logical request despite having 24 MiB of free logical capacity.

I then replayed 20,000 synthetic requests across first-fit, best-fit and paged allocators. Paging removed every rejection attributable to external fragmentation in this model. The overall admission rate improved only modestly, but the fraction of long requests admitted rose from 26.16% to 42.32% compared with first-fit.

These are allocation simulation results and analytical memory calculations, not measurements of physical GPU memory or vLLM throughput.

The difference explains why the organization of memory can matter as much as its size.

[Insert hero GIF here.]

## Table of contents

1. Why LLM serving needs a memory allocator
2. Three kinds of wasted KV-cache capacity
3. Why enough free memory may still be unusable
4. How PagedAttention changes the addressing problem
5. Implementing a small allocator
6. Verifying attention over noncontiguous pages
7. Replaying 20,000 requests
8. Why eliminating fragmentation doesn't eliminate capacity limits
9. From the simulator to vLLM
10. What to measure on your own hardware
11. Limitations, conclusion and references

## 1. Why LLM serving needs a memory allocator

In the previous articles, we followed the path from GPU memory bandwidth to the key-value cache, prefix caching, and prefill/decode scheduling.

All of these mechanisms depend on a more fundamental resource. A serving system needs somewhere to put the request's evolving state.

An autoregressive Transformer produces key and value tensors at each attention layer. The next generated token attends to those representations instead of recomputing the entire prior sequence.

For a conventional model storing full, uncompressed K/V tensors, the logical payload associated with a sequence of length T is:

```text
KV bytes = 2 × layers × KV heads × head dimension
             × bytes per element × T
```

The factor of two accounts for both keys and values.

This is separate from the model's weights. Two requests can share the same weights but need different KV data, unless a runtime can reuse compatible states such as a shared prefix.

The difficulty is that requests do not all have the same length. They arrive asynchronously, generate different numbers of tokens and finish at different times.

A server may therefore know how many bytes its model weights occupy while remaining uncertain about the memory required by future generations.

This is why an LLM inference engine is also a memory management system.

## 2. Three kinds of wasted KV-cache capacity

It is useful to distinguish several phenomena that can all make memory utilization look disappointing.

### Unused reservation

Imagine reserving the maximum possible context for every request at admission.

A request that actually uses 800 token positions might hold a range sized for thousands. Other requests cannot use its empty reserved space even though no meaningful K/V data has been written there.

Dynamic allocation can reduce this problem by reserving additional storage as the sequence grows. A practical system may still reserve or budget future growth to avoid later admission and preemption problems.

### Internal fragmentation

Many allocators use fixed-size memory units. If a block contains 16 token positions and a request needs 17 positions, it occupies two blocks, giving it space for 32 positions.

The remaining 15 slots are not available to another unrelated sequence under a simple exclusive-block allocation scheme. They are unused space inside the allocated units.

For a sequence of length T and block size B:

```text
blocks_required = ceil(T / B)
allocated_slots = B × ceil(T / B)
padding = allocated_slots - T
```

For the last partially filled block of a positive-length sequence, the padding is between zero and B−1 positions.

### External fragmentation

External fragmentation occurs when available capacity is distributed across separated regions, and an allocator cannot satisfy a request that requires a sufficiently large contiguous region.

This is the mechanism our controlled simulation isolates.

A system can have enough total free capacity, but not enough usable free capacity in the required shape.

These three effects are not identical. An allocator can eliminate external fragmentation at a chosen block granularity while retaining partial-block padding, reserved capacity, metadata and other costs.

## 3. Why enough free memory may still be unusable

Let's construct a tiny example.

Our pool holds 4,096 token slots. Four active requests occupy 1,024 slots each:

```text
Pool:
[A: 1024] [B: 1024] [C: 1024] [D: 1024]
```

Requests B and D finish. The allocator releases their spaces.

```text
[A: 1024] [free: 1024] [C: 1024] [free: 1024]
```

The pool now has 2,048 free slots, but the largest contiguous hole has only 1,024 slots.

A new request E asks for 1,536 slots.

```text
total_free = 2048
largest_free_region = 1024
requested = 1536
```

We can satisfy the first inequality:

```text
requested <= total_free
```

But the contiguous allocator requires a second inequality:

```text
requested <= largest_free_region
```

That one fails.

This is external fragmentation: enough aggregate capacity, but no sufficiently large continuous range.

If the allocator can relocate the other requests, it could compact the pool and create a larger contiguous free region. But relocation would require a mechanism to move or remap state, maintain correct references and account for any processing or data movement costs. A nonmoving allocator cannot simply pretend the occupied ranges are free.

Another way to solve the problem is to stop requiring the request to occupy one contiguous region in the first place.

## 4. How PagedAttention changes the addressing problem

The idea is closely related to memory paging in operating systems.

Instead of asking for a single contiguous array of token positions, divide the sequence into logical blocks and map those blocks to available physical blocks in a pool. Here "physical" means a location in the engine-managed KV-cache pool, not necessarily an operating-system or hardware memory page.

Suppose each block holds 16 token positions. In our example:

- The entire pool contains 256 blocks.
- A, B, C and D each occupy 64 blocks.
- After B and D finish, there are 128 free blocks.
- E needs 96 blocks.

With paging, 96 free blocks are sufficient, even if the blocks are distributed across two regions.

In our controlled run, the new request E receives physical block IDs:

```text
64, 65, ..., 127, 192, 193, ..., 223
```

It occupies the entire region vacated by B and the first half of the region vacated by D. The original request C remains where it was. No compaction is necessary.

For a token at logical position t:

```text
logical_block = floor(t / block_size)
offset_in_block = t mod block_size
physical_block = block_table[logical_block]
```

The logical order of the sequence is independent of where its data is stored.

This matters for attention. If the query corresponds to the latest token, the model still needs to access keys and values in the correct logical context. Instead of relying on a single continuous K/V array for the request, an attention kernel can resolve block addresses through the table.

PagedAttention was introduced by Kwon et al. (2023) as part of vLLM. Their design treats KV-cache allocation as a block-management problem, reducing waste and enabling flexible state sharing. The vLLM documentation also illustrates how a paged attention kernel uses physical block numbers and token offsets to access cached keys and values (vLLM, n.d.-a).

The actual layout of each attention layer involves heads, head dimensions, strides and backend-specific tensor organization. Our pool models a logical collection of fixed-size token blocks across all layers for clarity. It is not a literal dump of a GPU's allocator state.

### Why this is not the same as FlashAttention

FlashAttention (Dao et al., 2022) reduces data movement and unnecessary attention intermediates through tiling and online softmax. PagedAttention principally addresses how persistent cached state is organized and accessed across requests.

These ideas can complement each other. A paged cache needs an appropriate attention backend; a fast attention kernel does not automatically solve fragmented request allocations.

## 5. Implementing a small allocator

The companion lab implements three allocation policies over the same fixed-size block pool.

- **First-fit:** choose the first contiguous free region large enough for the request.
- **Best-fit:** choose the smallest contiguous free region large enough for the request.
- **Paged:** choose any available blocks, regardless of whether they are adjacent.

The contiguous baselines use exactly the same 16-token block granularity as the paged allocator. This intentional constraint isolates the additional contiguity requirement rather than giving one policy a different rounding rule.

Every request asks for a fixed footprint on arrival and retains it until its simulated lifetime ends. No policy relocates live state. There is no queue, preemption, sharing or growth after admission.

The essential contiguous allocation check is:

```python
needed = (tokens + block_size - 1) // block_size

if total_free_blocks < needed:
    return "capacity"

if largest_contiguous_hole < needed:
    return "external_fragmentation"

return "admitted"
```

The paged allocator removes the requirement for a single free run:

```python
free_pages = [
    page_id for page_id, owner in enumerate(owners)
    if owner is None
]

if len(free_pages) < needed:
    return "capacity"

block_table = free_pages[:needed]
```

The real implementation also records ownership, releases blocks when requests expire, checks memory conservation and tracks internal padding.

The allocation cost and data structures used in these few lines are not intended to be competitive with a real GPU runtime. In fact, we scan Python lists for clarity. The experiment compares admission behavior and allocation failures, not the CPU execution speed of these classes.

The controlled example in section 3 was executed for all three policies. Both contiguous policies rejected E with 128 free blocks and a largest hole of 64 blocks. The paged policy admitted E and retained 32 free blocks.

### Putting the example in real model units

Let's map that conceptual pool to Qwen2.5-0.5B.

According to the published model configuration (Qwen Team, 2024), this model has 24 decoder layers, 14 query heads, two KV heads and hidden dimension 896. Its head dimension is 64.

Assuming two bytes per cached element:

```text
2 × 24 × 2 × 64 × 2
= 12,288 bytes per position
= 12 KiB per position
```

A 16-token logical block corresponds to 192 KiB of K/V payload across all layers under this simplified layout.

The crafted pool of 4,096 positions corresponds to 48 MiB of logical uncompressed payload. After B and D finish, the 2,048 free positions correspond to 24 MiB, distributed as two 12 MiB regions. The incoming request's 1,536 positions correspond to 18 MiB.

That is how a model-derived logical 18 MiB allocation can fail despite a total of 24 MiB being free.

Actual vLLM pool capacity is determined by much more than this calculation. Weights, temporary tensors, graph capture, other process allocations, cache precision and the architecture-specific backend matter. We did not allocate 48 MiB of real GPU memory or run Qwen to obtain this result.

## 6. Verifying attention over noncontiguous pages

There is a subtle question behind the memory diagram.

Does relocating K and V into nonadjacent blocks change the model's attention calculation?

It should not, provided that the correct logical sequence is recovered.

I added a numerical demonstration to the lab. It creates a single random query, 19 key vectors and 19 value vectors, with head dimension 8. The synthetic cache uses four-token blocks and the following logical-to-physical table:

```text
logical block:    0  1  2  3  4
physical block:   6  0  5  2  8
```

The keys and values are written into a larger pool, including intentionally unused slots. To reconstruct the logical token sequence, we read the corresponding page and local offset for each valid token position.

```python
keys = [
    key_pool[table[t // block_size]][t % block_size]
    for t in range(sequence_length)
]

values = [
    value_pool[table[t // block_size]][t % block_size]
    for t in range(sequence_length)
]
```

Then we compute ordinary single-query scaled dot-product attention over the gathered vectors, using the same arithmetic and accumulation order as the contiguous reference.

For seed 42, the maximum absolute difference between the reference and paged-gather outputs was 0.0.

This is an actual tiny numerical experiment, not an optimized kernel benchmark. Its purpose is to show that indirection need not change the logical attention operation. A real paged attention kernel reads the appropriate blocks directly rather than necessarily materializing a contiguous gather as our teaching implementation does.

In practice, fused kernels and differing reduction orders can introduce floating-point differences. Exact mathematical equivalence is not a promise of bit-for-bit equivalence across arbitrary implementations.

## 7. Replaying 20,000 requests

The crafted example demonstrates that a contiguous allocation can be impossible even when total capacity is sufficient.

But a single adversarial-looking arrangement does not tell us how different policies behave across an evolving workload.

I generated ten reproducible synthetic traces, using seeds 42 through 51, with 2,000 requests per trace. Each trace was replayed independently through all three allocators.

The simulated pool had 4,096 token positions, rounded into 16-position blocks. New arrivals were separated by one to four arbitrary simulation ticks. Every admitted request held its entire specified footprint for five to sixty ticks.

The offered request sizes were drawn from three bands:

- Short: 32 to 192 positions, with probability 45%.
- Medium: 193 to 640 positions, with probability 35%.
- Long: 641 to 1,536 positions, with probability 20%.

These are synthetic workload distributions designed to create heterogeneous pressure on the pool. They are not extracted from real traffic.

If a request cannot be allocated when it arrives, it is rejected immediately and does not retry. Expired allocations are released before evaluating the next arrival.

Every allocator sees the same sequence of offered arrivals, given sizes and lifetimes. Successful admissions can diverge, which means the later occupied states can diverge too.

We track the number of requests admitted, the number rejected for insufficient total capacity, the number rejected specifically because of contiguity, and the payload and padding statistics.

### Overall admission

Across all ten actual simulation runs, first-fit admitted 15,287 of 20,000 requests, or 76.44%.

Best-fit admitted 15,428, or 77.14%.

Paging admitted 15,544, or 77.72%.

The sample standard deviations across the ten seed-level admission fractions were approximately 0.86, 1.07 and 1.20 percentage points, respectively. These are descriptive statistics of the synthetic traces, not confidence intervals on production traffic.

The difference between first-fit and paged admission was only about 1.29 percentage points.

That result is much smaller than the difference the crafted example might lead us to expect. It immediately suggests that eliminating a particular allocator failure mode does not necessarily transform total admission rate by the same amount.

### Rejections by reason

First-fit recorded 1,521 rejections because the rounded request exceeded total free capacity and 3,192 because no sufficiently large contiguous hole existed.

Best-fit recorded 1,652 capacity rejections and 2,920 external-fragmentation rejections.

Paging recorded 4,456 capacity rejections and zero external-fragmentation rejections.

The cases where the paged allocator failed were different because it had admitted a different mix of requests earlier in the trace. For equal-sized exclusive blocks, if enough free blocks exist, a paged allocation cannot fail merely because they are nonadjacent.

This is precisely the point of removing the contiguity constraint, not evidence that memory is now unlimited.

## 8. Why eliminating fragmentation doesn't eliminate capacity limits

The more interesting difference appears when we examine long requests.

Across the 20,000 offered requests, 4,003 were in the long size band, meaning they required between 641 and 1,536 token positions.

First-fit admitted 1,047 of those, or 26.16%.

Best-fit admitted 1,044, or 26.08%.

Paging admitted 1,694, or 42.32%.

That is approximately 61.8% more long-request admissions than first-fit, under our chosen synthetic trace and policy.

The total logical payload of all admitted requests also changed:

- First-fit: 4,156,192 token positions.
- Best-fit: 4,203,780 token positions.
- Paging: 4,862,097 token positions.

Paging admitted approximately 17.0% more total requested positions than first-fit, even though its request admission count improved by just 1.68% relative, or 1.29 percentage points in admission rate.

This explains the difference in failure classifications.

By admitting larger requests into fragmented space, the paged allocator often holds more actual state. That state remains occupied until the synthetic lifetime expires. Future requests may then encounter a genuine capacity limit.

The allocator has transformed the failure mode, but the shared resource remains finite.

There is an important lesson for service evaluation here. A request count treats every request equally, whether it requires 50 token positions or 1,500. An architecture intended to support long-context workloads might be better characterized by examining different request-size classes, admitted token positions, latency and fairness in addition to aggregate request counts.

But our admitted-position metric is not throughput. It counts allocation payloads; it does not measure tokens generated per second, prefill work actually executed, or service goodput.

### Capacity and policy sensitivity

I also replayed the first seed's 2,000 requests at three pool sizes:

- At 2,048 slots, first-fit admitted 55.15%, best-fit 56.55%, and paging 55.20%.
- At 4,096 slots, first-fit admitted 75.55%, best-fit 77.10%, and paging 76.35%.
- At 8,192 slots, first-fit admitted 94.40%, best-fit 94.75%, and paging 97.35%.

At the smaller capacities, best-fit happened to achieve a greater admission count than paging on this individual trace. This is not a contradiction. A greedy online allocator is not solving the global optimization problem of maximizing the number of future admissions.

Accepting a large request now can exclude multiple smaller future requests. An allocator with broader feasible placement options does not necessarily achieve a globally superior admission count if the admission policy itself is greedy.

The appropriate result depends on what you are optimizing: total requests, long-context service, resource utilization, latency, or some combination of these.

### What about internal fragmentation?

With exclusive fixed-size blocks, padding still exists. Both baselines and paging used equal block rounding. The sample mean padding observed after each arrival was approximately 76.6, 77.6 and 78.5 token slots for first-fit, best-fit and paging, respectively.

These are arrival-epoch snapshot averages, not time-weighted utilization measurements. They differ because the admitted request sets differ.

A smaller block can reduce worst-case per-sequence padding but increases the number of block entries needed to represent the same context. A larger block may simplify metadata or backend work while wasting more space in partially filled final blocks.

Real systems choose block sizes and layouts based on kernel requirements and memory management costs, not just an abstract fragmentation formula.

## 9. From the simulator to vLLM

PagedAttention is an important systems contribution precisely because the key-value cache is dynamic. Real sequences grow one or more token positions at a time. They can finish unpredictably, share common prefixes, branch during sampling, and be managed at different execution stages.

Kwon et al. (2023) proposed paged allocation with block mappings for this workload and evaluated the resulting vLLM system. Their paper reports throughput improvements against contemporary baselines under particular conditions. Those are published hardware measurements, distinct from our allocator-only results.

The real engine also supports techniques we do not model:

- Incremental block allocation as a sequence grows.
- Sharing compatible cached state across requests.
- Reference tracking and mechanisms such as copy-on-write when shared state diverges.
- Scheduling and admission decisions under changing memory pressure.
- Preemption, recomputation, and other strategies when available KV capacity becomes insufficient.

Our previous prefix-caching investigation discussed why state can be shared only when the relevant context and compatibility information match. Paging makes that shared state easier to manage at block granularity, but it does not remove the causal dependencies of attention.

The vLLM tuning documentation explains that insufficient KV capacity can lead to request preemption and recomputation (vLLM, n.d.-b). That is a different situation from the educational contiguous allocator rejecting a fragmented request. In a well-designed paged engine, you should not diagnose every waiting request as external fragmentation.

And "free VRAM" in a system monitor is not identical to free blocks within the engine's KV pool. An inference runtime can preallocate or reserve a region of memory for its cache. Device-level free memory, allocator reservations, and logical pool utilization describe different layers of the system.

## 10. What to measure on your own hardware

The main companion lab uses only Python's standard library.

```bash
python lab.py
python -m unittest -v
```

The reference execution used Python 3.12.16 on Linux. All eight unit tests passed, including fragmentation, block-table translation, padding, coalescing, numerical attention equivalence and conservation of admission outcomes.

The archive includes the complete first-seed request trace, per-seed aggregate results, capacity sweep, synthetic attention outputs and a reproducible test suite.

Try changing the load and pool size:

```bash
python lab.py --requests 4000 --seeds 42 43 44 \
  --capacity 8192 --block-size 16 \
  --out my-results
```

You can also vary the block size. Keep capacity divisible by the block size so all policies use the same number of usable rounded slots.

For an actual CUDA model experiment, Qwen2.5-0.5B is a useful small model to investigate. On a supported GPU and compatible vLLM installation, you can start the server with appropriate context and memory settings. Here is an illustrative command for a modest context:

```bash
vllm serve Qwen/Qwen2.5-0.5B \
  --dtype float16 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.75
```

Adjust settings using the installed version's documentation, and check available device memory before increasing context or concurrency.

Then inspect the serving metrics while issuing requests. The documented vLLM metrics include KV-cache utilization, running and waiting requests, and preemption counters (vLLM, n.d.-c).

```bash
curl -s http://127.0.0.1:8000/metrics | grep -E \
  'vllm:(kv_cache_usage_perc|num_requests_running|num_requests_waiting|num_preemptions)'
```

The installed version may use slightly different names or counter suffixes. Consult its documentation or inspect the full metrics exposition.

The companion lab includes an optional standard-library client that submits a small mixture of synthetic short and long prompts to a local vLLM server and samples selected metrics while requests are in flight. It records request completion and wall times. This is an operational observation tool, not an A/B benchmark of contiguous allocation versus PagedAttention: modern vLLM already uses paged KV management.

```bash
python observe_vllm.py --requests 24 --concurrency 4 \
  --long-prompt 2048 --out results/vllm-observation.json
```

That optional server experiment was not run in the reference environment. No GPU throughput, physical memory usage, or latency result is claimed here.

A useful actual-engine investigation would vary the offered context distribution, concurrency and cache budget independently, then examine whether increased waiting, preemption or latency is associated with cache pressure. Record the model revision, backend, hardware, precision and runtime version. Repeat runs and measure actual token throughput and per-request latency before drawing operational conclusions.

## 11. Limitations

The synthetic allocation experiment deliberately simplifies the problem.

It uses a single homogeneous block pool, fixed request footprints, random lifetimes independent of size, immediate rejection, exclusive ownership, no generation and no relocation. Real cache use evolves throughout a request and can share state across compatible requests. Real schedulers may queue, preempt, reserve, offload or recompute.

The simulation measures neither arithmetic computation nor memory bandwidth. It does not capture the cost of block-table lookups, kernel efficiency, data movement, GPU memory fragmentation outside the KV pool, or the quality of generated answers.

The best-fit policy is a simple contiguous baseline, not a reproduction of an industrial allocator. A production contiguous system could use more elaborate reservation, remapping or compaction strategies.

The toy attention equivalence check reconstructs the logical order in Python. It verifies address translation under the same arithmetic, but not the performance or numerical behavior of a real fused attention backend.

Finally, the workload distribution is synthetic. Admission rates and the long-request advantage need not generalize to any particular LLM serving deployment.

These limitations are what make the causal comparison understandable: we can hold the rounded memory unit and offered workload constant while changing a single placement constraint.

## Conclusion

A language-model server is not only a machine that performs matrix multiplications. It is a system that manages thousands of changing numerical states over time.

When those states must fit in contiguous memory regions, the shape of free capacity can become a bottleneck.

PagedAttention changes the problem. A request no longer needs one large uninterrupted region. It needs sufficient compatible blocks and a correct mapping from its logical context to their locations.

Our controlled allocator accepted 1,536 requested positions from two separated free regions without moving the remaining active requests. The larger simulation showed why it is worth examining more than aggregate admission rate: removing contiguity constraints had a modest effect on total request count, but a substantial effect on admission of larger footprints.

The next time an inference service appears to be running out of memory, ask not only how much storage it has.

Ask how its state is represented, which allocations are allowed to grow, where they can be placed, and what the scheduler does when the next request arrives.

## References

- Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135). NeurIPS 2022.
- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & Stoica, I. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180). SOSP 2023.
- Qwen Team. (2024). [Qwen2.5-0.5B model configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/config.json). Hugging Face.
- vLLM. (n.d.-a). [Paged Attention design notes](https://docs.vllm.ai/en/stable/design/paged_attention/). Documentation.
- vLLM. (n.d.-b). [Optimization and Tuning](https://docs.vllm.ai/en/stable/configuration/optimization/). Documentation.
- vLLM. (n.d.-c). [Production Metrics](https://docs.vllm.ai/en/stable/usage/metrics/). Documentation.
