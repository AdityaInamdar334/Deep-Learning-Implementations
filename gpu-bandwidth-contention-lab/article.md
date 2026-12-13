# Two AI Models Share a GPU. Why Does One Suddenly Become Slower?

*Your models fit in memory. Their compute resources are separated. Yet inference slows down. The missing piece is memory bandwidth, and a simple experiment reveals why the speed of resource control matters.*

Imagine serving a language model while a second model processes embeddings in the background. Both fit on the GPU. You might even allocate separate streaming multiprocessors to them. Yet users begin waiting longer for tokens. Nothing has crashed. The bottleneck is not necessarily storage or arithmetic. It can be the rate at which both workloads move data.

Edro, a research system described by Jin et al. (2026), investigates this problem using feedback control of background GPU memory traffic. Its premise connects GPU scheduling with a familiar idea from networking: react to congestion before it overwhelms a latency-sensitive workload.

## 1. Capacity is not bandwidth

Memory capacity tells us how many bytes can reside on a device. Bandwidth tells us how many bytes can move per second. Compute throughput tells us how many operations can execute per second. A GPU can have spare capacity and idle arithmetic units while its memory system is congested.

Think of a warehouse and a factory connected by a road. A bigger warehouse does not widen the road. Two factories may have separate machines but still compete for deliveries.

![Separate compute partitions share a memory system. Conceptual diagram.](results/architecture.png)

Registers, shared memory, caches and external memory form a hierarchy. Data reuse reduces traffic across its slower boundaries. FlashAttention illustrates this principle by reorganizing exact attention to reduce transfers of intermediates (Dao et al., 2022).

## 2. Why decoding can become memory-bound

Consider an eight-billion-parameter dense model stored in BF16. Its weights occupy approximately 16 GB. If a low-batch decoding iteration streams all those weights from memory, a theoretical 3 TB/s bandwidth gives a weight-transfer lower bound of 5.33 ms. At 2 TB/s the bound rises to 8 ms. The corresponding idealized single-sequence rates are 187.5 and 125 tokens/s. These are illustrative ceilings, not benchmark results; cache traffic, computation, synchronization and other overheads are excluded.

The Roofline model (Williams et al., 2009) formalizes this distinction:

**Attainable FLOP/s ≤ min(peak compute, bandwidth × arithmetic intensity).**

Arithmetic intensity is FLOPs divided by bytes transferred across the relevant memory boundary. For a batch of B vectors multiplied by a dense d × d BF16 matrix, the operation count is approximately 2Bd². If weight traffic dominates and weights are reused across the batch, traffic is approximately 2d² bytes. The resulting intensity is approximately B FLOPs/byte. Larger batches can therefore shift the bottleneck toward compute.

![Illustrative Roofline curves with a 1,000 TFLOP/s ceiling.](results/roofline.png)

Prefill processes many prompt tokens together and often offers substantial parameter reuse. Decode at small batch sizes often has lower arithmetic intensity. Neither classification is universal: sequence length, architecture, kernels and cache behavior matter.

## 3. Why separate compute resources are not enough

Streaming multiprocessor partitions can prevent workloads from competing for certain execution units. They need not isolate global memory traffic. A background workload can still consume shared memory-system resources, raising the latency of primary operations.

Edro investigates this distinction in colocated LLM workloads. Its design uses memory-access delay as a contention signal, a GPU-side gate to regulate background memory traffic, and a host-side policy to choose resource configurations. This description follows the preceding article's account of the paper; consult the original preprint for implementation details.

## 4. A lesson from computer networking

Delay-based congestion control, such as TCP Vegas (Brakmo & Peterson, 1995), uses changes in observed delay as evidence of congestion. GPU memory requests are not network packets, but the feedback principle is similar. When a shared resource becomes congested, regulate competing traffic.

A conceptual controller observes memory-access latency L and compares it with a threshold θ. When L exceeds θ, it restricts background traffic. A slower host controller can adjust compute allocation and the threshold. The fast loop reacts to transient demand; the slow loop chooses the operating configuration.

The objective is not simply maximum utilization. It is maximum useful background throughput subject to the primary workload's latency requirement. The original article reports Edro achieving up to 4.3× background throughput under its evaluated constraints. This is a paper-reported claim, not a result of our lab; the preprint was not independently reopened for this revision.

## 5. Our companion experiment

We built two separate experiments. The first measures real tensor-copy completion times. The second measures the behavior of a synthetic adaptive allocation policy. Keeping them separate prevents us from confusing simulated overload with GPU latency.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
python benchmark.py --size 32 --trials 50
python controller.py
python plot_results.py
```

The complete source, raw JSON measurements and figures accompany this article.

### Real device benchmark

The available execution environment was Linux x86-64 with CPU-only PyTorch 2.10.0 and two PyTorch intra-operation threads. We allocated four 32 MiB buffers, warmed up the workload and collected 50 paired trials with alternating measurement order. Each isolated trial performs ten copies. Each interleaved trial performs ten primary and ten background copies. Both paths measure synchronized completion time.

The isolated median was **13.875 ms**. The interleaved median was **32.983 ms**, or approximately **2.38×** the isolated time. This is a combined-work completion ratio, not a primary-workload slowdown. The interleaved path performs twice as many copies, so even a ratio of two would not establish interference. Cache behavior, scheduling and runtime overhead can affect the ratio. No GPU was available; no HBM bandwidth or concurrent GPU slowdown was measured.

The script also runs on CUDA and Apple MPS, but its serial submission benchmark is not a concurrency profiler. A follow-up GPU experiment should use independent streams where supported, matched event timing, verified overlap and profiler memory counters. On Apple Silicon, CPU/GPU unified-memory contention would require a separate carefully controlled experiment.

## 6. Simulating adaptive bandwidth allocation

Our simulator uses 1,000 time steps, normalized capacity 100 and a seeded sinusoidal primary demand with Gaussian noise. A conservative static baseline reserves capacity for the maximum observed primary demand. This baseline has hindsight knowledge of the trace, which favors its ability to avoid overload.

The adaptive policy sees only past observations. At each update, it estimates spare capacity and subtracts a safety margin:

```python
allocation = max(0, 100 - previous_demand - margin)
```

The allocation remains unchanged until the next update. Useful background work is capped at the remaining capacity after serving primary demand. Overload is the positive excess of requested demand over capacity. This model assumes primary priority and does not simulate queues or latency.

![Primary demand and adaptive allocation on the first 240 steps.](results/allocation.png)

## 7. What the experiment actually found

The static policy delivered 17.29 useful background bandwidth units per step, with no overload. Updating every step with a margin of ten delivered 44.25 units, but overload occurred in 6.1% of steps.

Increasing the margin to twenty delivered 34.44 units, approximately 1.99× the static baseline, with overload in one of 1,000 steps. Increasing it to thirty delivered 24.74 units, approximately 43.1% more than static allocation, with no observed overload on this trace.

![Measured simulator output: useful background work at different safety margins.](results/work.png)

The tradeoff is important. Maximizing background throughput alone rewards aggressive allocation. A useful controller must balance throughput with the risk of interfering with primary work.

## 8. Why control frequency matters

Holding the safety margin at ten units, we varied the update interval across 1, 5, 10, 25, 50 and 100 simulation steps. The measured overload frequencies were 6.1%, 11.0%, 15.7%, 26.9%, 34.2% and 44.6%, respectively.

![Measured simulator overload frequency across update intervals and margins.](results/frequency.png)

The slower controller acts on increasingly stale observations. When primary demand rises, a previously safe allocation can become excessive. When demand falls, a previously conservative allocation can leave capacity unused. This is the intuition behind fast feedback control. Our steps have no physical time unit, so these findings cannot establish a microsecond response requirement or an actual GPU latency SLO.

All four automated tests passed, checking deterministic traces, causal allocation, capacity clipping and the static baseline. The results are exploratory: one synthetic trace, not a held-out evaluation across workload families. The safety margins were compared on that same trace.

## 9. Implications for AI infrastructure

A scheduler should distinguish memory capacity, compute demand and bandwidth demand. Logical independence between two workflow nodes does not imply hardware independence. Two models can have no data dependency and still interfere at a shared memory controller.

For interactive serving alongside offline fine-tuning, embeddings or batch inference, monitor tail latency as well as utilization. Quantization, batching and kernel fusion may change both isolated performance and interference with neighboring workloads. Resource-aware scheduling must account for these effects.

## 10. Final thoughts

Sometimes the best way to accelerate a neural network is not to change its architecture. It is to improve how the system supplies data to it. Edro investigates this at the GPU level. Our simulator illustrates the narrower principle that allocation based on recent demand can exploit spare capacity, but only when its responsiveness and safety margin are appropriate.

## References

- Jin, X., Wang, Y., & Yan, F. Y. (2026). *Edro: Microsecond-Scale Memory Bandwidth Control on Shared GPUs*. [Preprint](https://arxiv.org/abs/2612.16178).
- Williams, S., Waterman, A., & Patterson, D. (2009). *Roofline*. [Communications of the ACM](https://doi.org/10.1145/1498765.1498785).
- Brakmo, L. S., & Peterson, L. L. (1995). *TCP Vegas*. [IEEE/ACM Transactions on Networking](https://doi.org/10.1109/49.464716).
- Dao, T., et al. (2022). *FlashAttention*. [arXiv](https://arxiv.org/abs/2205.14135).
- [PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html).
- [PyTorch MPS backend](https://docs.pytorch.org/docs/stable/notes/mps.html).

**Experimental disclosure:** The companion code was executed on a CPU-only Linux environment. Four automated tests passed. The hardware benchmark measures isolated versus interleaved tensor-copy completion, not concurrent GPU interference. The controller results are measured simulation outputs in normalized units, not hardware measurements or a reproduction of Edro. Paper-specific claims and bibliography are retained from the previous draft and require independent source verification before publication.
