# A Million AI Tokens Cost 4 Cents in Electricity. So Why Am I Still Paying for an API?

*The real economics of running LLMs locally: GPU memory bandwidth, quantization, hidden infrastructure costs, and the surprising mathematics of when buying your own GPU actually makes sense.*

Suppose you purchase a workstation equipped with an RTX 4090 for $3,500. You install a quantized seven-billion-parameter model and generate text at an assumed rate of 200 tokens per second.

One million output tokens take 83 minutes. At 350 watts and $0.0851 per kilowatt-hour, the electricity costs just over four cents.

Four cents for a million tokens.

Now change one assumption. Suppose you generate only one million tokens every month. Spread the purchase across three years, and every million tokens carries $97 in hardware expenses alone.

Same machine. Same model. Same electricity price. Completely different economics.

Most discussions about local AI confuse the marginal cost of producing another token with the total cost of owning the infrastructure capable of producing it. More importantly, they assume tokens produced by different models are interchangeable. They are not. One model may need five attempts to solve a problem another solves once. Some generate thousands of additional reasoning tokens. Others return an incorrect answer cheaply.

The question is not merely how much a million tokens cost. **How much does it cost to obtain a result that is actually useful?**

This investigation builds an explicit cost model, connects its parameters to the research on LLM serving and energy efficiency, and provides a reproducible Python laboratory. The numerical scenarios are calculated, not measured on a physical RTX 4090. The comparison is about deployment economics, not an assertion that Mistral 7B matches contemporary frontier models.

![Analytical cost curve](figures/cost_vs_volume.png)

*Figure 1. Calculated ownership costs under two sets of assumptions. Horizontal lines are illustrative effective API price tiers, not claims of equivalent model capability.*

## Contents

1. The economics of unused capacity
2. Why token generation is a hardware problem
3. Quantization and the KV cache
4. Throughput, latency and goodput
5. Deriving the cost model
6. The break-even point and contemporary API prices
7. What idle power, labor and burstiness change
8. Cost per successful task
9. Hybrid inference and routing
10. Energy research and test-time compute
11. How to benchmark your own deployment
12. The companion laboratory and research agenda

## 1. The economics of unused capacity

An API turns a substantial infrastructure investment into a usage-dependent bill. A dedicated workstation reverses that relationship. The purchase is paid even if no one sends requests. That is a risk transfer, not simply a different payment interface.

Imagine a developer processing a few documents daily. Purchasing a dedicated GPU for that workload is economically different from running a continuously occupied document-processing service. Both might observe identical decoding speed. The former pays for idle capacity; the latter distributes fixed expenses across many outputs.

There are at least three decisions that need separate accounting. Buying a new machine solely for inference is a capital investment. Using a machine you already own for spare-time inference may incur mostly incremental electricity, wear and opportunity cost. Renting an hourly GPU substitutes rental payments for ownership while retaining many operational responsibilities. An API usually bundles the infrastructure and much of the serving operation.

A sunk purchase should not be charged again when choosing what to do tomorrow. But a machine that could otherwise be sold or used for paid work has an opportunity cost. Similarly, if an existing GPU is due for replacement, a long-term business plan should account for replacement rather than assuming its capacity will remain free forever.

Our reference scenario is deliberately transparent: a hypothetical $3,500 complete workstation, three-year useful life, zero resale value, 200 output tokens/s, 350 W active power and electricity at $0.0851/kWh. These are scenario inputs inherited from the initial investigation, not verified contemporary retail quotes or measured wall power. NVIDIA specifies 24 GB GDDR6X and 450 W total graphics power for its reference RTX 4090; that board rating is not an inference electricity measurement (NVIDIA, 2026 access).

## 2. Why token generation is a hardware problem

A transformer generates a sequence by repeatedly evaluating conditional distributions. The chain rule says p(x) = ∏ᵢ p(xᵢ | x₁,…,xᵢ₋₁). Causal attention enables each position to depend on its prefix (Vaswani et al., 2017). During inference, two phases have different performance characteristics.

**Prefill** processes the input sequence and builds the key-value cache. Many input positions are available at once, creating relatively large matrix multiplications. **Decode** generates successive output tokens, usually one per sequence per iteration. At batch size one, a large fraction of the model's weights must be read to produce a single token. This often makes memory bandwidth more limiting than peak arithmetic throughput.

A simple roofline-style estimate makes this intuitive. If the effective model weight traffic per decode iteration is W bytes and sustainable memory bandwidth is B bytes/s, the weight-only ceiling is B/W iterations/s. For a 7.2-billion-parameter model, ideal packed 4-bit weights occupy 3.6 GB, before scales, metadata and other tensors. Suppose effective weight traffic is 4.5 GB and bandwidth is 1,008 GB/s, approximately the specified peak of an RTX 4090. The quotient is 224 iterations/s.

This is not a measured speed or universal bound on every implementation. The actual memory traffic includes cache reads, activations and intermediate buffers; effective bandwidth is lower than peak in many kernels. Some weights can be cached or represented differently. The estimate is a useful sanity check on a benchmark, not a replacement for one.

At batch size 16, one weight read may support multiple output tokens. Aggregate throughput can rise substantially while an individual request experiences more latency. Hardware arithmetic, memory traffic, scheduler overhead and sequence lengths determine when that benefit saturates.

Mistral 7B was introduced by Jiang et al. (2023) as an efficient model using grouped-query attention and sliding-window attention in its original design. Do not automatically transfer every property of that original model to every subsequent checkpoint or runtime. Inspect the exact configuration used for deployment.

A commercial hosting vendor, GIGAGPU (2026), reports 215 tokens/s for FP8 and 240 tokens/s for AWQ-Marlin in its RTX 4090 Mistral benchmark, along with higher aggregate throughput under batching. Those results motivate our scenario, but are not independently reproduced here. The vendor has a commercial interest and the benchmark configuration matters. We choose 200 tokens/s as an illustrative baseline, not a guarantee or a proven conservative rate. A slower runtime can change the answer dramatically.

## 3. Quantization is not merely a smaller download

At FP16, 7.2 billion parameters consume approximately 14.4 GB of raw weight storage. At ideal four-bit precision they consume 3.6 GB. Actual allocations include quantization metadata, tensors kept at higher precision, temporary workspace and the cache.

Consider groupwise affine quantization: a group of real-valued weights is approximated by a scale multiplied by integer codes, optionally with a zero-point correction. Choosing those scales and codes affects the error in the model's computation. A uniform reduction of precision does not imply uniform degradation across layers, tasks or input distributions.

GPTQ uses approximate second-order information to guide post-training weight compression (Frantar et al., 2023). AWQ identifies sensitive weights using activation information and rescales channels to reduce quantization error (Lin et al., 2024). These methods are motivated by the fact that errors in different weights need not matter equally for model outputs. A kernel must also exploit the representation efficiently. A quantized checkpoint alone does not guarantee a speedup if unpacking, dequantization or unsupported operations dominate.

The other major memory consumer is the KV cache. In a dense transformer with L layers, Hkv key/value heads, head dimension D, T cached positions, B sequences and s bytes per cached element, an idealized cache size is:

**KV bytes = 2 × L × Hkv × D × T × B × s.**

The factor two accounts for keys and values. As an illustrative architecture, take 32 layers, eight KV heads, dimension 128 and FP16 cache elements. Each cached position consumes 131,072 bytes, or 128 KiB. An 8,192-token sequence consumes approximately 1 GiB; a 32,768-token sequence consumes 4 GiB. Eight independent sequences of the latter length would exceed 24 GB before adding weights, unless the runtime reduces cache memory through sharing, windowing, compression or other strategies.

This explains why weight quantization cannot solve every memory problem. Longer conversations and concurrent users can consume the memory that quantization freed. Grouped-query attention reduces the number of distinct KV heads compared with conventional multi-head attention; it does not eliminate the growth in cache requirements with retained sequence length (Ainslie et al., 2023).

FlashAttention improves attention computation by reducing costly memory movement through tiling (Dao et al., 2022). PagedAttention addresses another source of inefficiency: variable-length sequences whose KV buffers otherwise waste memory through allocation and fragmentation (Kwon et al., 2023). The vLLM paper draws an analogy with paging in operating systems. By organizing the cache into blocks, the serving system can admit more sequences within its memory budget and share suitable prefixes. These optimizations interact with the model architecture and the actual workload.

Quality must be tested separately. A small change in average perplexity does not establish equivalent extraction accuracy, valid JSON rates, code correctness or rare-case reliability. Measure the chosen quantization against a higher-precision version and against the relevant API baseline on the same held-out tasks. No universal quality penalty is assumed in our cost model.

## 4. Throughput is not latency, and latency is not goodput

The fastest benchmark in a vendor's chart may be the wrong number for a deployment. We need several quantities: time to first visible token (TTFT), time per output token (TPOT), aggregate generated tokens per second, request completion latency and the fraction of requests that meet their service objectives.

A batch can improve aggregate throughput without improving the experience of an individual user. For example, a hypothetical engine serving 16 simultaneous streams at 60 tokens/s each delivers 960 tokens/s aggregate. That does not mean a single customer receives 960 tokens/s. Conversely, a dedicated interactive stream at 200 tokens/s can be fast for one user but leave the system's batch capacity unused.

Sarathi-Serve (Agrawal et al., 2024) investigates the interaction of prompt processing and decoding. Large prefills can interfere with ongoing generation; chunking prefills and constructing batches that avoid interrupting decode work helps manage the throughput-latency trade-off. DistServe (Zhong et al., 2024) takes a different approach by separating prefill and decoding onto different resources, allowing the two phases to be optimized for their distinct service requirements. A single consumer GPU cannot necessarily reproduce the advantages of that distributed architecture, but the design motivation remains relevant.

Goodput is the rate of useful service completions satisfying defined requirements, rather than all computation performed. If a system completes 100 requests per second but only 70 meet latency and correctness requirements, it delivers 70 acceptable requests per second under that definition. Buying hardware based on raw throughput rather than service-level goodput can therefore underestimate the number of GPUs needed.

A simple queueing example illustrates burstiness. In an idealized M/M/1 queue, mean time in the system is 1/(μ−λ), where μ is service rate and λ arrival rate. With μ=10 requests/s, λ=5 gives 0.2 seconds; λ=9.5 gives 2 seconds. Real LLM serving violates many assumptions of this model, including independent exponential service times and a single fixed service rate. Continuous batching and variable prompt lengths make it much more complicated. The point is that latency often worsens nonlinearly near saturation. Full theoretical utilization is rarely a sensible interactive capacity target.

## 5. Deriving the cost model

Use millions of output tokens as the volume unit. Let V be monthly output volume in millions; H purchase price; R resale value; Y useful life in years; e electricity in dollars/kWh; P active watts; and r decode tokens/s.

The time for a million tokens is 1,000,000/(3,600r) hours. At r=200 this is 1.3889 hours. Electricity is therefore:

**Energy cost per million = (P/1,000) × e × 1,000,000/(3,600r).**

Substituting 350 W and $0.0851/kWh gives $0.041368 per million. The energy is 0.4861 kWh per million, equivalent to 1.75 joules per token under these assumptions. This is an active-power scenario, not a measurement of energy across a complete serving system.

Monthly depreciation on a straight-line basis is (H−R)/(12Y), or $97.2222. The simplified monthly cost becomes $97.2222 + $0.041368 × V. Divide by V to obtain the ownership cost per million output tokens. The fixed-cost term falls hyperbolically, while variable electricity remains constant in this model.

If the workstation generates one million tokens each month, the combined unit cost is $97.26. At ten million, $9.76. At fifty million, $1.99. At 120 million, $0.85. Notice that 120 million tokens a month requires about 167 active hours, not continuous utilization. Calling this full utilization would be misleading: it is roughly 23% of a 730-hour month at the assumed speed.

At 200 tokens/s and 730 hours per month, the absolute simplified capacity is 525.6 million output tokens. This ignores prefill, loading, downtime, scheduling and latency headroom. It is an upper capacity within the assumed constant-rate model, not a realistic service-level guarantee.

### Add prompt processing and idle power

Let k be input tokens per output token and r_p prefill tokens/s. An approximate serial service time per million outputs is:

**h = (1,000,000/3,600) × (1/r + k/r_p).**

This approximation is deliberately simple. Actual serving can overlap work, batch requests and reuse prefixes. If you measure effective output throughput over a representative workload including prefill, use that measured rate and avoid charging the prefill time twice.

Let P_i be idle watts, P_a active watts, T online hours/month, c an overhead multiplier and M monthly maintenance/operations expense. Assume the system is online for T hours, with hV active hours. Its energy bill is e × c × [P_i T + (P_a−P_i)hV]/1,000. Consequently:

**F = (H−R)/(12Y) + M + e × c × P_i × T/1,000.**

**m = e × c × (P_a−P_i) × h/1,000.**

**Monthly local cost = F + mV, subject to hV ≤ T.**

This accounting avoids charging idle electricity twice. If active power is measured at the wall, it already includes PSU losses and internal fans. Do not add them again. The overhead multiplier is for genuinely additional external cooling or power infrastructure. For a home system it may be one; for a data center a facility-level multiplier may be appropriate if the measurement boundary is defined consistently.

The second scenario in our lab uses hypothetical 450 W active wall power, 70 W idle, $100/month operations, overhead 1.1, two input tokens per output and 5,000 input tokens/s. This yields fixed monthly expenses of $202.01, incremental cost $0.05336 per million outputs and theoretical capacity 486.67 million. These are sensitivity assumptions, not empirical claims about typical RTX 4090 systems.

## 6. Deriving the break-even point

Let A be the effective API price per million output tokens, including any input costs represented in that unit. Cloud monthly spend is AV. Equating the two costs gives F + mV = AV, or:

**V* = F/(A−m).**

A positive finite crossover requires A > m. A practical crossover additionally requires V* not to exceed local capacity. If A ≤ m, a dedicated purchase with positive fixed expenses cannot win in this simplified model. If the crossover exceeds the throughput capacity, the proposed single machine cannot reach it. Adding more machines increases both fixed expenses and capacity, so it is not valid to extrapolate the single-machine cost curve indefinitely.

In the original simplified scenario, an API price of $10 per million output tokens produces a break-even at 9.76 million monthly output tokens. At $2, it rises to 49.64 million. At $0.50, it rises to 211.98 million. At $0.25 it is 466 million, close to the idealized capacity. In the always-on scenario, the $10 crossover becomes 20.31 million, the $2 crossover becomes 103.77 million, and the $0.25 crossover is infeasible within the capacity limit.

![Calculated break-even thresholds](figures/break_even.png)

*Figure 2. Crossovers at several hypothetical effective cloud price tiers. N/A indicates no feasible single-machine crossing under the modeled capacity.*

The older GPT-4 price anchor in the initial draft is useful historically but should not be the sole comparison in 2026. OpenAI's pricing documentation consulted on December 2, 2026 lists standard short-context GPT-6.2 Sol at $2 input and $10 output per million, and GPT-6.2 Astra at $8 input and $40 output per million; the batch listing shows $1/$5 and $4/$20 respectively. The page also lists GPT-6 Luna in the Flex tier at $0.05 input and $0.25 output, where available. Flex is being wound down according to the page, so it should not be assumed to remain available over a three-year ownership horizon. Rates are a dated snapshot, not a guarantee of availability or future prices. Compare actual service tiers and account access, not just model names (OpenAI, 2026).

A more general API cost expression uses input price I, output price O, cached input price Ic, fraction f of input reads eligible for caching, and k input tokens per output:

**A = O + k[(1−f)I + fIc].**

For example, using hypothetical $1 input, $5 output, $0.10 cached reads and two input tokens per output, A is $7 without caching or $6.10 at a 50% eligible hit rate. Some providers charge cache creation, storage, tools, reasoning tokens or other fees; include those separately. Cached read eligibility and pricing depend on the provider and request structure.

Crucially, different tokenizers may encode identical documents into different token counts. The expression assumes a common output-volume accounting unit. For a fair cross-model comparison, estimate the actual bill for each model on the same requests, using its own tokenizer, generated length and billed hidden reasoning tokens. Do not assume that one million tokens from every model represents the same work.

## 7. The hidden expenses that change the decision

**Hardware lifetime and resale.** Straight-line amortization is a useful first approximation, not a cash-flow valuation. A workstation may retain resale value or become obsolete earlier than expected. A discounted cash-flow model compares the upfront investment with discounted savings over time and discounted resale. Financing cost, taxes and depreciation rules can alter real business decisions. Our simple model excludes them.

**Idle power and external cooling.** An always-on server consumes energy without generating tokens. An on-demand workstation may instead sleep or shut down, reducing idle costs but introducing startup latency. Ambient conditions can affect thermal behavior, but no universal percentage of cooling expense or throttling is assumed here. Measure the whole system at the actual installation site.

**Operations.** Driver updates, security patches, monitoring, failed disks, model upgrades and troubleshooting consume time. Even two hours monthly at a $50 opportunity cost adds $100. For a developer using a machine for learning, this work may itself be valuable; for a production service, the same labor is an expense. Cloud APIs also require application integration, evaluation, monitoring and incident response, so compare the incremental operational difference instead of assuming the cloud is entirely hands-off.

**Peak demand.** Imagine 20 million tokens spread evenly across the month versus the same tokens requested within two hours. At 200 tokens/s the latter would need almost 28 active GPU hours, which cannot fit in two hours on one GPU. Identical monthly volume does not imply identical infrastructure. Rental or API overflow can be valuable even when ownership is cheaper for predictable demand. For a rented GPU charging d dollars/hour at an effective 200 tokens/s, the compute charge is 1.3889d dollars per million outputs, before idle rental, storage and other fees.

**The next generation of hardware and APIs.** The relevant comparison is not necessarily against today's rate for three years. Price reductions, model improvements, longer contexts and new workloads can all shift the economics. Test several future price paths rather than claiming an exact universal payback date.

![Speed sensitivity](figures/speed_energy.png)

*Figure 3. Sensitivity of incremental energy cost to assumed decode speed at fixed power and prefill ratio. This is a calculated curve, not a physical GPU benchmark.*

## 8. The correct unit is cost per successful task

Suppose we are extracting structured fields from invoices. Model A returns JSON for a cent, but some fields are incorrect. Model B costs more per request but makes fewer mistakes. A token price comparison has no way to express that difference.

For N attempted tasks, define successful outcomes by a frozen rubric. The empirical cost per success is total spend divided by the count of successful tasks. For homogeneous attempts with average cost C and success probability p, the long-run ratio is approximately C/p. This does not mean some individual tokens are correct and others incorrect; success is defined at the task level. Include failed requests, timeouts, verification, retries and human correction in the numerator.

A toy example: suppose local attempts cost $0.001 and succeed 70% of the time, while cloud attempts cost $0.01 and succeed 95%. The ratios are about $0.00143 and $0.01053. If the local system instead succeeds 5% of the time, its ratio becomes $0.02 and exceeds the cloud figure. These probabilities are invented to explain the arithmetic, not measured Mistral or OpenAI accuracy.

With independent repeated attempts, the probability of at least one success in n tries is 1−(1−p)^n. Real errors are often correlated, and repeated attempts may fail for the same reason. Furthermore, you need a reliable way to identify success. A model that repeats an incorrect answer confidently is not made reliable by dividing its token price by a hypothetical accuracy number.

The graph below uses equal output length as an explicit simplifying assumption. For real workloads, measure per-task cost directly. A cheap model producing twice the output or repeatedly calling tools may be more expensive than its per-token price suggests.

![Quality-adjusted sensitivity](figures/quality.png)

*Figure 4. Hypothetical success-probability sensitivity at fixed output length and 50 million monthly output tokens. No model accuracy is measured.*

A robust evaluation should distinguish schema validity, factual correctness, constraint satisfaction and task completion. A code agent should be evaluated against tests and relevant specifications, not whether its response sounds plausible. For extraction, evaluate field-level precision/recall as well as document-level success. For summarization, evaluate omissions and factual errors. Report task difficulty slices and latency distributions. A single benchmark average can hide exactly the failure modes that make a deployment uneconomical.

## 9. A hybrid architecture may beat the binary choice

The most interesting conclusion is not that one should always buy a GPU or always pay for APIs. A system can route requests according to difficulty, privacy requirements and latency budgets.

FrugalGPT (Chen et al., 2023) explores cascades of language models to trade cost against prediction quality. RouteLLM (Ong et al., 2024) studies learned routing using preference data. Both motivate testing whether simpler requests can be handled by a cheaper model and expensive models reserved for cases where their capabilities are valuable. Neither guarantees that a router trained on one benchmark will transfer to your application.

Consider a local-first cascade. Let a be the fraction of requests accepted locally, q the precision among accepted local responses, and s the conditional success probability of the cloud fallback on rejected requests. Let Cl, Cv and Cc be local, verification and fallback costs per request. The expected cost is Cl+Cv+(1−a)Cc, and the expected success probability is aq+(1−a)s.

For the illustrative assumptions Cl=$0.001, Cv=$0.0005, Cc=$0.01, a=0.7, q=0.98 and s=0.95, cost is $0.0045 and success is 97.1%. The cost per success is $0.00463. A cloud-only baseline with 95% success costs $0.01053 per success. This example shows why acceptance precision matters more than merely maximizing the number of locally handled requests. It is not an empirical result, and fallback success on hard rejected requests may be substantially lower than cloud accuracy across the entire population.

![Cascade sensitivity](figures/cascade.png)

*Figure 5. Illustrative cascade cost as local acceptance changes while the assumed conditional success rates remain fixed. In practice, acceptance precision and fallback difficulty usually change with the threshold.*

Build a router with a validation dataset, choose thresholds there, and evaluate on held-out tasks. Track the cost-quality Pareto frontier: a configuration is dominated if another offers at least as much quality at lower cost. A threshold that looks optimal on average may be unacceptable for high-risk tasks. For privacy-restricted inputs, cloud fallback may not be permitted at all. Local operation helps control data flows only if telemetry, tools, logs and network access are also configured appropriately.

Agentic workloads make the problem more complex. Every tool call may append new evidence to the context, and every model call may produce additional hidden or visible output. A cheap single call may initiate a costly sequence. A routing system should track the expected total remaining task cost, not only the next call's posted price.

## 10. What current research says about inference energy

Energy per token is not a physical constant. It depends on the model, hardware, context, batch size, precision, serving system and amount of idle capacity assigned to the workload.

Yang and Armour (October 2026) report direct energy measurements across 86 open-weight checkpoints, seven benchmarks and six hardware platforms. Their preprint reports that many tested configurations use substantially more energy than alternatives with at least comparable scores. It also finds that generated token counts sometimes rank model energy usage incorrectly. This reinforces the need to pair capability evaluation with actual energy measurements rather than assuming token count is sufficient. The reported findings apply to the tested workloads and settings, not every deployment.

Pizzini Cavagna et al. (November 2026) develop the SIMPLE analytical energy model, separating prompt processing, next-token computation and KV-cache effects. Their preprint evaluates its predictions on H100 traces and discusses the nonlinear effect of sequence growth. An important implication for our analysis is that a constant per-token rate can become inadequate for long-context reasoning or multi-call agents. The paper's calibrated coefficients cannot simply be transplanted onto consumer hardware without validation.

There is also a distinction between energy efficiency and carbon intensity. Energy is measured in kWh; operational emissions depend on when and where electricity is generated. Embodied emissions from manufacturing hardware are yet another quantity. Cheap electricity is not necessarily low-carbon electricity. An API's price is not a disclosure of its energy cost: prices also incorporate capacity planning, infrastructure, commercial strategy and product design. Our accounting is financial, and we do not infer a provider's profit margin or environmental footprint from its retail price.

Speculative decoding offers an additional engineering lever. A draft model proposes tokens and the target model verifies them in parallel; with the appropriate correction procedure, the output distribution can be preserved (Leviathan et al., 2023). The benefit depends on acceptance rates, draft overhead, hardware and batch behavior. It is another reminder that a model's weights alone do not determine its serving cost.

## 11. Measure your own workload before buying hardware

A useful benchmark records the checkpoint revision, quantization format, tokenizer, runtime version, driver, GPU power limit, context length and cache policy. Establish separate cold and warm runs. Use actual prompts from a representative workload with sensitive content removed. Run several concurrency levels and report aggregate output throughput and latency percentiles. Keep failures in the results. Record actual output token counts rather than multiplying maximum output length by request count.

For a physical energy measurement, connect a suitable whole-system power meter and integrate measured watts over elapsed time. If sampling power periodically, approximate the integral using a numerical method such as trapezoidal integration. Divide the total energy by successful task count or by the relevant token count. Board-level telemetry from NVIDIA management tools can help isolate the GPU, but it excludes other system components and may miss fast variations. Measure idle power separately, and state the measurement boundary.

An OpenAI-compatible local endpoint is a convenient way to compare inference engines. The companion script sends streaming requests, records arrival of the first visible text chunk, elapsed time and server-reported usage. A stream chunk is not necessarily one token; exact inter-token latency cannot be inferred from arbitrary chunk boundaries. The harness therefore does not mislabel chunk timing as token-level measurements. Its repeated prompt workload represents a warm-cache test, not a production trace.

```bash
python throughput_benchmark.py --model your-local-model --base-url http://localhost:8000/v1 --concurrency 1
python throughput_benchmark.py --model your-local-model --base-url http://localhost:8000/v1 --concurrency 8
```

The live harness requires a compatible running server that reports streaming usage. It has been syntax checked, not run against a live GPU. The cost calculations, plots and unit tests were actually executed.

## 12. Build the companion laboratory

The repository starts with a small dataclass that holds the assumptions. It exposes capacity, fixed expense, incremental expense, total monthly cost and a capacity-aware break-even calculation. The implementation deliberately returns no crossing if the implied volume exceeds the machine's theoretical capacity.

```python
from cost_model import System
from dataclasses import replace

base = System()
print(base.unit(10))
print(base.breakeven(10))

always_on = replace(
    base, active_w=450, idle_w=70,
    maintenance=100, overhead=1.1,
    input_per_output=2
)
print(always_on.breakeven(10))
```

The results are 9.76359 dollars per million at ten million monthly outputs, a 9.76261-million break-even in the simplified system, and a 20.30893-million break-even in the always-on system. All numbers use the stated inputs.

Run the analytical experiment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python analyze.py
python -m unittest -v
```

The JSON file records the scenario calculations. The five plots visualize utilization, feasible crossovers, quality-adjusted cost, model routing and throughput sensitivity. Six unit tests validate the energy calculation, break-even equality, infeasible crossover handling, capacity validation, cache price and cascade probability. They do not establish the validity of our assumptions on real hardware.

### Research exercises

First, measure the same model on different quantization formats and plot task success against wall energy. Second, hold precision fixed and sweep concurrency while enforcing a p95 latency requirement; estimate the service-level capacity rather than maximum throughput. Third, compare short extraction requests with long reasoning requests while recording input, output and billed reasoning tokens. Fourth, simulate demand with a recorded arrival trace and decide how much base capacity to own versus rent on demand. Fifth, benchmark a local-first cascade, selecting the acceptance threshold on validation tasks and reporting results on a held-out set. Finally, change the assumed API price over the useful life of the workstation and compare discounted total costs, including resale and maintenance.

These are proposed extensions, not completed hardware experiments. They would make a strong systems-research project because they investigate the interactions among model quality, scheduling and economics rather than publishing one isolated speed measurement.

## Conclusion

The four-cent calculation is mathematically correct under its stated assumptions. It is also incomplete as a purchasing decision. The cost of local inference depends on capacity utilization, fixed expenses, input processing, hardware efficiency and the quality of completed work. The cost of cloud inference depends on the actual model, service tier, cache eligibility, output length and additional charges.

If you already own a suitable machine and the workload fits a small model, incremental local inference can be attractive even at modest volume. If you need to purchase dedicated hardware for occasional tasks, an inexpensive API may be cheaper. If you operate a predictable high-volume service, ownership or rental can become compelling. And if tasks vary significantly in difficulty, routing may outperform either extreme.

The practical advice is simple: measure your workload, establish a quality requirement, estimate realistic capacity, and compare the cost per successful result. Only then decide where inference belongs.

## References and further reading

- Agrawal et al. (2024). [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://arxiv.org/abs/2403.02310).
- Ainslie et al. (2023). [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245).
- Chen et al. (2023). [FrugalGPT](https://arxiv.org/abs/2305.05176).
- Dao et al. (2022). [FlashAttention](https://arxiv.org/abs/2205.14135).
- Frantar et al. (2023). [GPTQ](https://arxiv.org/abs/2210.17323).
- GIGAGPU (2026). [RTX 4090 Mistral 7B benchmark](https://gigagpu.com/rtx-4090-24gb-mistral-7b-benchmark/). Commercial third-party benchmark, not independent replication.
- Jiang et al. (2023). [Mistral 7B](https://arxiv.org/abs/2310.06825).
- Kwon et al. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180).
- Leviathan et al. (2023). [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192).
- Lin et al. (2024). [AWQ](https://arxiv.org/abs/2306.00978).
- NVIDIA. [GeForce RTX 4090 specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/). Accessed December 2, 2026.
- Ong et al. (2024). [RouteLLM](https://arxiv.org/abs/2406.18665).
- OpenAI. [API pricing](https://developers.openai.com/api/docs/pricing). Accessed December 2, 2026.
- Pizzini Cavagna et al. (2026). [The SIMPLE Law for Energy Cost of LLM Inference](https://arxiv.org/abs/2611.03330). Preprint.
- Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Yang and Armour (2026). [Measuring the Inference Energy Efficiency of Open-Weight LLMs across Benchmarks, Reasoning Modes, and Hardware](https://arxiv.org/abs/2610.14389). Preprint.
- Zhong et al. (2024). [DistServe](https://arxiv.org/abs/2401.09670).
- U.S. Energy Information Administration. [Electric Power Monthly](https://www.eia.gov/electricity/monthly/). Resource for replacing the illustrative electricity rate with an appropriate local tariff.

*Research integrity: AI-assisted analytical draft and code, for author review. Selected primary research pages and abstracts were consulted, not every full paper. All plotted values are analytical scenarios; no physical GPU measurements or comparative accuracy evaluations were conducted. The hardware price, electricity tariff and power assumptions are illustrative. API prices were checked on the stated access date and can change. The lab is not financial advice.*
