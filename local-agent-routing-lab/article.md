# What If Adding More AI Agents Makes Your AI Less Intelligent?

*The science of multi-agent coordination, why teams of small language models sometimes outperform a single agent, and how to build a local AI system that knows when collaboration is worth the cost.*

Imagine running an eight-billion-parameter language model on your laptop. Instead of downloading a larger model, you give the existing model three responsibilities. One instance plans the task. Another executes it. A third reviews the result.

You have not changed the weights. You have changed the computational architecture surrounding them.

Should the system become more capable?

A controlled investigation of 180 agent configurations found that centralized coordination could improve performance on parallelizable financial reasoning, yet multi-agent architectures degraded performance on a sequential planning benchmark. Some configurations lost as much as 70% of the single-agent baseline's performance (Kim et al., 2025).

The same general idea that helps solve one problem can make another problem harder.

To investigate the mechanism, we built a small, reproducible routing simulation. It compares direct execution, three-sample voting, a revision pipeline and an adaptive policy over 12,000 held-out simulated tasks. The adaptive policy achieved 77.06% success versus 74.68% for the fixed pipeline, while using 44.67% fewer modeled calls. These numbers come from explicitly chosen synthetic probabilities, not from running Llama or another language model. The experiment is a way to understand the economics of coordination before measuring them on real models.

The question is no longer simply how to build an agent team. It is how to teach an AI system when not to become a team in the first place.

![Simulated success by task type](figures/quality_by_type.png)

*Figure 1. Four execution strategies in a synthetic experiment. The probabilities are modeling assumptions, not estimated LLM capabilities.*

## Abstract

Agentic inference turns a language model into a component of a larger computational system. Coordination may improve evidence gathering, divide independent work, and permit correction using external feedback, but may also duplicate inference, compress context, and amplify correlated errors. We examine research on agent topology, inference-time scaling, local orchestration, verification and task-dependent architecture selection. We derive simplified models of revision, ensemble correlation, critical-path latency and routing utility. A CPU-only Monte Carlo laboratory illustrates conditional gains under controlled assumptions, and an optional Ollama benchmark provides a starting point for empirical evaluation on local hardware. We distinguish reported external results, analytical examples, synthetic experiments and unexecuted live-model experiments throughout.

## Contents

1. What actually changes when we add an agent?
2. What 600 local executions can and cannot tell us
3. Why the modern scaling literature challenges agent swarms
4. Task complexity is not a scalar
5. The mathematics of additional inference
6. Why verification can make an answer worse
7. Local inference: memory, context and scheduling
8. Communication as an information bottleneck
9. Building the routed architecture
10. Deriving a cost-aware routing policy
11. The reproducible simulation
12. Implementing a local model benchmark
13. Measuring the real system
14. Open research problems and practical conclusions

## 1. What actually changes when we add an agent?

Before comparing architectures, we need to decide what counts as an agent. A language model is a conditional probability distribution over token sequences. An agent is a system that repeatedly uses such a model to select actions, observe results and update state. A workflow is a graph of computations whose control structure may be mostly fixed. A role-specific prompt does not create another learned model, although it can change the distribution of outputs.

A single ReAct agent interleaves model reasoning with environment actions (Yao et al., 2023). It might retrieve a document, inspect a tool response, formulate a follow-up query and eventually produce an answer. That is already a multi-step process. The difference between single-agent and multi-agent execution is therefore not simply one call versus many calls. It is the organization of those calls and the state that flows between them.

A team of agents can use one shared set of weights, multiple model servers or different models altogether. In a sequential workflow, one loaded model can play planner, researcher and reviewer without three copies of its parameters in GPU memory. If roles execute concurrently, they generally need separate request state, but not necessarily separate weights. This distinction matters on consumer hardware.

There are at least four interventions that can be mistaken for collaboration: additional sampling, longer reasoning, access to new evidence and a stronger selection procedure. A system that changes all four cannot establish that communication alone caused its improvement. The experimental comparison must isolate the mechanism of interest.

A useful vocabulary is direct generation, repeated independent generation, sequential revision, role-based decomposition, and parallel exploration with aggregation. Each can be implemented with the same underlying model. They should not be collapsed into two vague categories called single agent and multi-agent.

## 2. What 600 local executions can and cannot tell us

A dataset published on Mendeley Data on September 24, 2026, is particularly relevant to developers who cannot rent large clusters. Hemadharsana S, Midhun S and Aadithya R (2026) collected 600 execution records across 132 tasks and four configurations using quantized Llama 3.1 8B through Ollama. Four Windows laptops were used: all had 16 GB of RAM, with either 2 GB MX550 or 6 GB RTX 3050 GPUs. Paired comparisons were kept on the same machine.

The reported mean gold-fact coverage scores were:

- Single ReAct, LangGraph: 0.194.
- Best-of-N single agent, budget-matched comparison: 0.241.
- Planner–Researcher–Writer, LangGraph: 0.281.
- Planner–Researcher–Writer, CrewAI: 0.280.

The dataset description reports that the CrewAI-minus-Best-of-N contrast changes from −0.164 in the lowest complexity tier to +0.810 in the highest. These are reported contrasts in this particular scoring system, not relative speed or accuracy multipliers. Fewer failures are offered as the major explanation. Crucially, the CrewAI condition recorded no tool calls. Consequently, equivalent tool access in the nominal setup did not mean equivalent tool execution.

These numbers are confirmed from the public dataset description, not independently recomputed from the raw archives. The source warns that earlier machine-level scores preceded a correction. Anyone reanalyzing the study should use the evaluated records, validate checksums and account for the repeated calibration tasks.

The benchmark is intriguing, but it does not compare local agents with a cloud frontier model. It cannot establish cloud parity. A coverage score of 0.280 is not evidence of production-grade reliability. Nor can the comparison uniquely identify a verifier as the causal source of improvement: the published role names are Planner, Researcher and Writer, and the conditions differ in more than an isolated review intervention.

The useful takeaway is a hypothesis worth testing on other workloads: coordination effects may depend strongly on task characteristics. Even the direction of the effect can change.

## 3. Why the modern scaling literature challenges agent swarms

Early work on multi-agent debate showed that exchanging candidate reasoning can improve factual and reasoning tasks in certain settings (Du et al., 2024). AutoGen presented a general programming framework for coordinating conversational agents (Wu et al., 2024). These developments made the design space accessible: instead of training a new model, developers could design a communication protocol around one or more models.

But a protocol that is useful under an unconstrained token budget may be wasteful under a fixed budget.

Kim et al. (2025) compared five topology families across four benchmarks and three model families. Their preprint reports a large relative gain for centralized coordination on financial tasks and degradation across multi-agent variants on PlanCraft. The investigators model coordination efficiency, tool interactions and error propagation, rather than treating agent count as the only independent variable. Their later journal publication is titled *Capable language models can outgrow the benefits of collaboration* (Kim et al., 2026). The empirical transition around a particular single-agent capability level is a property of the investigated settings, not a universal threshold for deployment.

Tran and Kiela (2026) examine a different question: multi-hop reasoning with matched thinking-token budgets. They argue that passing compressed state between agents can waste information available to a unified reasoning process. Their experiments across three model families find that the single-agent alternatives generally match or beat the tested multi-agent systems under their budget controls. They also document difficulties in measuring hidden reasoning tokens, illustrating why apparent parity in a provider's reported usage should be audited.

A November 2026 preprint by Sajjadi Mohammadabadi synthesizes nine studies and 516 configurations. Its budget- or sample-matched comparisons average a negative accuracy difference of 0.042, with substantial methodological qualifications. The study's key contribution for engineering is the insistence on stronger baselines and explicit resource accounting. Its study selection and dependent comparisons limit how confidently the pooled number can generalize. It is not a new randomized trial of 516 independent systems.

Taken together, these works motivate a shift in thinking. More agents are not a unit of capability. They are one way of allocating test-time compute. Whether that allocation is effective depends on the information available, the dependencies among subtasks and the quality of feedback.

## 4. Task complexity is not a scalar

Suppose a user asks a system to analyze ten independent research papers. Each paper can be read separately, and the final answer can combine structured findings. This task has a wide dependency graph. Independent workers can make useful progress without repeatedly exchanging partial reasoning.

Now suppose a user asks for a schedule satisfying ten tightly coupled constraints. A change to the first decision affects the validity of every later decision. Dividing the task across isolated workers may require transmitting the entire partial solution at every step. The task is complex, but not necessarily parallelizable.

Represent a task as a directed acyclic graph G = (V, E). A vertex is an operation, and an edge indicates a dependency. Let W be total work, S the duration of the longest weighted dependency path and m the number of workers. Even an ideal scheduler has runtime at least max(W/m, S). Actual runtime includes queueing, serialization and communication costs.

For example, six independent 10-second subtasks followed by a five-second merge require 65 seconds serially. With three independent workers and perfect scheduling, the workload could complete in 25 seconds. But this requires hardware able to execute the workers concurrently. Six Python agent objects sharing a single saturated GPU do not automatically create six inference devices.

Now replace those independent subtasks with a chain of six dependent operations. The critical path remains 65 seconds regardless of the number of workers. Splitting ownership can add overhead without reducing the dependency path.

Amdahl's law provides a related bound: if fraction a of the original runtime is parallelizable, ideal speedup on m workers is 1 / ((1 − a) + a/m). Agent coordination is more complicated than a classical parallel program because changing the architecture can also change the actual work and its correctness. Nevertheless, the bound is a valuable reminder that parallelizable work, not merely the number of workers, determines latency potential (Amdahl, 1967).

Task routing should use features such as independent evidence sources, dependency depth, ambiguity, context size, tool requirements, reversibility and availability of a verifier. A simple-versus-complex classifier is a useful first approximation, not the final architecture.

## 5. The mathematics of additional inference

Consider a binary task for which a direct response is correct with probability p. If three independent draws have the same correctness probability, a majority vote is correct when exactly two or all three are correct.

P(vote correct) = 3p²(1 − p) + p³ = 3p² − 2p³.

The gain over one draw is p(1 − p)(2p − 1). When p exceeds 0.5, independent voting improves binary accuracy. Below 0.5, it amplifies error. For p = 0.7, the majority succeeds with probability 0.784. For p = 0.4, it succeeds with probability 0.352.

This elementary result helps explain why self-consistency is an important baseline (Wang et al., 2023). It is not an exact formula for open-ended reasoning: wrong answers may disagree with one another, answer normalization may be imperfect and multiple outputs can share systematic errors.

Suppose indicators X_i for correctness have equal mean p and common pairwise correlation rho. The variance of their sample mean is p(1 − p) × [1 + (n − 1)rho] / n. Positive correlation makes the variance reduction smaller than independence would suggest. For n = 10 and rho = 0.5, the effective sample size in this variance calculation is only 10/5.5, or about 1.82. This does not determine the entire majority-vote distribution; it quantifies the limited information in correlated samples.

A team running the same model and reading the same sources may share failure modes. Repeated sampling is still useful, but it should not be mistaken for independent experts. Varying models, partitioning evidence and obtaining external observations may reduce correlated error. Different prompts alone do not guarantee independence.

An oracle that can perfectly select a correct sample if one exists has a different theoretical success rate: 1 − (1 − p)^n under independent draws. That is pass-at-n, not the accuracy of a practical selector. Best-of-N with a learned judge must be evaluated as a system in its own right. Never use the gold answer to choose candidates and report the result as ordinary deployment accuracy.

## 6. Why verification can make an answer worse

The reviewer role is often treated as an unconditional improvement. It is not. Define three probabilities:

- p: the initial candidate is correct.
- r: revision repairs an incorrect candidate.
- d: revision damages a correct candidate.

Then final correctness is p(1 − d) + (1 − p)r. Subtract the original accuracy to obtain:

Gain = (1 − p)r − pd.

For positive r+d, revision improves accuracy if p < r/(r+d). This is a toy model, not a measured threshold for any commercial system. The transition depends on the task and the quality of verification.

Imagine p = 0.92, r = 0.20 and d = 0.12. A reviewer that sometimes corrects mistakes but sometimes changes correct answers yields final accuracy 0.8256. On a harder, independently decomposable problem, assume p = 0.40, r = 0.70 and d = 0.05. Final accuracy becomes 0.80. The same pattern of adding a review stage can be beneficial or harmful because the transition probabilities differ.

![Revision gain](figures/revision.png)

*Figure 2. Analytical gain from revision over a range of initial correctness probabilities and assumed repair/damage rates.*

Self-Refine demonstrated useful iterative feedback on a range of tasks (Madaan et al., 2023), but Huang et al. (2024) found that reasoning without external feedback can deteriorate after self-correction. Kamoi et al. (2024) review the distinction between feedback produced intrinsically by a model and feedback backed by reliable external evidence. These results are compatible: revision is not a single operation with a fixed effect.

In software engineering, a compiler error, failed unit test or reproducible execution trace supplies new information. An unconstrained request to reconsider an answer often does not. A reviewer that consults a source document is also materially different from one that sees only the original draft.

A practical verifier should return specific failed constraints and the evidence used to check them. Keep the original candidate available, limit revision attempts, and use an executable test to prevent unnecessary changes when possible. Never equate an APPROVED string with actual correctness.

## 7. Local inference: memory, context and scheduling

A quantized model's raw weight footprint can be estimated as parameter count times bits per weight divided by eight. Eight billion parameters at four bits occupy four billion bytes, or about 3.73 GiB. Actual quantized formats require scale factors and other metadata; some tensors remain at higher precision. Runtime allocations, activations and context state are additional. GPTQ and AWQ illustrate how weight quantization trades representation accuracy for memory and execution advantages (Frantar et al., 2023; Lin et al., 2024).

Memory is not only model weights. An illustrative uncompressed key-value cache uses approximately 2 × L × H_kv × D × B × T bytes per request, where L is the number of layers, H_kv the KV-head count, D the head width, B bytes per element and T cached tokens. For 32 layers, eight KV heads, head width 128, and two-byte values, this is 131,072 bytes per token. At 8,192 tokens that is 1 GiB for one request, before allocator overhead. Four concurrent independent sequences of that length can therefore require about 4 GiB of cache even when weights are shared. Real cache formats and allocation strategies vary.

This explains why it is misleading to promise that a 7B–9B model will fit comfortably on every 6 GB GPU. A serving runtime might partially offload layers to CPU, reduce context size or quantize the cache. Each choice changes throughput, latency and possibly output quality. PagedAttention addresses allocation inefficiencies in serving many requests (Kwon et al., 2023), but it does not make the underlying cache memory requirement vanish.

Autoregressive decoding often depends heavily on memory traffic. Repeatedly sending a large handoff transcript also introduces prompt processing. For a rough sequential estimate, total time is the sum of input tokens divided by effective prefill throughput, output tokens divided by effective decoding throughput, plus tool and scheduling overhead. This is not a precise hardware model: batching, prefix caching, changing context lengths and GPU utilization affect each term.

The best deployment for a small laptop may be sequential reuse of one model instance rather than simultaneous workers. Parallel logical tasks can still be useful, because they permit independent evidence collection, even if neural inference is scheduled serially. Distinguish logical concurrency from physical concurrency.

## 8. Communication as an information bottleneck

Imagine a planner reads a 30-page specification. It sends a 200-token summary to an executor. The summary accidentally omits one constraint. The executor implements the summary correctly. A reviewer reads only the executor's output and the same incomplete summary. Everyone agrees, yet the result violates the original specification.

In the idealized Markov chain original evidence → handoff → downstream representation, the data processing inequality bounds the information about the original evidence that can be recovered from the downstream representation. If the executor has independent access to the evidence, the Markov assumption no longer describes the whole system. This is exactly why the design of the communication channel matters.

A typed handoff might preserve the original task ID, source references, constraints, action results, unresolved questions and budget. It does not guarantee those fields contain correct information. But it makes omissions and state transitions easier to inspect than a transcript alone.

Cemri et al. (2025) present MAST, a taxonomy of multi-agent failures spanning system specification, alignment among agents and verification or termination. This shifts the debugging focus from the final text to the sequence of interactions. An October 2026 preprint by Pitre et al. analyzes 3,211 failed multi-round trajectories and investigates mechanisms such as consensus errors and failed correction after agents exchange responses. Because the corpus is selected for failure, the category frequencies should not be interpreted as the failure rate of all agent systems.

Communication topology can affect both memory and correctness. Broadcasting every message to all workers may create quadratic message counts in the number of agents per round, depending on how messages are counted. A central aggregator can reduce communication edges, but may become a bottleneck or lose minority evidence. Neither topology is inherently correct. Measure what evidence is preserved.

## 9. Building the routed architecture

A minimal local system can implement a state machine with five logical stages:

1. Route: decide whether direct execution, independent sampling, decomposition or another path is appropriate. Use trusted metadata when available; a classification call itself has a cost.
2. Plan: produce a bounded, typed list of tasks and dependencies. Validate tool names and limits before execution.
3. Execute: run allowed tools and record outputs. Prefer ordinary code for known calculations, filtering and state updates.
4. Verify: check the candidate against original evidence and executable constraints. Preserve both the draft and the review result.
5. Finalize: return the accepted result, an explicit abstention or a request for human confirmation. Never let a revision loop run indefinitely.

In graph form, the route can skip every unnecessary node. A failed check can lead to a bounded repair step. A checkpoint should preserve task state, input versions, evidence and completed actions. Replaying an external side effect requires special handling: an idempotency key or durable execution record should prevent double execution after a restart.

LangGraph is one implementation option; a plain Python state machine is sufficient for the companion lab. A framework can help with durable state and branching, but framework adoption is not itself an intelligence intervention. Compare the exact policies and tool contracts, not the names of the libraries.

There should also be a permission boundary. Local inference does not make arbitrary tool execution safe. Treat generated commands as untrusted proposals, expose read-only tools by default, validate file paths and arguments, and require explicit approval for consequential operations. A verifier's natural-language approval cannot substitute for authorization. The lab uses in-memory records and integer sums only; it never evaluates generated Python code or shell commands.

## 10. Deriving a cost-aware routing policy

Let x be a task's observable features. For strategy a, define q_a(x) as the expected probability of a satisfactory result and c_a(x) as the expected resource cost. A simple utility is U(a|x) = q_a(x) − lambda × c_a(x). Select the feasible strategy with maximum expected utility.

Lambda is a chosen exchange rate between success and resource consumption. It might represent the opportunity cost of GPU time or an application's willingness to pay. In production, include constraints on latency, memory, correctness and authorization. A cheap but inadequate response should not win just because it maximizes an arbitrary scalar score.

For direct versus pipeline execution, the decision is to escalate if q_pipeline − q_direct exceeds lambda × (c_pipeline − c_direct), after including routing overhead where relevant. If a router needs its own model call, that cost can erase savings from avoiding the pipeline. Cheap metadata-based routing can be effective for stable tasks.

A calibrated policy is not a magical oracle. Suppose a workload contains simple and parallel tasks. False escalation wastes resources on simple tasks and can damage their quality. Missed escalation sacrifices quality on parallel tasks. Tune decisions on a separate validation workload, freeze the policy, and test on previously unseen tasks. Do not select the best strategy per test item using its gold label. That computes an unattainable upper bound.

A router also has to adapt when models change. If a new local model becomes much better at direct reasoning, an old policy may send too many requests to review. If a quantization change reduces direct correctness, previous thresholds may become inappropriate. Version routing together with the model and tool schema, and re-evaluate when any changes.

## 11. The reproducible simulation

The offline lab deliberately controls the mechanisms rather than claiming to measure a language model. Each task belongs to one of three equally represented types: simple, parallel and sequential. The assumed (initial correctness, repair probability, damage probability) triples are (0.92, 0.20, 0.12), (0.40, 0.70, 0.05), and (0.65, 0.20, 0.18), respectively. These are chosen pedagogical parameters, not estimates fitted to the laptop benchmark.

For each trial, sample an initial binary correctness event. The pipeline shares that initial candidate and then either preserves, damages or repairs it according to the specified probabilities. Independent three-sample binary voting is a second control. Direct execution has one modeled call, the other fixed strategies three calls. The task-type feature is correct with probability 0.85, otherwise randomly assigned one of the other two categories. We do not charge an extra model call for this feature; a real router may require one.

The validation set contains 6,000 draws using seed 123. For each observed category the policy selects the strategy maximizing mean simulated correctness minus 0.04 times modeled calls. The policy is frozen before the independent 12,000-draw test with seed 999. It selects direct for observed simple and sequential tasks, and the pipeline for observed parallel tasks.

The recorded test results are:

- Direct: 65.80% success, 1.00 calls per task.
- Fixed pipeline: 74.68%, 3.00 calls per task.
- Three-sample voting: 68.13%, 3.00 calls per task.
- Routed: 77.06%, 1.66 calls per task.

The routed policy improves on the fixed pipeline by 2.375 percentage points and reduces modeled calls by about 44.67%. A paired task-level bootstrap with 2,000 resamples gives a percentile interval of approximately +1.76 to +3.03 percentage points. That interval describes Monte Carlo sampling uncertainty in the specified simulation, not uncertainty about real-world model performance or the chosen parameters.

On simple tasks direct correctness is 92.525%, whereas fixed revision achieves 83.275%. Independent voting is stronger at 98.225% but costs three modeled calls. On parallel tasks revision achieves 79.925% versus 38.90% direct. On sequential tasks voting achieves 71.80%, while fixed revision achieves 60.85%. The router prefers cheaper direct execution for the sequential category under its selected utility; it does not always maximize raw accuracy.

![Accuracy and call budget](figures/cost_quality.png)

*Figure 3. The simulated quality/call-count trade-off. A call is an abstract unit, not a measured token count or latency.*

A reader should change the parameters before believing any conclusion about their own system. Try reducing the router's feature accuracy, making the verifier damage rate larger, using a predominantly sequential workload, or increasing the penalty on calls. Add correlated votes using a shared latent error event. Plot the policies for several values of lambda. The point is to discover when routing stops helping, not to tune a synthetic example until it always wins.

## 12. Implementing a local model benchmark

The optional `live.py` implements a concrete read-only task family. Each generated dataset contains twelve records with ID, team, payment status and integer amount. A simple task asks for one known record's amount. A more involved task requests the sum of paid records for a specified team.

The benchmark compares one model response, three samples with plurality voting, a two-call selection/review pipeline with deterministic summation, and routing by the task's known metadata. This is a controlled starting point, not a full ReAct benchmark. The fixed pipeline and voting use different call counts. All receive the same task evidence, and the judge uses the same locally configured model; only the external evaluation code sees gold labels. The reviewed pipeline is allowed to use exact arithmetic, making this a comparison of end-to-end architecture rather than an isolated communication intervention.

The native Ollama chat API supports a JSON schema in the format field. The code requests structured integer answers or lists of integer IDs. Application validation checks that the IDs are unique and exist in the given dataset. It cannot establish that the selection contains exactly the correct records without comparing it against the actual predicate; that is why the experiment retains an independent gold evaluator.

```python
def total(ids, rows):
    return sum(row['amount'] for row in rows
               if row['id'] in ids)
```

The use of integer amounts avoids floating-point ambiguity in this example. A real billing application should use integer minor currency units or decimal arithmetic and explicitly handle rounding rules.

Install the dependencies and run the offline experiments:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python lab.py
python -m unittest -v
```

For live inference, install Ollama and download a supported local model while connected to the network. Choose a model that fits your machine and supports structured output. Disable Ollama cloud features as documented, and test in an isolated or network-restricted environment if offline operation is a requirement. The harness sends only loopback HTTP requests, but a local HTTP address alone does not prove that the server never accesses the cloud.

```bash
ollama list
python live.py --model YOUR_INSTALLED_LOCAL_MODEL --n 20
```

The script writes each result and records reported prompt/output tokens, attempted calls, elapsed seconds and errors. It is syntax checked and its helper functions are tested, but no live Ollama server or GPU was used in preparing this article. Model loading, schema support and latency remain to be measured. The metadata router does not infer arbitrary task complexity from user text.

## 13. Measuring the real system

A convincing evaluation requires a stronger baseline ladder than a single direct call. Compare a one-shot response, a single agent with a longer reasoning budget, multiple independent samples selected without gold labels, an agent with external tools, and the proposed multi-agent policy. Sweep the budgets instead of selecting one favorable comparison point. Record actual model calls, all input and output tokens, tool calls, memory peaks and end-to-end latency. Hidden reasoning usage may be unavailable, so explicitly state which resource is matched.

Use tasks with real dependencies and independently verifiable answers. Stratify by dependency depth, evidence width, tool count and domain. Randomize method order so one method does not systematically benefit from a warmed model or prefix cache. Record runtime and model versions, quantization, context length, sampling parameters and hardware. Repeat across seeds, including deterministic settings where supported, but do not assume temperature zero makes a full environment deterministic.

Gold-fact coverage, exact answer match and completion rate measure different properties. A partially correct report should not count as a completed refund, correct code patch or valid database transaction. For tool-use tasks, evaluate the final environment state and side effects, not just the last message. The τ-bench framework motivates repeated-trial reliability in interactive settings (Yao et al., 2024). A method that succeeds in one of five attempts is materially different from one that succeeds in all five.

Compute cost per completed task as total resource expense divided by successful task count; report failures and abstentions in the denominator policy. On local hardware, electricity is not the only resource expense. Hardware depreciation, idle time, operations and workload capacity matter. Measure wall power rather than equating a GPU's rated power with actual whole-system consumption. Compare with the same task quality and latency targets before calling a local system cheaper than a cloud service.

Agent traces should include input provenance, role, parent step, elapsed time, result schema, errors and budget consumption. Avoid logging sensitive data unnecessarily. A trace should make it possible to locate the first invalid state transition rather than merely count final failures.

## 14. Open research problems and practical conclusions

**Learning the routing policy.** Can we predict the benefit of decomposition without running every architecture on every request? Use cheap features, calibrate uncertainty and measure regret against a feasible reference policy. Evaluate on tasks outside the training domain.

**Reliable verifier design.** When do language-model reviewers provide useful corrections rather than agreement? Separate detection of errors from repair, and measure repair and damage probabilities on held-out correct and incorrect drafts. Test reviewers with intentionally misleading intermediate summaries.

**Information-efficient communication.** Can typed evidence references and compressed handoffs preserve enough context without sending entire transcripts? Measure evidence recall, semantic accuracy, message bytes and latency, not only final task score.

**Adaptive scheduling on consumer hardware.** How should a scheduler allocate context, cache memory and parallel execution when several roles share one GPU? Test physical resource constraints independently from logical agent count. Evaluate the throughput-latency trade-off under concurrent user load.

**Deciding when to stop.** A revision loop that never terminates is not an intelligent system. Estimate the marginal value of another call and compare it with its cost and potential damage. Include explicit abstention and budget limits.

**Benchmark robustness.** Can a policy trained on one class of document tasks transfer to planning or software engineering? A favorable average can hide entire categories of regression. Preserve task-level data and report uncertainty on paired contrasts.

The most interesting opportunity in local agent engineering is not creating a team of five personas on a laptop. It is making inference a programmable resource. A single model with tools, memory and explicit controls can already implement many operations traditionally attributed to teams. Multiple roles are valuable when they add information, isolate independent work or improve measurable feedback.

Sometimes that means a plan and a verifier. Sometimes it means sampling three answers. Sometimes it means running a SQL query without any additional neural generation. Sometimes the correct decision is a single model call.

The architecture should earn its complexity.

## References and further reading

- Amdahl, G. M. (1967). Validity of the single processor approach to achieving large scale computing capabilities. https://doi.org/10.1145/1465482.1465560
- Cemri, M., et al. (2025). Why Do Multi-Agent LLM Systems Fail? NeurIPS. https://arxiv.org/abs/2503.13657
- Du, Y., et al. (2024). Improving Factuality and Reasoning in Language Models through Multiagent Debate. ICML. https://arxiv.org/abs/2305.14325
- Frantar, E., et al. (2023). GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. ICLR. https://arxiv.org/abs/2210.17323
- Hemadharsana S, Midhun S, and Aadithya R (2026). Single and Multi-Agent LLM Orchestration Benchmark 600 Execution Records on Consumer Hardware. Mendeley Data, v1. https://doi.org/10.17632/pmfmnj8rn4.1
- Huang, J., et al. (2024). Large Language Models Cannot Self-Correct Reasoning Yet. ICLR. https://arxiv.org/abs/2310.01798
- Kamoi, R., et al. (2024). When Can LLMs Actually Correct Their Own Mistakes? A Critical Survey of Self-Correction of LLMs. TACL. https://doi.org/10.1162/tacl_a_00713
- Kim, Y., et al. (2025). Towards a Science of Scaling Agent Systems. Preprint. https://arxiv.org/abs/2512.08296
- Kim, Y., et al. (2026). Capable language models can outgrow the benefits of collaboration. Nature Machine Intelligence. https://doi.org/10.1038/s42256-026-01268-y (journal version of related scaling research, not independent replication).
- Kwon, W., et al. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention. SOSP. https://arxiv.org/abs/2309.06180
- Lin, J., et al. (2024). AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration. MLSys. https://arxiv.org/abs/2306.00978
- Madaan, A., et al. (2023). Self-Refine: Iterative Refinement with Self-Feedback. NeurIPS. https://arxiv.org/abs/2303.17651
- Pitre, P., et al. (2026). Understanding Communication Failures in Multi-Agent LLM Systems. Preprint. https://arxiv.org/abs/2610.32060
- Sajjadi Mohammadabadi, S. M. (2026). More Agents, More Samples, or More Thinking? Untangling Coordination, Ensembling, and Test-Time Compute in Multi-Agent LLMs. Preprint. https://arxiv.org/abs/2611.17610
- Tran, D., and Kiela, D. (2026). Single-Agent LLMs Outperform Multi-Agent Systems on Multi-Hop Reasoning Under Equal Thinking Token Budgets. Preprint. https://arxiv.org/abs/2604.02460
- Wang, X., et al. (2023). Self-Consistency Improves Chain of Thought Reasoning in Language Models. ICLR. https://arxiv.org/abs/2203.11171
- Wu, Q., et al. (2024). AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation. COLM. https://arxiv.org/abs/2308.08155
- Yao, S., et al. (2023). ReAct: Synergizing Reasoning and Acting in Language Models. ICLR. https://arxiv.org/abs/2210.03629
- Yao, S., et al. (2024). τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains. https://arxiv.org/abs/2406.12045
- Ollama. API and local-only configuration documentation. https://docs.ollama.com/api and https://docs.ollama.com/faq
- LangGraph. Workflow and agent documentation. https://docs.langchain.com/oss/python/langgraph/overview

*Research integrity: this article uses the published dataset description and selected primary-paper abstracts, full-text HTML sections and official documentation; not every reference was reread in full. The laptop benchmark was not independently reproduced. The simulation was executed using explicit assumptions and is not evidence of LLM performance. The optional local inference benchmark has not been run against an actual model server. AI-assisted draft and implementation require author review before publication.*
