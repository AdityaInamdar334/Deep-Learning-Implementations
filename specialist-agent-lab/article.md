# Your AI Agent Might Be Failing Because You Gave It Too Many Tools

*Why context isolation, dynamic tool selection and typed handoffs can improve the reliability of small language models, and how to build a specialized local agent team without upgrading your model.*

Imagine building an AI research assistant. You give it a search engine, a document reader, a calculator, a Python environment and a database connector. Every new capability should make it more useful. Then you add a handful of tools for formatting, validation and writing. The assistant can now do considerably more, but it also has considerably more opportunities to choose the wrong action.

A request to read a paper becomes a decision between searching for one, opening a local document, querying a database and searching previous notes. When the assistant moves from research to analysis, the conversation still contains every search result and abandoned attempt. When it starts writing, it may encounter the trace of an unsuccessful calculation alongside the successful result.

The weights have not changed. The information presented to those weights has.

I built a small computational experiment to isolate one part of this problem. A synthetic selector was given twelve competing tool scores. Choosing the largest score selected the correct tool 56.78% of the time. Restricting the candidates to the correct specialist's four tools increased selection accuracy to 68.97%.

But that second experiment gave the system information it would not ordinarily have: the correct specialist. When I replaced perfect routing with a noisy classifier, accuracy fell to 59.68%. Allowing the two most likely specialists increased it slightly to 60.21%.

The experiment does not measure an actual language model. It deliberately isolates the statistical competition between candidates and the risk of excluding the correct one. That distinction is precisely what makes it useful: the benefit of restricting an agent's environment depends on whether we can restrict it intelligently.

![Synthetic tool selection by catalog size](figures/tool_selection.png)

*Figure 1. Executed simulation of candidate competition. These curves are generated from explicit Gaussian score assumptions, not from observed LLM outputs.*

Research on long-context language models, large-scale tool retrieval and agent collaboration is now approaching this problem from several directions. The emerging idea is not to make every model an expert in everything. It is to design the environment around the model so that it has the right information, the right tools and a clear definition of what it is supposed to accomplish.

That is the subject of this article.

---

## Abstract

We study tool discovery and context management as distinct sources of failure in tool-augmented language models. We derive a simple statistical model of candidate competition, examine the recall-selection trade-off introduced by hierarchical routing, and connect bounded context, typed handoffs and capability enforcement to modular software engineering. We review selected foundational and contemporary work on tool learning, retrieval, long-context utilization and agent coordination. A reproducible CPU simulation compares four selection strategies across catalogs of six to forty-eight tools, and a small executable workflow demonstrates independently validated research, arithmetic and reporting receipts. An optional local Ollama benchmark measures actual tool selection with a fixed model. The simulation supports conditional claims about architectural trade-offs under specified assumptions, not empirical claims of improved LLM accuracy.

## Contents

1. The hidden classification problem inside every tool call
2. Why candidate competition becomes difficult
3. What tool-retrieval research actually establishes
4. Context length is not context understanding
5. The cost of carrying an entire conversation
6. Three coordination patterns and a simpler alternative
7. Designing a router that knows when to widen its search
8. Typed handoffs as intermediate representations
9. Building a local specialist workflow
10. Memory and latency on consumer hardware
11. The controlled experiment and its results
12. Evaluation, security and termination
13. The research frontier
14. Reproducible implementation and research exercises
15. Conclusion and references

---

## 1. The hidden classification problem inside every tool call

A tool-using language model is not merely predicting a response. It is deciding whether to act, which capability to invoke, which arguments to provide and how to interpret the resulting observation. ReAct (Yao et al., 2023) made this interaction between reasoning and external actions a central architectural pattern. Toolformer (Schick et al., 2023) studied how language models could learn to invoke APIs through self-supervised training. Both help explain why integrating tools is more than inserting documentation into a prompt.

Consider an application with a catalog T containing N tools. At interaction step i, the model observes the request q, a state representation s_i and descriptions D of the available tools. We can describe its decision distribution as:

P(tool, arguments | q, s_i, D)

This notation hides at least four independent engineering problems. Discovery must find tools relevant to the task. Selection must distinguish the intended operation from related but inappropriate ones. Argument generation must satisfy an executable contract. Finally, execution and interpretation must produce a useful state transition.

A valid function call is not necessarily a correct function call. A correctly chosen function with an invalid customer identifier may fail. A correctly executed query against the wrong tenant can be a security incident. A successful call may return stale data. Any evaluation that measures only whether the model produced valid JSON misses the other operations.

Gorilla (Patil et al., 2023) explores API calling with retrieved documentation; ToolLLM (Qin et al., 2024) builds a large tool-learning dataset using real-world APIs and includes an API retriever. These systems motivate a fundamental distinction: an API can be registered in an application without its complete definition being present in every inference request.

The appropriate analogy is a software library. A Python programmer does not need to read every function in NumPy to compute a mean. An application can dynamically select and import the relevant functionality. An agent runtime can similarly provide a discovery mechanism and expose a bounded set of usable capabilities. The model's context becomes a working set rather than a complete inventory.

There is no universal ten-tool wall. Twelve tools with distinct descriptions may be easier to distinguish than four nearly identical tools. The model, tool names, documentation, arguments, order, task distribution and evaluation protocol all matter. The original question should be replaced with a measurable one: what happens to candidate recall, conditional selection accuracy and task success as we change the catalog for this workload?

## 2. Why candidate competition becomes difficult

Let the correct tool have a scalar score S*. Suppose the N−1 incorrect tools have independent, identically distributed scores with cumulative distribution function F. A selector returns the tool with the maximum score. Conditional on the correct score s, the probability that every distractor scores below it is F(s) raised to the power N−1.

**P(correct | S* = s) = F(s)^(N−1)**

Averaging over the distribution of the correct tool gives:

**P(correct) = E[F(S*)^(N−1)]**

Under these assumptions, adding distractors cannot improve selection. If a distractor has even a small probability of outscoring the correct tool, the chance that at least one does so increases with the number of distractors.

This is an order-statistics argument, not a theory of transformer cognition. Real tools are not independent and their scores are not necessarily identically distributed. Adding candidates may even change the model's representation of the correct tool. Nevertheless, the model identifies an important mechanism: a larger choice set can make a fixed selector less successful without reducing the quality of its underlying evidence.

There is another consequence. If the selector is completely uninformative and all scores are exchangeable, random top-one accuracy is 1/N. Comparisons across catalog sizes should account for this changing baseline. It is useful to report absolute accuracy, candidate recall, error classes and conditional accuracy rather than treating one number as a complete account of competence.

Suppose a system has twelve tools partitioned into research, analysis and writing, four tools each. Perfect routing removes eight distractors. But tools inside the same category may be more similar to each other. Removing irrelevant categories may produce little benefit if the remaining ambiguity is between reading a PDF and reading an HTML document. A useful architecture must consider semantic overlap within a category as well as the number of categories.

Our simulation captures that distinction by giving same-role distractors a higher mean score than unrelated distractors. It is not a fitted model of any LLM. It is an explicit hypothesis about noisy candidate competition that readers can change and test.

## 3. What tool-retrieval research actually establishes

### From API documentation to large capability catalogs

ToolLLM (Qin et al., 2024) demonstrates the importance of learning to operate over a large API collection rather than a hand-curated list of a few functions. A retriever narrows the space before reasoning and execution. This arrangement resembles retrieval-augmented generation, except the retrieved objects are executable interfaces rather than evidence passages.

The analogy is especially useful because retrieving a tool is not the same as retrieving a paragraph. Two functions may share nearly identical descriptions but differ in permissions, input units or side effects. One function might retrieve an invoice while another creates one. An embedding that considers them semantically close is not incorrect; it is merely insufficient to establish interchangeability.

Shi et al. (2025) introduced ToolRet, a benchmark with about 7,600 retrieval tasks and 43,000 tools. Their evaluation separates tool retrieval from downstream execution and finds that strong conventional retrieval systems need not transfer well to tool discovery. The authors also study training data intended to improve this specific retrieval problem.

This matters for agent developers because a failed task can originate before the agent has chosen anything. If the relevant API never enters its context, the selector may be working correctly over an incomplete candidate set. Measuring tool-retrieval recall independently is therefore essential.

Gan and Sun (2025), in RAG-MCP, investigate retrieval over tool descriptions as a mechanism for reducing prompt expansion. Anthropic's advanced-tool-use engineering report (2025) presents a related deployment pattern: search for capabilities on demand rather than exposing every detailed definition from the outset. These are separate examples of dynamic exposure, and neither implies that a multi-agent framework is required.

### From static search to trajectory-conditioned search

A tool needed at the beginning of a task is not necessarily the tool needed at the end. Imagine a workflow that retrieves experimental measurements, computes a mean and formats a report. The first action changes what should be available in the second. Ranking tools solely against the original user request throws away this information.

Kher et al. (2026), in TRACER, investigate retrieval conditioned on observed tool-call trajectories. Their approach combines statistics from prior sequences with contextual evidence, using a trie to represent tool-call continuations. It also includes mechanisms for widening search when confidence is insufficient. This is more informative than a fixed tool list per role: it treats tool availability as dependent on the evolving execution state.

In their mixed retail-and-telecom setting, the authors report a 4.7-percentage-point selection improvement for GPT-5.4 and an 80% reduction in input tokens per step when exposing five of 128 tools. They report similar full-turn success with reduced input usage in another evaluation. Across 24 model-environment pairs, selection improves in 21. These are the paper's reported results for its specific protocols, not expected savings for a local 8B model.

Tian and Guan (2026), in Toollery, investigate a different compression mechanism. Their method constructs an intermediate searchable manual, retrieves related capabilities and compresses candidates before final selection. Their experiments include large skill catalogs and tool benchmarks. The important distinction is that the retrieval representation can itself be engineered; we need not embed every function independently and hope that cosine similarity is sufficient.

These recent preprints motivate a design direction, not a universal conclusion. Real systems must evaluate cold-start behavior, newly added tools, ambiguous requests, domain changes and the maintenance cost of the retrieval index.

## 4. Context length is not context understanding

A transformer's advertised context capacity tells us how much input it can accept under a particular configuration. It does not guarantee that every piece of information in that input will be used equally well.

Liu et al. (2024), in Lost in the Middle, examine information retrieval and multi-document question answering while changing the position of relevant content. They find that performance can depend strongly on where evidence appears. This is not an agent-specific tool-count experiment, but it establishes why simply increasing the length of an input does not solve every information-access problem.

For an agent, the context contains several qualitatively different kinds of information: persistent instructions, user constraints, tool descriptions, observations, unsuccessful attempts, intermediate artifacts and messages from other workers. They have different lifetimes. A security constraint may need to remain visible throughout execution. A failed search query may no longer be useful. An exact experimental result should survive until publication, even if the raw log can be stored outside the prompt.

Context isolation is the deliberate construction of a stage-specific view of state. It is not the indiscriminate deletion of history. A researcher receives the research question and source access; an analyst receives the relevant data, definitions and provenance; a writer receives verified claims and the required style. Each worker also receives all applicable policies and global requirements. Removing those constraints in the name of smaller prompts is a design error.

A helpful formalization is to treat full state S as a random variable and a worker's view V as a function of S. If V is a deterministic projection, the data-processing inequality implies that it cannot contain more Shannon information about a target Y than S does. But practical models have limited ability to extract useful information from a large state. A carefully designed projection can make an existing model more effective even though the projection cannot create new information.

The ideal view is sufficient for the worker's decision: it preserves everything needed for the task while removing irrelevant material. There is no guarantee that a generated summary is sufficient. A handoff may discard a negative finding, an exception, a unit or an uncertainty interval. Store original evidence outside the prompt and allow bounded retrieval of omitted information when needed.

Anthropic's context-engineering report (2025) discusses subagents, external memory and compaction as techniques for managing finite context. Its multi-agent research system provides an operational example of independent search contexts followed by synthesis. Those observations are valuable engineering evidence, but the cost and quality of context isolation still need to be measured on the actual application.

## 5. The cost of carrying an entire conversation

Consider a deliberately simplified prompt accounting model. Each worker call uses b tokens of instructions and request metadata, N tool descriptions averaging d tokens each, and all preceding observations. Suppose every preceding call adds o tokens that remain in the prompt. For m calls, cumulative input tokens are:

**C_full = m(b + Nd) + o × m(m−1)/2**

The second term arises from summing the arithmetic series from zero to m−1. It grows quadratically with the number of calls under the stated assumption of unbounded linear history growth. This is cumulative token volume, not a claim that all real serving latency is quadratic.

If instead a worker sees k relevant descriptions and a compact receipt of r tokens from the previous stage, with router overhead R, the corresponding simplified model is:

**C_isolated = R + m(b + kd) + (m−1)r**

For six calls, twelve tools, four visible tools per worker, 100 tokens per description, 180 fixed tokens per request, 500 tokens of appended observations, 70-token receipts and a 300-token router prompt, the calculation gives 15,780 versus 4,130 input tokens. The latter is 73.83% lower in this invented scenario.

![Illustrative cumulative prompt accounting](figures/context.png)

*Figure 2. Analytical accounting for repeated full history versus bounded receipts. Token counts are assumed, not tokenizer measurements.*

This is not a measured latency or electricity saving. It excludes generated tokens, hidden reasoning, retries, tool execution and cache hits. A prefix cache may make repeated tool schemas relatively inexpensive; a local server may have to prefill an isolated context from scratch. Compression itself can require model calls. If receipts accumulate without bound, the linear approximation also breaks down.

The correct evaluation records logical input tokens, actually evaluated or cached tokens where observable, output tokens, wall-clock latency, peak memory and quality. Do not convert a prompt-length reduction directly into an equivalent speedup.

## 6. Three coordination patterns and a simpler alternative

A supervisor architecture gives one component responsibility for dispatch and termination. Workers return artifacts to it. Central control makes it relatively straightforward to enforce an allowed transition graph and track resource consumption. It can also become a bottleneck or a single point of semantic failure. If the supervisor misunderstands a worker's result, every subsequent decision may be wrong.

A peer-handoff architecture lets workers transfer responsibility to each other. This is useful when the next stage cannot be predicted by the initial request, but requires stronger rules about state ownership, loop detection and who is authorized to perform actions. A worker should not obtain additional privileges merely because another worker asks it to.

A hierarchical architecture decomposes large domains into teams. A top-level planner delegates to a research supervisor, which coordinates several domain specialists. This can reduce the breadth of each decision but introduces additional routing and summarization stages. Hierarchies do not inherently require all model weights to be resident simultaneously. They do require a resource scheduler capable of managing whichever calls are concurrent.

There is a fourth alternative: one agent with dynamic tool exposure and a deterministic workflow. If a process always follows research, calculation and reporting, there may be little reason to ask an LLM to rediscover that sequence every time. Use ordinary code for the transition graph and a model only where interpretation is required. This follows the distinction between predefined workflows and autonomous agents discussed by Anthropic (2024).

LangChain's multi-agent documentation distinguishes subagents, routers, handoffs, skills and custom workflows. The boundaries matter more than the framework's name. Calling three agent objects through a supervisor does not automatically isolate their contexts. Inspect the messages actually sent to each model and the artifacts returned to the parent.

Cemri et al. (2025) identify fourteen failure modes in multi-agent systems, spanning specification, alignment between workers and verification or termination. Their findings caution against assuming that adding specialized roles solves coordination. Better role descriptions and orchestration help in some situations but leave substantial unresolved failures. We should treat collaboration as a hypothesis to test, not an architectural entitlement.

## 7. Designing a router that knows when to widen its search

Let G denote the event that the required tool is included in the candidate set and A the event that the selector chooses it. If a selector cannot choose an excluded tool, then:

**P(A) = P(G) × P(A | G)**

The first term is candidate recall; the second is conditional selection accuracy. This identity requires no independence assumption. A router can improve conditional selection while reducing overall accuracy if it excludes the correct capability too frequently.

For a hypothetical full-catalog selector with 75% accuracy, suppose a specialist selector achieves 90% when its candidate set contains the required tool. Routing needs recall greater than 0.75/0.90, or 83.33%, just to beat the original selection accuracy. Router latency and other failures make the practical threshold higher.

For tasks requiring several tools, top-one routing is frequently the wrong abstraction. A request can span multiple domains, and the relevant set can change with each tool observation. Measure recall of all necessary tools and allow a bounded expansion. A router that is uncertain can show two roles instead of one, perform catalog search, request clarification or abstain. Never use uncertainty to expose tools outside the user's authorized capability set.

In the twelve-tool simulation, top-one routing includes the target 86.13% of the time. Top-two routing raises recall to 97.61%, but doubles the candidate set from four to eight. The end-to-end difference is only about half a percentage point. Better recall is not automatically better selection, because broadening search reintroduces distractors.

![Candidate recall and selection accuracy](figures/router.png)

*Figure 3. Executed synthetic comparison at twelve registered tools. Oracle routing assumes the correct category is known; it is not a deployable baseline.*

A cost-aware routing policy can choose a set C by maximizing an estimated expected utility:

U(C | state) = P(success | C, state) × value − expected cost(C, state)

This objective needs calibration on held-out workloads. Model confidence is not a calibrated probability merely because the model produces a number between zero and one. Train or calibrate on observed successes and failures, then evaluate the entire policy on a separate test set. Report sensitivity to cost weights and the distribution of failures.

## 8. Typed handoffs as intermediate representations

A compiler translates source code through intermediate representations that make later transformations easier to reason about. A specialist workflow can use a similar pattern. Natural-language requests enter the system, but stages communicate through explicit artifacts that declare their meaning and constraints.

A researcher might return source identifiers, extracted fields, supporting evidence and unresolved questions. An analyst might return a numeric result, units, a method identifier and the input evidence used. The writer should receive the information necessary to produce a grounded report rather than the complete transcript of previous work.

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Evidence:
    source: str
    units: int
    unit_price: str

@dataclass(frozen=True)
class Analysis:
    evidence: Evidence
    total: str
```

These Python annotations describe a contract but do not enforce it at runtime. Our executable example independently checks the receipt against the trusted source and recomputes the arithmetic. A production system may use JSON Schema or Pydantic for structural validation, followed by domain-specific checks. Constrained decoding improves the chance of producing parseable data, but cannot establish whether a citation supports the claim or a number is correct (OpenAI, 2024).

Artifacts should carry schema versions, provenance, authorization context and a stable request identifier where needed. File-based communication can be useful because it separates persistent artifacts from prompt history. It is not a magic isolation boundary: two processes can still read the same confidential file unless access is enforced. Store an append-only audit trail or versioned artifacts if changes must remain attributable. Atomic writes and idempotency keys become important when actions can be repeated after interruptions.

An instructive reliability calculation: if five independent handoffs each preserve necessary information with probability 0.95, all five preserve it with probability 0.95^5, approximately 77.4%. Independence is usually unrealistic, and errors can be corrected later. The example simply illustrates why a small error rate at each boundary can matter. Validation should be local to each transition, not deferred entirely to a final reviewer.

## 9. Building a local specialist workflow

The companion repository deliberately uses a small explicit Python dispatcher. We want to observe the mechanism rather than hide it behind an orchestration framework.

Our local corpus contains two invented project records. Each record specifies a number of units and a unit price. The research stage reads the record and returns an immutable evidence receipt. The analysis stage validates that receipt and computes the total using Decimal arithmetic. The writer validates the result by recomputation before constructing a report.

```python
from decimal import Decimal

def analyze(e):
    validate(e)
    return Analysis(e, str(Decimal(e.unit_price) * e.units))
```

A lookup request stops after research. A report request advances through all three stages. Unknown routes are rejected. The implemented workflow has no free-form shell executor, open network search or arbitrary file access. This is a deliberate design choice: the article's objective is to demonstrate context and capability boundaries, not introduce unnecessary execution privileges.

```python
from workflow import run

print(run('report', 'alpha'))
# Project alpha: total $300.00. Source: alpha.
```

The writer does not need a calculator tool because its only calculation is a trusted validation step implemented in ordinary code. In a realistic research workflow, the same principle applies to computing statistics, converting units and rendering verified tables. Models may propose an analysis, but known computations can be performed and checked outside the model.

The optional Ollama adapter measures tool choice on twelve synthetic natural-language requests. It compares the same installed model under a full catalog, an oracle category and a model-selected category. It requests structured enum responses and rejects out-of-catalog answers. It does not execute the selected tools. Keeping selection separate from execution makes this a useful initial diagnostic, not a full autonomous research agent benchmark.

Readers can translate the deterministic dispatcher into a LangGraph StateGraph with explicit node input projections and conditional edges. A production supervisor may use a model when the next stage is genuinely ambiguous. For a stable workflow, the simpler dispatcher is often easier to test. No claim is made that the included repository implements LangGraph checkpointing or a general ReAct execution loop.

## 10. Memory and latency on consumer hardware

A team of logical agents does not necessarily require a team of physical model instances. Several agents can reuse the same weights loaded in one inference server, each with different prompts, tools and context. This is often the right first experiment on consumer hardware. Assigning distinct models to roles is a separate decision that introduces loading, scheduling and model-quality variables.

For P parameters stored at b bits per weight, the idealized weight storage is P × b/8 bytes. An 8-billion-parameter model at four bits therefore requires about four decimal gigabytes for weight values alone. Quantization metadata, unquantized tensors, runtime workspace and memory alignment add to that lower bound. GPTQ (Frantar et al., 2023) and AWQ (Lin et al., 2024) illustrate why practical quantization is more complicated than dividing the parameter count by two.

The key-value cache is another important expense. For a transformer with L layers, H_kv key-value heads, head dimension D, context length n and w bytes per cache element, a simplified cache estimate for one sequence is:

**KV bytes = 2 × L × H_kv × D × n × w**

The factor two accounts for keys and values. With 32 layers, eight KV heads, dimension 128, 4096 tokens and two-byte elements, this is approximately 512 MiB per sequence. Doubling the sequence length doubles this estimate. Actual architectures, cache formats, sharing, allocation and attention windows can change the number. PagedAttention (Kwon et al., 2023) addresses allocation and fragmentation in serving systems, but does not make cache capacity unlimited.

Four concurrent contexts may use four sets of cache blocks even if weights are shared. Running stages sequentially can reduce peak demand at the cost of latency. Loading a separate router model can consume memory that would otherwise serve a worker. A rule-based router or a small classifier may be more economical when intent categories are stable.

A 16 GB laptop is not a guarantee that a particular team fits. CPU RAM, discrete VRAM and unified memory are different resources. The operating system also requires memory. CPU offload may make inference possible while making it too slow for interactive use. Benchmark the actual model digest, quantization, context limit, concurrency and machine rather than quoting a parameter-based recommendation as a measurement.

Local inference is also distinct from offline operation. A local agent that uses internet search is not offline, even if its model never calls a cloud API. Download model weights before disconnecting, use a local corpus, disable cloud-enabled features where supported and enforce network policy independently if privacy is a requirement. The benchmark adapter targets loopback only, but it cannot establish what the server itself does.

## 11. The controlled experiment and its results

### Published evidence and what it cannot isolate

The consumer-hardware orchestration dataset by Hemadharsana S, Midhun S and Aadithya R (2026) contains 600 execution records across 132 tasks and four laptop configurations. Its description reports mean gold-fact coverage of 0.194 for single ReAct, 0.241 for matched Best-of-N, 0.281 for a LangGraph pipeline and 0.280 for a CrewAI pipeline. The CrewAI versus Best-of-N contrast ranges from −0.164 in the lowest complexity tier to +0.810 in the highest. The description attributes much of the difference to fewer failures. Crucially, the CrewAI condition made no tool calls. We have checked the dataset description, not recomputed its raw records.

These results do not establish that context isolation alone caused the differences. Architecture, selection, prompts and tool availability differ. They also do not establish frontier-model equivalence. An isolated-context versus full-context ablation would be needed to address the narrower causal question in this article.

### Our synthetic score experiment

For 12,000 independent simulated requests, seed 42, the code samples a correct role uniformly from three categories. It generates independent standard-normal noise for tool scores. A same-role tool receives an additional 0.5 score units; the correct tool receives a further 1.5. Router scores are drawn separately from standard-normal noise, with two score units added to the true role. All parameters are invented for illustration. A true tool is stored at index zero in its role; other tools within a role have exchangeable distributions. The selector is an argmax, not a neural network.

We vary tools per role over 2, 4, 8 and 16, reusing the sampled scores across catalog sizes and strategies. This produces catalogs of 6, 12, 24 and 48 tools. The four strategies are full catalog, oracle role, top-one noisy router and top-two noisy router. These yield 192,000 strategy-size-task evaluations, not 192,000 independent requests.

For the twelve-tool catalog, the measured accuracies are:

- Full catalog: 56.78%, with all twelve tools visible.
- Oracle role: 68.97%, with four tools visible.
- Top-one routing: 59.68%, with four tools visible and 86.13% candidate recall.
- Top-two routing: 60.21%, with eight tools visible and 97.61% candidate recall.

For the forty-eight-tool catalog, full selection falls to 33.44%, oracle selection to 40.95%, top-one to 35.34% and top-two to 35.38%. In this simulation, even perfect category routing leaves considerable within-category ambiguity. These figures are rounded from the raw JSON. The decline is a consequence of the assumed score distribution and the growing choice set, not evidence of a universal empirical tool-count threshold.

The most useful result is the gap between oracle and noisy routing. If we only published the oracle comparison, the architectural improvement would appear considerably larger than the implementable router's benefit. That is precisely the sort of optimistic evaluation we want to avoid.

### How to strengthen the experiment

A real ablation should freeze model weights, tool descriptions, task distribution, decoding parameters and execution budget. Compare all-tools/full-history, filtered-tools/full-history, all-tools/isolated-history and filtered-tools/isolated-history. Include a router-only baseline and a perfect-routing diagnostic. These four combinations help separate context projection from tool selection. Compare equal-quality budgets as well as equal tokens or calls; neither is sufficient alone.

Measure multi-tool tasks separately from single-tool classification. Use a held-out set of queries, paraphrases and ambiguous requests, with explicit acceptable tools rather than assuming only one is valid. Include tasks requiring no tool, new tools absent during router training and deliberately overlapping descriptions. Repeat trials and report uncertainty across task clusters. The optional live adapter offers only a small fixed task list and is not executed here.

## 12. Evaluation, security and termination

A useful evaluation separates failures at their source. First, record whether the appropriate capability was made available. Second, measure selection conditional on availability. Third, validate arguments and tool results. Fourth, assess whether the returned artifact satisfies the user's task. Finally, measure operational resources and whether the workflow actually terminated.

Security is not an extra quality metric that can be averaged away. Tool filtering is a user-experience and inference optimization; authorization must be independently enforced by the runtime. A tool hidden from the model is not necessarily inaccessible to a compromised process. Every call should be checked against the current identity, capability grant and validated arguments. Read-only research workers should not acquire filesystem write access through a handoff.

Treat retrieved documents and agent-generated artifacts as untrusted data. A source can contain instructions that conflict with the user's goal. Passing those instructions into another context does not make them authoritative. Separate evidence from control messages, maintain provenance and require explicit authorization for consequential actions. A syntactically valid report can still contain false claims, so typed receipts are necessary but insufficient.

Routing loops occur when components repeatedly delegate unresolved work. Bound the number of calls, transitions, retries and wall-clock duration. Record progress using a state identifier or monotonic task-completion condition. An exhausted budget should produce an explicit incomplete state, not an ungrounded success message. Repeated identical failed calls should trigger fallback or termination.

A failed verifier can be worse than no verifier if it confidently approves incorrect results. Prefer independent deterministic checks where possible. For judgments that cannot be formalized, calibrate the evaluator against human labels and report failure detection as well as overall agreement. The lab's recomputation of arithmetic demonstrates a narrow deterministic oracle; it is not a claim that verification of open-ended research can be automated in the same way.

For production agents, measure quality per task, not per tool call. A system can select the correct tool at each step and still answer the original request incorrectly. A cost-aware deployment also needs failure severity, latency percentiles, throughput under load and the cost of human intervention. Do not assume a 10% accuracy gain offsets a privacy violation or a transaction executed without approval.

## 13. The research frontier

The emerging direction is dynamic capability management. Instead of manually assigning all functions to fixed roles, a runtime can retrieve tools as the task evolves, combine capability descriptions and change the size of its candidate set in response to uncertainty. TRACER and Toollery illustrate different parts of this design space. Neither removes the need to validate execution or evaluate the downstream task.

Several research questions remain especially useful for small local models:

**Adaptive catalog size.** Can a system choose how many capabilities to expose based on observed ambiguity? A learned rule should be evaluated against fixed top-k retrieval and a full-registry baseline. It must preserve authorized rare capabilities that occur infrequently in training data.

**Sufficient handoffs.** Can we learn compact state representations that preserve all information needed by the next worker? Compression ratios alone are not useful if essential negative evidence disappears. Compare a compact receipt against the original source through downstream accuracy, citation correctness and missing-information requests.

**Context scheduling.** A laptop may not benefit from parallel agents when all workers share a single memory bandwidth bottleneck. Investigate the joint optimization of batching, cache reuse, context length and model residency under latency and memory constraints. Compare CPU-only, discrete GPU and unified-memory hardware separately.

**Model specialization versus context specialization.** Is the benefit caused by different model weights, role prompts, restricted tools or different input projections? A factorial experiment is needed to isolate those mechanisms. One model with dynamic tools is a crucial baseline against a team of several specialized models.

**Robust routing under distribution shift.** Newly introduced capabilities and unusual user requests may break previously calibrated routers. Track coverage of out-of-domain requests, use selective prediction and evaluate safe fallback. A system that knows when to abstain may have lower coverage but higher reliability among accepted tasks.

**Communication and error recovery.** Multiple independent evidence paths can catch errors, but additional communication can introduce new ones. Study which artifacts need redundant verification, which must preserve complete provenance and which can safely be summarized. Use real execution results rather than judging only whether agents sound cooperative.

These are experimentally tractable questions, not claims that a particular framework has already solved them. Small controlled tasks with ground truth are a reasonable starting point before evaluating open-ended research or software-engineering applications.

## 14. Reproducible implementation and research exercises

The complete companion laboratory runs with Python, NumPy and Matplotlib. It requires no GPU or downloaded model for the simulation or deterministic workflow. The optional local tool-choice benchmark requires an installed model and a compatible Ollama server.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
python lab.py
python workflow.py
```

Six implementation tests passed in the supplied run. They check report generation, rejection of modified evidence and incorrect arithmetic, unknown routes, oracle candidate coverage and prompt accounting. They do not certify security or comprehensive workflow correctness.

The file `results.json` contains all sixteen strategy-size combinations and the prompt-accounting calculation. Three figures are generated from the simulation and analytical model. For a local model comparison:

```bash
ollama list
python live.py --model YOUR_INSTALLED_MODEL --repeats 3
```

The live adapter sends requests to loopback, records token-count fields when returned, elapsed time, selected roles and errors, and writes incremental records to `live_results.json`. Model capability, server version and schema support affect whether the requests work. Temperature zero and a seed do not guarantee deterministic execution. The live path was syntax checked, not run against a model.

### Follow-along exercises

1. Read `trial` and change the correct-tool score advantage from 1.5 to 0.5. Inspect how selection accuracy changes at each catalog size. You are changing a hypothesis, not measuring a weaker LLM.
2. Increase the same-role distractor score. Does perfect routing still provide much benefit? Explain the result using conditional accuracy.
3. Change the router advantage from two to one. Measure how much candidate recall deteriorates and whether showing two roles becomes worthwhile. Select policies on validation draws and report a separately seeded test run.
4. Modify the prompt accounting with a larger receipt and nonzero summarization overhead. Derive the point at which isolation stops saving tokens for a short interaction.
5. Introduce a corrupted receipt and inspect the exception. Add a source version or hash, then test an intentionally stale record. Explain why a matching hash proves identity of bytes, not the truth of a claim.
6. Extend the twelve-query live benchmark with ambiguous and no-tool requests. Permit multiple correct tool labels when the operations are genuinely equivalent. Keep the prompts matched and log all failed requests rather than discarding them.
7. Replace the fixed dispatcher with a bounded graph. Declare explicit permitted transitions, use a per-worker state view and test that an exhausted budget cannot be reported as successful completion.
8. Design the two-by-two context/tool exposure experiment described above. Collect multiple tasks and model runs, and estimate paired differences with task-level bootstrap intervals. Keep a test set separate from the examples used to tune descriptions or routing thresholds.

## 15. Conclusion

The central challenge of tool-using AI is not simply to maximize the number of available capabilities. It is to expose the right capabilities at the right time, preserve the evidence needed for the next decision and prevent invalid actions from propagating through the system.

A specialist is not necessarily a different model. It can be a different view of state, a smaller tool catalog and a narrower output contract. A router is not necessarily another language model. It can be ordinary code, a classifier or a retrieval system. A verifier is not necessarily another conversation. It can be an executable invariant.

The experiment demonstrates the trade-off in its simplest form: fewer candidates improve selection when the correct candidate remains available, but imperfect routing can consume much of that benefit. The research literature provides stronger reasons to investigate the mechanism in real systems. Neither supports a universal claim that twelve tools are too many, or that every difficult task needs a team.

Start with a single agent. Measure where it fails. Try dynamic tool discovery and context projection before adding unnecessary coordination. Introduce isolated workers when the task actually needs different working sets, and verify what crosses each boundary.

The next improvement to your AI system may not require another billion parameters. It may require a better decision about what those parameters need to see.

---

## References

- Yao, S., et al. (2023). [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629). ICLR.
- Schick, T., et al. (2023). [Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761). NeurIPS.
- Patil, S. G., et al. (2023). [Gorilla: Large Language Model Connected with Massive APIs](https://arxiv.org/abs/2305.15334). Preprint.
- Qin, Y., et al. (2024). [ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs](https://arxiv.org/abs/2307.16789). ICLR.
- Shi, Z., et al. (2025). [Retrieval Models Aren't Tool-Savvy: Benchmarking Tool Retrieval for Large Language Models](https://arxiv.org/abs/2503.01763). ToolRet.
- Gan, T., & Sun, Q. (2025). [RAG-MCP: Mitigating Prompt Bloat in LLM Tool Selection via Retrieval-Augmented Generation](https://arxiv.org/abs/2505.03275). Preprint.
- Liu, N. F., et al. (2024). [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172). TACL.
- Kher, T., et al. (2026). [TRACER: Trajectory-Aware Tool Retrieval for LLM Agents](https://arxiv.org/abs/2610.21267). Preprint, October.
- Tian, X., & Guan, R. (2026). [Toollery: Scaling LLM Agents to Thousands of Skills and Tools](https://arxiv.org/abs/2609.22218). Preprint, October revision.
- Cemri, M., et al. (2025). [Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657).
- Hemadharsana S, Midhun S, & Aadithya R (2026). [Single and Multi-Agent LLM Orchestration Benchmark: 600 Execution Records on Consumer Hardware](https://doi.org/10.17632/pmfmnj8rn4.1). Mendeley Data, version 1, September 24.
- Anthropic (2024). [Building Effective Agents](https://www.anthropic.com/research/building-effective-agents). Engineering report.
- Anthropic (2025). [How We Built Our Multi-Agent Research System](https://www.anthropic.com/research/multi-agent-research-system). Engineering report.
- Anthropic (2025). [Effective Context Engineering for AI Agents](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents). Engineering report.
- Anthropic (2025). [Introducing Advanced Tool Use](https://www.anthropic.com/research/advanced-tool-use). Engineering report.
- LangChain (accessed December 2026). [Multi-agent patterns](https://docs.langchain.com/oss/python/langchain/multi-agent). Documentation.
- OpenAI (2024). [Introducing Structured Outputs in the API](https://openai.com/index/introducing-structured-outputs-in-the-api/). Engineering report.
- Frantar, E., et al. (2023). [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323). ICLR.
- Lin, J., et al. (2024). [AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978). MLSys.
- Kwon, W., et al. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180). SOSP.
- Ollama (accessed December 2026). [Documentation](https://docs.ollama.com/).

*Research integrity: The numerical simulation and prompt accounting are original executed educational examples, not measurements of neural models. The local workflow tests were executed; the optional Ollama benchmark was not. Published dataset results are attributed to their authors, without independent recomputation. Selected primary-source abstracts, HTML paper sections and engineering reports were consulted; this is not an exhaustive systematic review. The article and code are AI-assisted and should be reviewed before publication.*
