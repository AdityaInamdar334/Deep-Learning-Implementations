# We Finally Taught Computers to Understand Human Language. Why Are We Making Humans Explain Everything in It?

*Beyond the chatbot: how constrained decoding, typed schemas, generative interfaces and deterministic software can turn unpredictable language models into reliable AI products.*

Imagine opening your banking application and discovering that someone has replaced every button, dropdown and input field with a chatbot.

To transfer money, you must describe the recipient, amount and account in a sentence. To examine your expenses, you must explain the dates and categories. To change one filter, you must describe what you want changed.

Technically, the application can still perform every operation it performed before. But somehow, the interface has become worse.

We spent decades developing graphical interfaces that externalize information, make available actions visible and reduce the number of details humans must remember. Then large language models arrived, and suddenly we started putting those details back into text boxes.

The irony is that some of the most important developments in language-model engineering are now moving in the opposite direction. Researchers are developing algorithms that constrain neural generation using formal grammars. Inference engines can produce typed objects instead of arbitrary strings. Emerging generative interfaces allow models to select interactive components from a trusted catalog.

The future of AI interaction may not be a better chatbot. It may be a system that understands natural language without requiring natural language to be the interface for everything.

---

## Abstract

This article investigates the distinction between conversational interaction, structured generation and reliable application execution. We examine human-computer interaction research, formal grammar-constrained decoding, probability distortion, schema design, multi-agent coordination and emerging declarative UI protocols. A reproducible Python laboratory separates structural validity from semantic accuracy through controlled fault injection. An optional paired live-model evaluation harness enables readers to measure their own systems. We derive a retry-cost model and propose an evaluation methodology for human interfaces and production workflows. Our claim is not that forms universally outperform conversation, but that explicit representations of state and actions offer valuable engineering guarantees when a task admits them.

## Contents

1. Why chat became the default
2. Three independent design decisions
3. What the evidence actually establishes
4. From tokens to formal languages
5. Why grammar masking changes probabilities
6. The structure tax and semantic correctness
7. Designing a schema that admits uncertainty
8. Validation, provenance and authorization
9. The economics of language and retries
10. Agents, coordination and state
11. Generative interfaces and human-computer interaction
12. Building the companion laboratory
13. Designing a real comparative experiment
14. Research directions and practical recommendations
15. Conclusion and references

---

## 1. Why chat became the default

A language model is a conditional sequence generator. Give it a sequence of tokens and it produces a distribution over possible continuations. Chat offers a remarkably general way to expose that mechanism without specifying every operation in advance.

The same surface can explain a theorem, help write a program, translate a paragraph and brainstorm product ideas. A conventional application designer would need to anticipate many of those workflows separately. Conversation shifts some of that design burden onto the model and user.

That is an extraordinary achievement. It does not establish that a single text stream is the best representation for every task.

Consider a customer support analyst processing hundreds of messages. Each message must be categorized, assigned an urgency and summarized. A chatbot may answer fluently, but the analyst does not need a fresh essay for every record. They need the source, a proposed classification, a visible uncertainty indicator and the ability to correct a field quickly.

There is a historical lesson here. Shneiderman's work on direct manipulation emphasized visible objects, incremental actions and reversible operations (Shneiderman, 1983). Horvitz (1999) subsequently studied mixed-initiative interfaces, where automation and direct manipulation coexist. The central problem was not how to eliminate human control, but how to combine it with computational assistance.

Large language models make that old question newly relevant. Conversation is valuable precisely where intent is difficult to express using existing controls. Once the intent becomes a stable object, controls can make subsequent interaction easier.

Imagine a dashboard with a date range, category filter and grouping rule. The model can interpret the initial request and populate those controls. The analyst can then change the grouping rule directly. There is no need to ask the model to reconstruct the dashboard state from a growing transcript every time.

That architecture preserves the strongest feature of natural language: flexible intent expression. It also preserves the strongest feature of conventional software: explicit state.

## 2. Three independent design decisions

The rough dichotomy between chat and forms conceals three decisions that engineers can make independently.

**Interaction modality:** How does a person communicate their intent? Text, speech, a form, direct manipulation, keyboard shortcuts or a combination.

**Generation contract:** What does the model produce? Arbitrary prose, JSON, a typed record, a program in a restricted language or a proposed tool call.

**Execution contract:** How does the application decide whether and how to act? Validation, authorization, confirmation, a deterministic state transition, or a human review queue.

A chatbot can use structured tool calls internally. A form can invoke an unconstrained model. A schema-constrained model can still make a dangerous or incorrect proposal. None of these choices implies the others.

This separation is essential for experimental design. To determine whether constrained decoding improves extraction, hold the interface and model fixed. To determine whether forms improve human performance, hold the extraction backend fixed. To determine whether authorization improves safety, hold the proposal distribution fixed and compare execution policies.

If we change all three simultaneously, a positive result tells us little about the source of the improvement.

A sensible architecture for the support example is:

```text
Unstructured support message
        |
        v
Language model proposes typed ticket
        |
        v
Schema validator --> reject malformed records
        |
        v
Domain checks --> flag missing or conflicting evidence
        |
        v
Editable review surface
        |
        v
Authorized, versioned application update
```

The model is responsible for interpreting language. The application is responsible for maintaining state and enforcing its rules.

## 3. What the evidence actually establishes

### 3.1 The 100% schema-adherence result

In August 2024, OpenAI reported perfect adherence on its complex-schema evaluation for GPT-4o-2024-08-06 with Structured Outputs, compared with less than 40% for GPT-4-0613 (OpenAI, 2024).

The important innovation was a combination of model training and a decoding mechanism that restricts generated tokens according to a supplied schema.

Two caveats matter. First, the comparison changes the model version as well as the generation configuration. It is not a same-model estimate of the isolated effect of constrained decoding. Second, the evaluation is about structural compliance, not factual accuracy, cost or user-interface usability.

A ticket containing the wrong customer name can conform perfectly to its schema. A medical record can have every required field while describing a completely incorrect finding. An authorized-looking payment object can contain an incorrect recipient.

A constraint is not an oracle.

Still, the ability to reliably consume a generated object is meaningful. It turns a class of unpredictable integration failures into explicit contracts that can be tested and monitored.

### 3.2 Independent benchmarks of structured generation

Geng et al. (2023) investigate grammar-constrained decoding for structured NLP problems without task-specific fine-tuning. Their approach makes task-specific output languages explicit, including constraints that depend on the input. In their experiments, restricting generation can improve downstream task performance relative to unconstrained generation.

A useful interpretation is that a well-designed grammar injects prior knowledge about which outputs are admissible. It reduces the space over which the model has to search. This benefit is task-dependent: a grammar that excludes the correct output necessarily makes that output impossible to produce.

JSONSchemaBench (Geng et al., 2025) broadens the evaluation to roughly 10,000 real-world JSON schemas. Its evaluation of several constrained-generation implementations emphasizes three distinct properties: constraint coverage, generation quality and efficiency.

These dimensions should appear in any serious deployment benchmark. A decoder that supports only a small schema subset may be fast but unusable for a particular application. A decoder that guarantees valid outputs can still distort the distribution enough to hurt a task. An expressive grammar can incur compilation or per-token overhead.

StructureBench (2026) extends benchmarking beyond JSON to several structured-generation settings and on-device models. Its reported conclusions reinforce that structural guarantees and semantic quality are separate: constraint benefits vary by task and model, and reasoning-heavy generation can suffer under some constraints.

### 3.3 A clinical extraction example

A 2025 study of automated TNM staging from gynecologic oncology reports compared prompt-based structured output with Pydantic-constrained extraction using Qwen2.5 72B. It reported improvements of approximately 2.68 percentage points in accuracy and 2.71 points in F1, with confidence intervals excluding zero in that evaluation (Real-world application of large language models for automated TNM staging, 2025).

This is considerably more informative than claiming that valid JSON automatically improves clinical accuracy. The study evaluates actual extracted values, and the improvement belongs to a particular dataset, model, task and pipeline. It is not a justification for autonomous medical decisions.

The engineering lesson is to measure the whole extraction system on domain-specific ground truth. Structural adherence may help, but it is not the endpoint.

---

## 4. From tokens to formal languages

An autoregressive language model defines the probability of a token sequence as a product of conditional distributions:

**P(y | x) = ∏ₜ P(yₜ | x, y₍<ₜ₎)**

At each step it emits logits over a finite vocabulary. Ordinary decoding samples or selects a token from the resulting probability distribution. Nothing in that operation inherently ensures balanced braces, valid field names or adherence to a type system.

We can introduce a formal language L containing all permissible complete outputs. At a prefix s, define A(s) as the set of tokens that leave at least one valid continuation in L.

A constrained decoder applies a mask before sampling:

**Pmask(a | s) = P(a | s) / Σᵦ∈A(s) P(b | s), if a ∈ A(s); otherwise 0.**

Equivalently, add negative infinity to the logits of disallowed tokens before softmax. End-of-sequence must only be permitted when the grammar accepts the complete prefix.

This simple pseudocode captures the central mechanism:

```python
logits = model(prefix)
allowed = grammar.allowed_tokens(prefix)
logits[~allowed] = float('-inf')
next_token = sample(logits.softmax(dim=-1))
```

This is educational pseudocode, not a complete grammar engine. A production implementation needs to handle tokenizer boundaries, ambiguous parses, empty allowed sets, end-of-sequence and efficient state updates.

### Why regular expressions are not enough

A finite-state machine can recognize many simple formats: an enum, a fixed identifier pattern or an uncomplicated date shape. Arbitrarily nested balanced structures require additional memory. A context-free grammar can describe nested JSON syntax through recursive productions.

But JSON syntax and JSON Schema are not identical. A grammar for JSON describes how to construct objects, arrays, strings and numbers. A schema adds constraints such as required properties, enumerated values and relationships among subschemas. Some constraints, including arbitrary uniqueness and certain cross-field comparisons, are not naturally enforced using a simple context-free grammar. Implementations may support subsets, specialized state machines or post-validation.

A schema compiler must also account for the tokenizer. A token might contain a quotation mark, several letters and a comma. Rejecting tokens based on their first character alone would be incorrect. The decoder must evaluate the entire token's effect on parser state.

### Why constrained decoding can become expensive

Naively testing every token in a large vocabulary against every possible parser state at every generation step can be prohibitive. XGrammar (Dong et al., 2024) investigates efficient structured generation using grammar-aware token processing and caching. The problem is to avoid repeating work for tokens whose validity is independent of the full dynamic parser context, while preserving correctness for context-sensitive cases.

This matters for inference servers: a token mask is not free simply because it is deterministic. Grammar compilation, vocabulary size, batching, CPU-GPU synchronization and caching can all influence latency. Measure time to first token separately from steady-state token generation. Benchmark repeated schemas and unique schemas separately.

The practical reason to constrain decoding is not that it always reduces latency. It is that it changes the distribution of integration failures. Whether the resulting workflow is faster depends on the balance between decoding overhead and avoided repair or retry work.

## 5. Why grammar masking changes probabilities

There is a subtle mathematical problem with ordinary constrained decoding.

Suppose a model has two equally probable initial tokens, A and B. Both can lead to a grammatical completion. But the probability that its ordinary continuation is valid is only 0.1 after A and 0.9 after B.

Local masking permits both initial tokens, leaving their probabilities at 0.5 and 0.5. Later it prevents invalid suffixes, forcing both branches to end grammatically.

If we instead sampled complete sequences from the original model and conditioned on validity, Bayes' rule would give:

**P(A | valid) = (0.5 × 0.1) / (0.5 × 0.1 + 0.5 × 0.9) = 0.1.**

**P(B | valid) = 0.9.**

The two methods produce only grammatical outputs, but they do not produce the same distribution.

![Local masking versus global conditioning](figures/grammar.png)

*Figure 1. An analytical two-branch example. Local token masking and conditioning the original sequence distribution on validity are different operations.*

Define h(s) as the probability that an unconstrained continuation of prefix s ultimately belongs to L. The exact conditional transition is proportional to P(a | s) h(sa). Local masking effectively replaces the future-validity weight with a binary indicator of possibility, rather than its probability.

Computing h exactly usually requires exploring an enormous space of possible completions. Park et al. (2024), in Grammar-Aligned Decoding, investigate this discrepancy and propose adaptive sampling with approximate expected futures. The work is valuable because it challenges the idea that syntax guarantees alone define an ideal sampler.

The broader lesson is familiar from generative modeling: the procedure used to sample from a trained model matters. A language model's weights can remain unchanged while the decoding algorithm substantially changes its output distribution.

### A practical consequence for extraction

Suppose a constrained classifier must choose between `billing` and `technical`, while the actual message is about shipping. The grammar can enforce that the output is one of the two allowed labels. It cannot make either label true. A model that would otherwise say it is uncertain must now choose an admissible but potentially incorrect label unless the contract supports abstention.

A schema is therefore a modeling assumption. It describes not only how an answer is represented, but which answers can exist.

---

## 6. The structure tax and semantic correctness

One reason people expect constraints to improve accuracy is that they remove irrelevant degrees of freedom. For closed-set classification or simple extraction this can be helpful. For reasoning, the interaction can be more complicated.

Kumar, Kanishka and Mandora (2026), in *Structure Tax*, report that the ordering of schema fields matters in their experiments. Reasoning-first arrangements can avoid or reverse some accuracy penalties, while answer-first layouts can perform worse, particularly for smaller models. This is a recent preprint, not an established universal result.

Why might ordering matter? Autoregressive models generate each field conditioned on fields already emitted. If the answer must be emitted first, subsequently generated supporting information cannot revise it within that same sequence. If a concise evidence field precedes the decision, the model has another opportunity to condition on relevant extracted information.

This does not mean applications need to expose private reasoning traces. A better contract often asks for verifiable source evidence or intermediate task facts, rather than unrestricted explanations. For example, a support classifier could identify the sentence containing an urgency signal, then choose a label according to a stated policy.

There is also a distinction between generating a field first and computing a decision first. A model can perform internal computation before emitting the first output token. The degree to which ordering affects its behavior must be measured rather than assumed.

A robust comparison would use the same model snapshot and examples, change only field order, control the output token budget, and measure exact record accuracy. If an evidence-first schema contains more information than an answer-only schema, that is an additional experimental variable.

## 7. Designing a schema that admits uncertainty

Let's build the support-ticket extraction system. The input is a message written by a customer. The output contains four fields. We intentionally permit null for unknown identity, category and urgency rather than compelling the model to invent them.

```python
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class Ticket(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    customer_name: str | None
    product: Literal[
        'billing', 'shipping', 'technical', 'account'
    ] | None
    issue_summary: str = Field(min_length=1, max_length=200)
    urgency: Literal['low', 'medium', 'high'] | None
```

The distinction between a required nullable field and an optional field is important. Required means the key must exist; nullable means its value may be null. A missing key is a contract violation. A null value may express an intentional abstention.

In Pydantic v2, a nullable type without a default remains required. `extra='forbid'` rejects unexpected properties and `strict=True` reduces coercion. `Ticket.model_json_schema()` generates the corresponding JSON Schema. A provider may support only part of the generated schema, so test its supported subset before deployment. Keep full application-side validation regardless of provider capabilities.

A domain owner should define what the labels mean. For example, high urgency might require an explicit deadline or service interruption. Otherwise different annotators and models will make different reasonable interpretations. Schema validity cannot resolve an undefined policy.

### Why confidence is not automatically a probability

The rough design included a confidence field between zero and one. That makes the number structurally valid, but does not establish that 0.8 corresponds to an 80% chance of correctness.

Calibration is a separate empirical property. If a system emits predictions with confidence near 0.8, approximately 80% of those predictions should be correct under the target distribution for that confidence to be calibrated. Evaluate reliability diagrams, Brier scores and selective risk as acceptance thresholds vary. A self-reported number may be poorly calibrated, particularly after model changes or distribution shift.

For this minimal lab we omit confidence entirely. A production system can add independently calibrated uncertainty or a review policy based on observable evidence.

### Evidence is a stronger starting point

A richer version of the schema can attach source spans to each extracted field. Use character offsets against an immutable source document and verify that the quoted evidence actually matches the document. The evidence must still support the proposed value; substring matching alone cannot establish entailment. For instance, the phrase 'not urgent' contains the word 'urgent' but implies something different.

Separate evidence presence, evidence correctness and field correctness in evaluation. This makes disagreement diagnosable and makes a human review surface substantially more useful.

## 8. Validation, provenance and authorization

There are several layers of reliability. Each catches a different type of failure.

**Transport:** Did the request complete, or did it time out, return an error or produce a refusal? A truncated response must not become a successful record just because a permissive parser can recover part of it.

**Syntax:** Can the response be parsed into an object? A Markdown code fence is not a JSON object until it has been explicitly transformed.

**Schema:** Does the object contain the expected fields and types? Are enum values and length bounds respected?

**Semantics:** Do those values correspond to the input and the domain policy? Is the requested action appropriate?

**Authority:** Is the current user permitted to perform the action, and has the necessary confirmation occurred?

These layers should be distinct in logs and code. A production client might validate a response as follows:

```python
from pydantic import ValidationError

def parse_candidate(raw: str):
    try:
        return Ticket.model_validate_json(raw)
    except ValidationError:
        return None
```

The caller must independently handle refusal, truncation and transport failures before this function. A robust implementation should also retain structured error categories rather than collapse every failure into None.

A valid candidate then goes to a reviewer or to a domain-specific validator. Never execute a payment, send a message or modify a customer account simply because an LLM generated a valid object.

### Prompt injection is not a JSON syntax error

Consider a support message that contains instructions telling the extraction model to assign the issue to another customer. The message is untrusted input. A model may obey the embedded instructions and return a perfectly valid ticket. Grammar constraints do not provide a security boundary against this kind of semantic manipulation.

Use independent authorization, scoped capabilities, trusted identities from the application rather than model-generated identifiers, and human confirmation where needed. For updates, use optimistic concurrency controls such as a record version to prevent an old proposal from overwriting a newer edit. Idempotency keys help prevent duplicate effects when requests are retried.

The architecture should resemble a compiler and transaction processor more than a chatbot that directly operates the database. The model proposes; trusted software decides whether the proposed operation is legal and applicable.

---

## 9. The economics of language and retries

The draft's language-tax argument is worth retaining, but only with the correct denominators.

Anthropic's June 2025 engineering account reports approximately four times as many tokens for agents as for chat, and fifteen times for multi-agent systems. The same account reports that its multi-agent research configuration substantially improved its internal research benchmark (Anthropic, 2025).

These figures describe different computational workflows, not controlled form-versus-chat experiments. The additional computation may be valuable when it buys parallel exploration, tool use or better evidence. It may be wasteful when it simply repeats a predictable transformation.

To measure an actual interface's economics, account for input, output, cached tokens where applicable, tool calls, retries and human correction time. The schema itself can add input tokens, and JSON punctuation can add output tokens. Structured generation is not inherently shorter than natural language.

### Deriving the retry tax

Suppose an attempt costs c, succeeds with probability p, and repeated attempts are independent and identically distributed. If we retry until success, the number of attempts follows a geometric distribution. Its expected value is 1/p, so expected cost is c/p.

If we allow at most K attempts, the chance of obtaining a success is 1 − (1 − p)ᴷ. The expected number of attempts is the sum of the probabilities of reaching each attempt, which is [1 − (1 − p)ᴷ]/p for p > 0.

![Retry cost](figures/retries.png)

*Figure 2. Expected attempts as a function of success probability under an independent, unlimited retry model. This is an analytical illustration, not measured API behavior.*

Real retries are often correlated. A model may repeat the same error, or a repair prompt may improve the probability of success at a higher token cost. More importantly, an application may detect a schema failure but not a semantic error. If it retries only on structural failures, the retry probability does not correspond to the probability of a correct answer.

A more useful empirical measure is total cost divided by the number of accepted, independently verified correct tasks. Include all failed requests in the numerator. Report acceptance coverage and residual error separately. If no tasks succeed, the cost per success is undefined or effectively unbounded, not zero.

### A hypothetical engineering calculation

Imagine a free-form pipeline costing one cent per attempt, with a 0.7 probability of structural validity and 0.9 semantic correctness conditional on validity. Its probability of producing an immediately correct record is 0.63. Suppose a constrained pipeline costs 1.2 cents but is structurally valid whenever generation completes, with conditional semantic accuracy of 0.9. Under an ideal verifier and independent retries, the costs per success are roughly 1.59 cents and 1.33 cents respectively.

Those numbers are illustrative assumptions, not benchmark results. If grammar overhead rises or semantic quality falls, the ordering can reverse. This is why the correct comparison uses observed end-to-end task costs rather than a universal multiplier.

## 10. Agents, coordination and state

Multi-agent systems make the consequences of ambiguous interfaces especially visible. Each agent must communicate its observations, decisions and work status to other components. Natural language is useful for exploratory discussion, but it is a fragile representation for precise shared state.

Cemri et al. (2025) analyze multi-agent failures and organize fourteen failure modes into system design, inter-agent misalignment and verification or termination problems. Their taxonomy shows why adding more agents does not automatically solve the engineering problem. It does not prove that unstructured text alone causes all observed failures.

An engineering response is to define explicit message contracts for the information that must survive handoffs: task identifier, state version, artifact identifier, dependency list, status, validation report and unresolved questions. The narrative explanation can remain available as supplementary information.

Consider a code-generation workflow. A worker returns a patch and a natural-language claim that tests pass. Instead of accepting that claim, the orchestrator consumes the patch artifact, executes a fixed test suite in an isolated environment, and records the actual exit code and logs. The structured status should be generated from observed test execution, not merely from the agent's confidence.

This principle applies equally to a single model. Many tasks can be solved with a deterministic workflow that invokes an LLM at a few well-defined decision points. An autonomous loop is appropriate when the necessary sequence of actions cannot be determined in advance. Use the simplest control architecture that meets the task's requirements.

A useful research comparison would hold the base model, tool access and budget constant while varying the communication protocol. Measure coordination errors, successful task completion, duplicate work and time to completion. Include communication overhead from schemas themselves. That would isolate the benefits of typed handoffs more directly than comparing unrelated agent systems.

## 11. Generative interfaces and human-computer interaction

There are at least three useful interaction patterns.

**Prompt-driven:** The user describes an open-ended goal. Appropriate for exploration, brainstorming, explanation and tasks whose output cannot be specified in advance.

**Guided conversation:** The model asks a targeted question when information is missing or presents a small number of options. Useful when the task is partially specified and the user's preferences matter.

**Direct manipulation:** The application exposes editable objects and controls. Useful for repeated operations, comparison, stateful exploration and predictable workflows.

The patterns are complementary. A user might start with a conversational request, inspect a generated dashboard, edit filters directly, and ask a follow-up question in natural language. The state is not lost when the user switches modalities.

Amershi et al. (2019) synthesize and evaluate eighteen guidelines for human-AI interaction. Among the relevant themes are communicating what the system can do, facilitating correction, making dismissal easy and supporting user control. These are not simply aesthetic rules: they influence whether a human can detect and recover from model failures.

There are also important counterexamples to the claim that forms are always preferable. A 2025 HCI+NLP study comparing public-service access interfaces in India examines a form-based application and a voice-first conversational alternative. Its findings motivate attention to literacy, language and digital familiarity. Since the systems differ in more than interface modality, the study is not a clean causal estimate of the benefit of voice alone. It nevertheless reminds us that a form designed for an experienced software engineer may be difficult for a different population.

### Declarative generative UI

Google's A2UI project proposes a declarative representation of interface components and their data bindings. An agent can describe the interface it wants presented without generating arbitrary executable frontend code. The host application retains control over the component catalog, rendering and interaction handling (Google, 2025).

This provides a useful separation of responsibilities. A model chooses a layout and components appropriate to a task. A trusted renderer implements them. The host validates the proposed bindings and routes actions through its own permissions and business logic.

For example, a ticket review surface might contain editable fields, an evidence panel, a warning about missing urgency and a submit action. The model should not be able to redefine the meaning of submit or create new privileged actions outside the allowed catalog.

Macaron-A2UI (2026) investigates model training for generating lightweight interactive UI actions and introduces benchmark-based evaluation. A September 2026 preprint, *Toward Frontier-Quality Declarative UI Generation at Small-Model Cost*, investigates catalog-conditioned generation and reports that a fine-tuned 4B student approaches its teacher on selected semantic and visual metrics in two React/TypeScript domains. These are preliminary, domain-specific results; they motivate studying component catalogs as a way to reduce the complexity of generation, not a claim that small models universally replace frontier systems.

### A useful design analogy

The model is like a compiler front end for ambiguous human intent. The schema resembles an intermediate representation. The UI renderer and action dispatcher resemble a trusted execution environment. The analogy is imperfect: natural-language intent is not generally unambiguous and the model can produce a wrong intermediate representation. But it highlights a design opportunity: constrain the interfaces between probabilistic and deterministic components.

---

## 12. Building the companion laboratory

The companion lab runs without a GPU or external API. Its purpose is to teach the difference between structural compliance and semantic correctness before readers spend money on model evaluations.

We create 240 synthetic support tickets with known ground truth. Some identity, category and urgency values are deliberately absent. The same ground-truth records are passed to two mock generators. Both inject the same semantic error every sixth record. The free-form mock additionally prepends prose every fourth record and removes a required field on the following record. The structured mock returns valid JSON with every required field.

This is **controlled fault injection**, not a real language-model benchmark. The invalid-output rates and semantic-error rates are chosen by design. Their value is to test the evaluator and show how different denominators can lead to different conclusions.

The strict validator rejects malformed output or missing fields. Each of the four fields contributes to an unconditional field-accuracy metric; all four are counted wrong if the record cannot be parsed. Exact-record accuracy counts an example correct only if every field matches.

The executed results are:

- Free-form mock: 50% structural validity, 41.67% exact-record accuracy and 47.92% unconditional field accuracy.
- Structured mock: 100% structural validity, 83.33% exact-record accuracy and 95.83% unconditional field accuracy.
- Conditional exact-record accuracy among valid records: 83.33% for both mocks.

![Fault injection results](figures/reliability.png)

*Figure 3. Measured behavior of two deterministic mock generators with deliberately injected faults. The differences are consequences of the experiment design, not evidence of an actual LLM improvement.*

The last metric is the most revealing. The valid records in both conditions have identical conditional semantic accuracy. The improved unconditional accuracy comes from removing structural failures, not from making the model better at understanding a message.

Try changing the error schedule. If semantic errors occur disproportionately in malformed records, conditional accuracy may differ across the two pipelines even though their underlying semantic predictions are identical. Conditioning on successful parsing can create selection bias. This is why reporting both unconditional and conditional metrics matters.

### Running the lab

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python lab.py
python -m unittest -v
```

The script writes the dataset, individual output records, aggregate results and three figures. Six tests verify missing-field rejection, extra-field rejection, required nullable fields, the existence of valid but wrong outputs, metric behavior and probability normalization.

### Replace the mock with a real model

The optional live harness sends the same schema description and message to the same selected model in both conditions. The strict condition additionally passes the provider's JSON Schema response format. It alternates order by example, records failures, refusals, finish reasons, usage, latency and exact-match results, and disables automatic SDK retries.

```bash
export OPENAI_API_KEY='YOUR_KEY'
python live.py --model YOUR_SUPPORTED_MODEL --n 20
```

This makes forty requests and may incur charges. A compatible trusted local endpoint can be supplied with `--base-url`. Confirm that the selected endpoint actually supports strict structured generation, including the schema's constraints. An unsupported schema is an experimental failure to record, not a reason to silently switch modes.

The live harness has been syntax checked but not executed against any model in preparing this article. No empirical model accuracy, token savings or latency results are claimed from it.

## 13. Designing a real comparative experiment

A serious study should use two experiments, not one.

### Experiment A: generation contract

Select a fixed model snapshot, a fixed independently labeled dataset and a consistent schema description. Compare prompt-only generation with strict schema-constrained generation. Optionally include JSON mode as a third condition: syntactically valid JSON is not necessarily schema-compliant JSON.

Freeze prompt text, temperature where supported, maximum output budget and request settings as closely as possible. Alternate or randomize execution order to reduce systematic time effects. Record model versions, schema compilation costs and server configuration. Use identical validation and semantic grading code in every condition.

Measure structural validity, exact record match, field-level accuracy, abstention coverage, latency percentiles and token usage. Report refusals and truncation separately. Include every attempted request in the denominator. For summaries, exact string match may be too harsh; define a separate rubric with independent human evaluation or appropriately validated automated measures.

For paired exact-match outcomes, estimate the difference by resampling examples jointly across conditions. This preserves pairing. If messages belong to repeated customers or shared templates, resample by group rather than pretending all messages are independent. McNemar's test can assess a paired binary success difference, but an effect size and confidence interval are more informative than a p-value alone.

### Experiment B: interaction modality

Keep the underlying model, generation contract and validation pipeline fixed. Give participants comparable tasks in a chat interface and an editable form or dashboard. Randomize or counterbalance the order to mitigate learning effects. Include both experienced and inexperienced users and relevant accessibility needs.

Measure completion time, errors, correction effort, successful task completion, perceived workload and user preference. Track how often users need to clarify their intent or revisit earlier state. Include tasks that favor conversation as well as tasks that favor direct manipulation.

Only this second experiment can directly test the claim that an interface improves human performance. A decoder benchmark cannot substitute for it.

### Experiment C: operational reliability

Use an isolated test application and inject stale state, invalid field values, ambiguous evidence, network timeouts and duplicate requests. Confirm that the system does not commit unauthorized or invalid operations. Measure error recovery and duplicate side effects. This tests the execution contract rather than the model's ability to write JSON.

---

## 14. Research directions and practical recommendations

**Distribution-preserving decoding.** Can approximate future-validity estimates reduce semantic distortion without introducing unacceptable inference overhead? Compare local masking with grammar-aligned sampling on small problems where exact conditioning is computable, then test larger tasks.

**Schema-aware learning.** Does fine-tuning on a diverse family of schemas improve zero-shot generalization to new constraints? Separate memorized field names from understanding the underlying semantics. Hold out entire schema families rather than random examples of the same schema.

**Adaptive representation.** When should a model generate prose, a form, a dashboard or a mixture? Train or evaluate routing policies against human task completion and correction effort rather than only visual similarity to a reference UI.

**Calibrated abstention.** Study the accuracy-coverage trade-off when models can emit unknown values. Avoid rewarding models for filling all fields if evidence is missing. Test distribution shift and contradictory inputs.

**State consistency in agents.** Compare natural-language handoffs with versioned structured events under matched budgets. Measure lost information and incorrect state transitions. Investigate whether useful narrative context is lost by overly restrictive message contracts.

**Human correction as feedback.** A structured UI makes field-level corrections observable. Can those corrections improve future extraction without collecting unnecessary personal information or reinforcing noisy labels? Consent, retention and dataset quality matter.

**Security of generated interfaces.** Test malicious input that attempts to introduce untrusted components, unsafe bindings or privileged actions. The model must not decide what permissions it has. Evaluate sandboxing, validation and authorization separately.

For a product team deciding what to build tomorrow, start with a single repeated workflow. Define its state, admissible outputs and failure costs. Use a language model only for interpretation steps where deterministic rules are insufficient. Add strict decoding where the endpoint supports it, validate every output locally, and show users the result in a surface they can inspect and correct. Measure the resulting workflow before expanding to a general autonomous system.

## 15. Conclusion

Chat made language models accessible because it exposed their generality without requiring developers to design every possible workflow. That is a strength worth preserving.

But natural language is not an ideal storage format for every application state, nor is a fluent answer a certificate of correctness. The same model can operate behind an editable form, a structured tool call, a research dashboard or an ordinary conversation.

Formal grammars help constrain what the model can emit. Typed schemas help specify what software expects. Domain validation helps check whether the proposed values are meaningful. Authorization determines whether those values can become actions. Human-centered design determines whether people can understand and correct the result.

None of these mechanisms eliminates uncertainty. Together, they give us a way to manage it.

Perhaps the most important interface innovation of the language-model era will not be replacing every button with a text box. It will be learning when natural language is valuable and when software should take over.

The model can understand the sentence. The application can maintain the state. The person can remain in control.

---

## References

- Shneiderman, B. (1983). Direct Manipulation: A Step Beyond Programming Languages. [IEEE Computer](https://doi.org/10.1109/MC.1983.1654471).
- Horvitz, E. (1999). Principles of Mixed-Initiative User Interfaces. [CHI](https://doi.org/10.1145/302979.303030).
- Amershi, S., et al. (2019). Guidelines for Human-AI Interaction. [CHI](https://doi.org/10.1145/3290605.3300233).
- Geng, S., Josifoski, M., Peyrard, M., and West, R. (2023). Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning. [EMNLP](https://aclanthology.org/2023.emnlp-main.674/).
- OpenAI. (2024). Introducing Structured Outputs in the API. [Engineering announcement](https://openai.com/index/introducing-structured-outputs-in-the-api/).
- OpenAI. Structured model outputs. [Technical documentation](https://developers.openai.com/api/docs/guides/structured-outputs).
- Park, K., Wang, J., Berg-Kirkpatrick, T., Polikarpova, N., and D'Antoni, L. (2024). Grammar-Aligned Decoding. [NeurIPS](https://papers.nips.cc/paper_files/paper/2024/hash/2bdc2267c3d7d01523e2e17ac0a754f3-Abstract-Conference.html).
- Dong, Y., et al. (2024). XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models. [arXiv:2411.15100](https://arxiv.org/abs/2411.15100).
- Geng, S., et al. (2025). Generating Structured Outputs from Language Models: Benchmark and Studies. [arXiv:2501.10868](https://arxiv.org/abs/2501.10868).
- Cemri, M., et al. (2025). Why Do Multi-Agent LLM Systems Fail? [NeurIPS](https://arxiv.org/abs/2503.13657).
- Anthropic. (2025, June 13). How we built our multi-agent research system. [Engineering account](https://www.anthropic.com/research/multi-agent-research-system).
- Real-world application of large language models for automated TNM staging using unstructured gynecologic oncology reports. (2025). [npj Precision Oncology](https://www.nature.com/articles/s41698-025-01157-4).
- First Impressions from Comparing Form-Based and Conversational Interfaces for Public Service Access in India. (2025). [HCI+NLP](https://aclanthology.org/2025.hcinlp-1.6/).
- Google. (2025). Introducing A2UI: An open project for agent-driven interfaces. [Google Developers Blog](https://developers.googleblog.com/en/introducing-a2ui-an-open-project-for-agent-driven-interfaces/).
- Kumar, V., Kanishka, and Mandora, B. (2026). Structure Tax: How Structured Output affects LLMs Performance. [arXiv:2610.12056](https://arxiv.org/abs/2610.12056). Preprint.
- StructureBench: A Unified Benchmark Suite for Multi-Scenario Structured Generation Tasks with On-Device Models. (2026). [IJCAI](https://ijcai.org/proceedings/2026/267).
- Macaron-A2UI: A Model for Generative UI in Personal Agents. (2026). [arXiv:2605.24830](https://arxiv.org/abs/2605.24830). Preprint.
- Toward Frontier-Quality Declarative UI Generation at Small-Model Cost. (2026). [arXiv:2609.04184](https://arxiv.org/abs/2609.04184). Preprint.
- Tan, Z., D'Souza, J., and Auer, S. (2026). Diagnosing the limits of large language models for structured scientific evidence extraction. [International Journal on Digital Libraries](https://doi.org/10.1007/s00799-026-00449-9). Further reading on domain evidence extraction.
- Pydantic. [JSON Schema documentation](https://docs.pydantic.dev/latest/concepts/json_schema/).
- JSON Schema. [Specification](https://json-schema.org/specification).

**Research integrity:** This article is a selected literature synthesis, not a systematic review. Primary-source abstracts, publication pages and selected reported findings were consulted; not every cited paper was read in full. The offline experiment is deterministic fault injection and the numerical probability and cost examples are analytical. No live model or human usability study was conducted. The original draft's unverified same-task cost and reliability multipliers and ambiguous paper links were removed. Review the AI-assisted text and code before publication.
