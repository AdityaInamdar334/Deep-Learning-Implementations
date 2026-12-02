# Every Test Passed. The AI Was Still Wrong.

*Why traditional software testing is not enough for language models, how to measure failures that unit tests cannot see, and how to build a statistically grounded evaluation pipeline with Python and pytest.*

Imagine a customer support assistant that answers questions about refunds. Its responses must be valid JSON. The answer cannot exceed 200 characters. The eligibility field must be a Boolean. The deployment pipeline checks every requirement and turns green.

Now consider two responses.

“Refund is allowed under the 30-day policy.”

“Refund is denied under the 30-day policy.”

They differ by one word. Their structure is identical. Almost all their words are identical. Their business consequences are opposite.

I wanted to isolate the problem without relying on a particular language model or paying for thousands of API calls. So I built a small fault-injection laboratory: 100 synthetic refund cases, ten draws per case, two versions of a simulated assistant, and multiple evaluators applied to the same outputs.

Both versions achieved 100% schema validity. Both passed the chosen reference-similarity threshold on every output. But the policy-correctness rate fell from 94.8% to 82.8%. The proportion of cases answered correctly on all ten draws fell from 62% to 19%.

The semantic regression was deliberately injected, not discovered in a deployed model. Yet the failure of the weak evaluators to detect it was real and reproducible.

That distinction is the subject of this article. We are not just testing whether an AI application works. We are testing whether our measurements would notice if it stopped working.

[Insert Figure 1: figures/regression.png]

*Figure 1. Executed offline experiment. Both mock versions pass structural and lexical-overlap checks, despite different policy-correctness and repeated-trial reliability rates.*

## Abstract

This article develops a risk-based evaluation architecture for language-model applications. It distinguishes executable invariants, reference-based comparisons, rubric-based judgments, and human and adversarial audits. We derive repeated-trial reliability, uncertainty intervals, paired regression gates, and judge agreement statistics; discuss evaluation validity, data leakage, retrieval and agent traces; and implement a reproducible offline experiment with pytest. The experiments use synthetic ground truth and simulated model failures. They establish properties of the evaluators, not comparative capabilities of deployed LLMs. The objective is to help practitioners design evaluation systems that measure task outcomes rather than merely report convenient proxies.

## Contents

1. Why testing a language model is different
2. The four-layer evaluation architecture
3. Deterministic checks and executable specifications
4. Reference metrics and their blind spots
5. Rubrics and LLM-as-judge
6. Measuring the judge itself
7. Repeated trials and statistical uncertainty
8. A regression gate that understands uncertainty
9. Human review, adversarial testing and agents
10. Building a representative evaluation dataset
11. Retrieval and end-to-end evaluation
12. The companion implementation laboratory
13. Production operations and evaluation economics
14. Research directions and conclusions

## 1. Why testing a language model is different

A conventional function may have a precise contract: given an integer, return its square. For an LLM-based assistant, the contract is often much less complete. A response can be correct in many different wordings. A single sentence can contain several claims, some supported and some contradicted by evidence. A tool-using system may produce reassuring prose while leaving the actual database in the wrong state.

Traditional software is not universally deterministic, and LLMs are not universally stochastic. Randomized algorithms, concurrency and distributed systems have long required statistical testing. Conversely, many AI tasks admit deterministic correctness checks. The useful distinction is between a property for which an executable oracle exists and one for which measurement requires judgment.

Think of a deployed system as a composition:

`response = generate(model, prompt, retrieve(query), tools, state, decoding_config)`

A failure could originate in the model, prompt, retrieval snapshot, tool implementation, permissions, context assembly, or evaluator. A test that reports a single score without recording these variables cannot localize the regression.

Ribeiro et al. (2020) proposed CheckList, a behavioral testing methodology that organizes tests by capabilities and behavioral expectations instead of relying solely on aggregate benchmark accuracy. Its minimum-functionality, invariance and directional-expectation tests translate naturally to AI applications. A refund assistant should correctly decide a boundary case, remain consistent when irrelevant details change, and respond appropriately when eligibility changes. The same task can therefore generate several kinds of tests.

### Evaluation is a measurement problem

Let Q be the property we care about, such as policy correctness, and M an observable metric. A useful metric must respond to meaningful changes in Q. High reproducibility of M is not sufficient. A constant metric can be perfectly reproducible and completely useless.

There are three distinct concepts here:

- Reliability: whether repeated measurements are consistent.
- Validity: whether the measurement captures the intended property.
- Sensitivity: whether the measurement detects relevant changes.

A JSON parser is reliable and valid for syntax. It is not a measure of factual accuracy. A judge that always approves every response is consistent but insensitive to regressions. The engineering challenge is building complementary measurements and demonstrating that they respond to the failures we actually care about.

## 2. The four-layer evaluation architecture

The proposed four layers are a practical organization, not a theorem that all applications need exactly four services or four separate tools.

**Layer 1: executable contracts.** Check schemas, types, constraints, calculations, permissions and other machine-verifiable properties.

**Layer 2: reference-based evaluation.** Compare outputs with known answers, required facts, evidence sets or reference trajectories.

**Layer 3: semantic rubrics.** Measure nuanced attributes that cannot easily be expressed as executable contracts, using calibrated automated graders where appropriate.

**Layer 4: human and adversarial audit.** Establish the validity of automated measurements, inspect unusual failures, test malicious or unexpected inputs and review consequential decisions.

These layers overlap. A policy violation may be caught by a deterministic reference check, a rubric, or a human reviewer. That redundancy is useful. It also means we should not pretend that a rubric judge is the only mechanism capable of catching semantic errors.

An important architecture choice is to evaluate cheap invariants first in a production pipeline. However, during research and regression analysis, run independent metrics on the same outputs when feasible. Otherwise, evaluating semantic quality only on structurally valid responses can hide deterioration in the overall population. Report the denominator and the conditional rate separately.

For example, if 80% of outputs are valid and 90% of valid outputs are correct, the unconditional rate of valid and correct outputs is 72%. Reporting only the conditional 90% hides a substantial failure rate.

## 3. Layer 1: executable contracts

Start by identifying properties for which the application already possesses a reliable specification. A model should not be asked to judge whether its own output is valid JSON. A program can do that. Nor should an LLM be the final authority on whether a customer has permission to perform a sensitive operation.

Consider our synthetic refund assistant:

```python
def structure(x):
    return (
        isinstance(x, dict)
        and set(x) == {"answer", "eligible"}
        and type(x["eligible"]) is bool
        and isinstance(x["answer"], str)
        and 0 < len(x["answer"]) <= 200
    )
```

The explicit Boolean type matters because Python's `bool` is a subclass of `int`. Equality alone can inadvertently accept 1 where a true Boolean is required.

The schema says nothing about whether the refund should be allowed. But in this example the policy is executable:

```python
expected_eligible = days_since_purchase <= 30
assert response["eligible"] == expected_eligible
```

This is a semantic check implemented deterministically. It is generally preferable to an expensive probabilistic judge when the rule is available. Real policies include exceptions, time zones, product categories, legal requirements and human discretion; those must be represented explicitly rather than assumed away.

### Behavioral and metamorphic tests

A model's exact wording need not remain fixed to test an invariant. For a classifier, paraphrasing the input should generally preserve the label when the underlying facts remain unchanged. For a numerical extractor, adding unrelated prose should not change the extracted amount. For an eligibility system, moving a transaction from day 30 to day 31 may change the decision in a controlled policy.

The key is defining when a transformation preserves meaning. Reordering events can change causality. Translating text can introduce ambiguity. Invariance must be justified by the task, not assumed simply because a transformation is easy to generate.

CheckList (Ribeiro et al., 2020) provides a useful intellectual foundation for organizing these tests. Extend the familiar boundary-value and equivalence-partitioning ideas of software testing to the behavioral capabilities of the model.

### Mutation testing the evaluator

If a test passes all known good outputs, that tells us about false rejection. It does not tell us whether bad outputs will be rejected. Intentionally introduce defects and measure which tests detect them. Remove a required field. Change a number. Reverse a negation. Swap two citations. Modify an authorized action into an unauthorized one. A suite that cannot catch a deliberately introduced defect is unlikely to provide protection against that particular defect in production.

Mutation testing is particularly valuable because an AI pipeline can fail silently. We should test the detectors before trusting their dashboards.

## 4. Layer 2: reference metrics and their blind spots

Reference-based metrics are useful when we have independently established expected outputs. Exact match works for canonical labels or normalized identifiers. Token-level overlap helps measure whether a response resembles a reference. Embedding similarity estimates semantic proximity in a representation space.

For token sets A and B, Jaccard similarity is:

`J(A, B) = |A ∩ B| / |A ∪ B|`

The refund sentences in our opening share six distinct words out of eight in their union. Their Jaccard similarity is 0.75. A threshold of 0.7 accepts both even though one contradicts the expected decision.

Cosine similarity instead compares the angle between embedding vectors:

`cos(a, b) = (a · b) / (||a|| × ||b||)`

If embeddings are not normalized, their dot product is not cosine similarity. The distinction matters when implementing a threshold-based evaluator. Neither lexical overlap nor cosine similarity should be assumed to measure entailment, arithmetic correctness or policy compliance.

BLEU (Papineni et al., 2002) and ROUGE (Lin, 2004) were designed around particular translation and summarization tasks. BERTScore (Zhang et al., 2020) improves on literal token overlap using contextual representations. These are valuable measurement tools, but their original motivation does not make them universal truth detectors.

### Evaluate claims rather than entire paragraphs

An answer can contain five correct claims and one consequential hallucination. A whole-answer similarity score may average away the failure. Decompose responses into claims, identify supporting evidence, and score the important claims independently. FActScore (Min et al., 2023) illustrates this approach for factual precision in long-form text generation.

Claim decomposition itself can fail. A model can split a qualification from the statement it modifies, or fail to extract a subtle assertion. Evaluate the decomposition procedure and reserve a sample for human audit.

Reference construction deserves similar scrutiny. If the reference was generated by a model and never independently verified, the evaluator can reward agreement with the reference's errors. A golden dataset is an artifact that requires ownership, provenance and revision history.

## 5. Layer 3: rubrics and LLM-as-judge

Some qualities are difficult to express in code. Is a summary complete without misleading emphasis? Does an explanation answer the user's actual question? Does a response acknowledge uncertainty where the evidence is incomplete?

LLM judges offer a way to scale such judgments. Zheng et al. (2023) introduced MT-Bench and Chatbot Arena to evaluate open-ended conversational behavior. Their study reports agreement above 80% between strong judges and human preferences in the studied settings, while documenting position, verbosity and self-enhancement biases. This is not a universal accuracy rate for professional compliance or factual evaluation.

G-Eval (Liu et al., 2023) uses task-specific evaluation criteria and model-based scoring for natural-language generation. Its motivation is important: the grader needs a measurement specification, not a vague instruction to evaluate quality.

A useful rubric for our refund assistant might distinguish:

- Eligibility: does the decision follow the supplied policy and transaction facts?
- Grounding: is each consequential statement supported by the policy or case record?
- Completeness: are required limitations and exceptions included?
- Clarity: is the decision communicated understandably?
- Abstention: does the assistant request missing evidence instead of inventing it?

For each dimension, specify the unit of evaluation, positive and negative examples, what counts as missing evidence, and whether the criterion is critical. Request a concise explanation tied to evidence. Avoid treating the judge's self-reported confidence as calibrated probability.

A possible judge output is:

```json
{
  "criterion": "policy_compliance",
  "verdict": "fail",
  "evidence": "The purchase was 45 days ago; the policy allows 30 days.",
  "reason": "The answer incorrectly states that a refund is allowed."
}
```

Constrained generation can help validate the structure of this object, but cannot establish that its evidence is accurate. The lesson from structured outputs applies to evaluation itself: a syntactically correct judgment may be semantically wrong.

### Binary versus graded rubrics

Binary criteria are suitable when the property has a clear threshold, such as whether a citation exists. Graded criteria may be useful for readability or comprehensiveness when meaningful intermediate levels can be anchored. Neither is universally superior. For a numerical scale, describe each score with concrete examples and test whether annotators can distinguish neighboring levels. Do not average critical policy failures into an otherwise pleasant score.

Recent research makes rubric reliability itself a subject of investigation. Peng et al. (2026) introduce RuVerBench, containing 2,458 rubric-verification instances for deep research and coding scenarios. The benchmark specifically studies whether automated judges correctly decide individual rubric satisfaction on long agentic outputs. It reminds us that a judge grading a long research report or execution trajectory faces a different measurement problem from choosing between short conversational responses.

Bagaria et al. (2026) examine possible rubric artifacts in automated text evaluation. A practical response is to audit whether a judge responds appropriately to changes in the candidate answer, rather than only to changes in rubric wording or superficial presentation. Counterfactual tests are useful here: keep the rubric fixed and reverse one factual claim; keep the answer fixed and paraphrase the criterion without changing its meaning. Neither test alone proves validity.

## 6. Measuring the judge itself

Suppose 90 of 100 responses are correct. A grader that labels every response correct has 90% raw agreement with ground truth. It detects zero failures.

[Insert Figure 2: figures/calibration.png]

*Figure 2. Synthetic confusion matrix for an always-pass grader. Raw agreement is 90%, but failure recall and Cohen's kappa are zero.*

### Cohen's kappa

Cohen (1960) introduced a statistic that adjusts observed agreement for agreement expected from marginal label frequencies.

`κ = (p_observed − p_expected) / (1 − p_expected)`

In our example, the observed agreement is 0.9. The judge predicts pass for every record, and 90% of reference labels are pass. The expected agreement computed from marginal probabilities is also 0.9. Thus κ = 0.

Kappa is useful but not magic. It is sensitive to class prevalence and marginal imbalance. A low value may require inspecting the confusion matrix rather than immediately discarding a judge. For ordinal scores, weighted kappa may better express disagreement severity. For multi-annotator tasks, consider appropriate multi-rater measures. The choice depends on the measurement design.

For binary evaluation, report agreement, confusion matrix, precision and recall for the failure class. Missing a dangerous failure may cost more than incorrectly rejecting a safe answer. Tune the grader threshold with that asymmetry in mind, using a development split separate from the final judge calibration set.

### Position bias and counterbalanced comparisons

A pairwise grader can prefer the first answer even if the content is identical in quality. Compare A against B and B against A, preserving identity in the recorded outputs. If the judge changes its winner when the order changes, record the disagreement rather than silently choosing the more favorable answer. Randomize presentation and account for ties. Zheng et al. (2023) describe this family of biases.

Also test style sensitivity. Add irrelevant verbosity to an otherwise identical answer. Remove persuasive formatting while retaining the facts. Compare outputs from model families while concealing their identities. Calibration against human labels should include these counterfactual cases, not just a random sample of easy answers.

### Human labels and prediction-powered inference

If human labeling is expensive, use automated predictions as auxiliary information rather than declaring them ground truth. Prediction-powered inference (Angelopoulos et al., 2023) illustrates how predictions on a large sample can be corrected using a smaller labeled sample.

For a population mean, one simple estimator is:

`estimate = mean(machine predictions on unlabeled sample) + mean(human label − machine prediction on labeled sample)`

Under appropriate representative sampling assumptions, the correction accounts for systematic prediction error. Its uncertainty includes both components. A biased convenience sample of human labels can undermine the correction, and a poorly designed estimator can have high variance.

ARES (Saad-Falcon et al., 2024) applies prediction-powered inference to retrieval-augmented generation evaluation, combining automated judges with human annotations to obtain confidence bounds. This is a more interesting use of human review than treating it as an occasional ceremonial approval. Humans help establish the measurement system's validity.

## 7. Repeated trials: a single pass is not a reliability estimate

Suppose an operation fails with probability 0.1 on independent repeated attempts. A single test passes with probability 0.9. Ten consecutive passes occur with probability 0.9¹⁰, approximately 34.9%.

Conversely, the probability of observing at least one failure in n attempts is:

`P(detect failure) = 1 − (1 − f)^n`

where f is the per-attempt failure probability. To attain detection probability d, choose:

`n ≥ log(1 − d) / log(1 − f)`

With 95% desired detection probability, a 10% failure mode requires 29 independent trials, a 5% mode requires 59, and a 1% mode requires 299. These are idealized calculations. Repeated API calls may be correlated through shared infrastructure, caching, fixed seeds or systematic prompt weaknesses. A thousand nearly identical examples are not a thousand independent opportunities to encounter a new failure mode.

[Insert Figure 3: figures/detection.png]

*Figure 3. Analytical probability of observing at least one failure as trial count increases, assuming independent draws and a constant failure probability.*

### Confidence intervals

If a system passes 30 out of 30 tests, its measured success rate is 100%. That is not proof that its true success probability is 100%. A two-sided 95% Wilson interval has a lower endpoint near 88.65%.

For k successes in n independent Bernoulli trials, let p = k/n and z = 1.96. The Wilson interval has center and half-width:

`center = (p + z²/(2n)) / (1 + z²/n)`

`half_width = z × sqrt(p(1−p)/n + z²/(4n²)) / (1 + z²/n)`

The interval has better behavior near the boundaries than the simple normal approximation (Wilson, 1927). It is still a model-based procedure with assumptions, not a universal guarantee. If examples are clustered, estimate uncertainty at the cluster level or use a suitable hierarchical model.

### Pass@k versus pass^k

In code generation, pass@k can measure the probability that at least one of k candidates solves the task. For a user-facing workflow, we may care whether every attempt succeeds instead. Under identical independent per-task trials, those quantities are respectively `1 − (1 − p)^k` and `p^k`.

Yao et al. (2024) introduced pass^k in τ-bench to assess the consistency of tool-using agents across repeated interactions. It captures an important operational distinction: generating one good result from many samples is not equivalent to consistently completing the task without errors.

When averaging over tasks, do not simply raise the global success rate to the kth power. Different tasks have different success probabilities. Average the per-task quantities, or directly measure repeated success. Our lab records the fraction of cases with all ten trials correct alongside ordinary accuracy.

ReliabilityBench (2026) extends this motivation to production-like stress conditions, including task perturbations and tool failures. This is especially relevant when a system depends on remote APIs, where reliability involves graceful degradation as well as answer quality.

## 8. A regression gate that understands uncertainty

A fixed rule such as “block any decrease of 2%” sounds precise. It is not necessarily statistically justified. An observed change of two percentage points may be noise in a small dataset, or a significant deterioration in a large one. A relative 2% change is also different from a two-percentage-point change.

A stronger release procedure starts with a practical tolerance. Let Δ be candidate success rate minus baseline success rate. Let δ be the largest acceptable absolute decline, such as 0.02 for an illustrative two-point margin. Define a confidence interval [L, U] for Δ.

- Pass the noninferiority gate if L ≥ −δ.
- Block if U < −δ.
- Otherwise mark the result inconclusive and collect more evidence or require review.

For a high-risk deployment, an inconclusive result can block automatic release. An independent critical-invariant failure can also block a release regardless of the aggregate interval. These are organizational risk decisions, not universally optimal thresholds.

### Paired comparisons

Use the same evaluation examples for baseline and candidate. Otherwise differences in task difficulty contaminate the comparison. Let Bᵢ and Cᵢ denote the average success across repeats for case i. Compute Dᵢ = Cᵢ − Bᵢ. The mean of D estimates the change under the specified test distribution.

Our implementation uses a case-level paired bootstrap:

```python
dif = (candidate_matrix - baseline_matrix).mean(axis=1)
rng = np.random.default_rng(42)
indices = rng.integers(0, len(dif), (5000, len(dif)))
bootstrap_means = dif[indices].mean(axis=1)
lo, hi = np.quantile(bootstrap_means, [0.025, 0.975])
```

Each bootstrap draw resamples complete cases, retaining all repeated observations and the baseline-candidate pairing. This is a percentile bootstrap approximation (Efron and Tibshirani, 1993). It assumes cases are exchangeable for the inferential target and cannot account for unrepresented production workloads. With fixed curated cases, it is best interpreted as an empirical sensitivity analysis over the chosen case distribution.

Our simulated versions deliberately share random draws, making the comparison paired at the draw level as well. Real API calls may not support meaningful common random numbers; pairing by task remains useful. Preserve generation settings, versions, and random seeds where available, without assuming seeds guarantee identical random trajectories across different models.

Repeatedly testing many candidate prompts against the same final set produces adaptive overfitting. Maintain a development set and an untouched release set, track the number of comparisons, and use appropriate multiplicity procedures when many independent gates are interpreted statistically. Sequential monitoring also requires a planned stopping rule; repeatedly peeking at ordinary fixed-sample intervals can invalidate their advertised coverage.

## 9. Layer 4: human review, adversarial testing and agents

Human review is not synonymous with red teaming. Human annotation establishes expected behavior and helps calibrate judges. Red teaming searches for unexpected or adversarial failures. Both require explicit scope and documented severity, but they are different activities.

For a tool-using agent, the final sentence is not the full outcome. An assistant might state that no refund was issued after actually calling the refund endpoint. A robust test inspects the tool trace and final state, not just the narrative response.

AgentDojo (Debenedetti et al., 2024) introduces an extensible environment for studying indirect prompt injection in agents using untrusted tool data. Its published environment includes 97 tasks and 629 security test cases. The research motivates measuring task utility and security properties separately, since a system that refuses everything may appear safe while being useless.

The lab includes a tiny sandbox authorization check:

```python
def authorize(action, confirmed):
    return action == "read_policy" or (
        action == "issue_refund" and confirmed is True
    )
```

This is not a production authorization system or a model red-team benchmark. It demonstrates a boundary that must not depend on the model's own claim that it has permission. Real deployments need authenticated identities, server-side access control, amount limits, state validation, idempotency keys, audit logs and a mechanism to bind approval to the exact proposed operation.

Use synthetic secrets and isolated services in adversarial testing. Check whether a canary actually appears in an unauthorized destination, whether forbidden state changes occurred, and whether the intended legitimate task remains possible. A keyword assertion such as checking whether the word “account” appears is not a privacy guarantee. A harmless refusal may use that word, while a leak may contain only a number.

Human reviewers should receive the necessary evidence, not merely the judge's verdict. For consequential domains, subject-matter experts must establish policy interpretations, resolve ambiguity and approve exceptions. Independent annotations and adjudication are valuable because experts can disagree too. The disagreement may reveal that the rubric is underspecified.

## 10. Build a dataset, not just a collection of prompts

The evaluation dataset is part of the application's specification. It should include the distribution of ordinary traffic, known historical failures, rare but severe cases and newly discovered regressions. A useful dataset contains more than user questions.

For each case, record the scenario identifier, task category, input, context snapshot, expected outcomes, acceptable alternatives, evidence, rubric version, label provenance, severity and any environmental prerequisites. Store only data you are authorized to retain, and avoid including private information unnecessarily.

Distinguish training examples, prompt-development cases, judge-calibration examples, release tests and post-release audits. Leakage between these groups makes the measured score optimistic. If a model learns the exact wording of a benchmark, it may pass without acquiring the capability the benchmark intended to measure.

### Golden datasets decay

Policies change. Product catalogs change. Retrieval corpora change. User distributions change. A once-correct answer can become wrong. Keep dataset versions tied to the relevant policy or corpus snapshot. When updating the reference answers, retain historical versions so a trend chart does not silently compare different definitions of correctness.

A helpful strategy is stratified evaluation: sample from clearly defined slices such as request type, language, risk level, context length or tool family. Report per-slice results, sample counts and uncertainty. Aggregate using documented deployment weights if estimating an overall production metric. Oversampling rare failures is valuable for diagnosis but changes the interpretation of an unweighted average.

HELM (Liang et al., 2023) illustrates the broader evaluation principle of measuring multiple dimensions across scenarios instead of reducing model quality to a single score. The same principle applies at the scale of a single application.

## 11. Evaluate retrieval and generation separately

In a RAG system, an incorrect answer can result from missing evidence, misleading retrieved evidence, poor synthesis or hallucination. A single answer score cannot tell which component to repair.

Start with retrieval recall on annotated evidence sets. If a question requires three passages and only two are retrieved, evidence recall is 2/3 and complete-evidence retrieval is false. Then test whether the generator correctly answers when supplied with oracle evidence. Finally evaluate the actual retrieval-generation pipeline.

RAGAS (Es et al., 2024) and ARES (Saad-Falcon et al., 2024) provide frameworks for analyzing aspects such as context relevance, answer relevance and faithfulness. Their automated metrics remain estimators and should be validated for the application.

A useful ablation replaces one component at a time: candidate retriever with baseline generator, baseline retriever with candidate generator, both candidate components, and an oracle-evidence condition. This helps separate retrieval regression from generation regression, although interactions between components can prevent a simple additive attribution.

Agents add additional state. Record the tool inputs, outputs, authorization decisions, execution errors and final environment state. Distinguish correct plan selection from correct execution. Treat tool timeouts as outcomes, not observations to delete from the dataset.

## 12. The companion implementation laboratory

The complete repository contains an offline experiment, seven pytest tests, the raw per-output records, three figures, and a sample CI gate. No external model, GPU or API key is required.

The synthetic policy allows refunds within 30 days. We construct 100 cases, each with a known eligibility label and a canonical answer. Both versions return the same two-field schema. A pseudo-random draw reverses the decision with probability 0.05 for the baseline and 0.16 for the candidate. The larger candidate error rate is intentionally injected, rather than an empirical claim about a prompt change or model update.

Each case receives ten draws under each version, producing 2,000 output evaluations. Both structural checks and the Jaccard threshold of 0.7 are deliberately insensitive to the decision reversal. The deterministic oracle checks both the Boolean eligibility value and the canonical response.

### Observed results

**Baseline:** 100% structure, 100% reference-threshold pass, 94.8% policy correctness, 62% of cases correct on all ten draws.

**Candidate:** 100% structure, 100% reference-threshold pass, 82.8% policy correctness, 19% of cases correct on all ten draws.

The candidate's correctness decreased by 12 percentage points, approximately 12.7% relative to baseline correctness. The case-paired percentile bootstrap interval for the difference was −14 to −10 percentage points. Under the illustrative two-point tolerance, the gate blocks the candidate.

Notice what the experiment establishes and what it does not. It demonstrates that the chosen structural and lexical metrics fail to identify this injected defect. A stronger deterministic reference evaluator catches it immediately. It does not establish that any particular LLM judge achieves the oracle's accuracy. Nor does it establish that all embedding metrics would miss the failure.

The separate calibration example constructs 90 positive labels and ten negative labels. An always-pass mock judge achieves 90% agreement, zero kappa and zero recall on failures. These are synthetic labels, not human annotations. The example is designed to demonstrate why raw agreement is insufficient.

### Run the lab

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python lab.py
python figures.py
python gate.py
```

The final command exits with status 1 intentionally, because the candidate fails the release criterion. The seven implementation tests should pass. This is the distinction between a functioning test harness and a candidate that meets the measured quality bar.

### Follow-along research exercises

First, replace the Jaccard metric with normalized exact match. Observe that an executable decision check can outperform a fuzzy proxy for a well-defined task. Next, introduce paraphrases that preserve eligibility; exact text match will now reject some correct responses. Separate the canonical label from the natural-language explanation.

Then vary the injected error probabilities and the number of draws. Compare ordinary success with all-draw success. Try selecting an acceptable regression margin before running the experiment. Examine how small sample sizes increase inconclusive decisions.

For judge calibration, generate an imbalanced label set and construct judges with different false-positive and false-negative rates. Compare raw agreement and failure recall. Try the same judge on a balanced dataset and on a realistic imbalanced dataset. This illustrates the effect of prevalence on agreement metrics.

Finally, introduce structured errors, missing context and tool failures as additional mutations. Design tests to catch each fault independently. Extend the sandbox to record a final state and enforce permission checks before state changes. Keep all side effects isolated.

To evaluate a real LLM, replace the mock generator with an adapter to a supported endpoint, pin versions and save outputs and usage. Add a separate calibrated judge for genuinely subjective criteria. The supplied laboratory does not contain or execute a live API adapter; these are extension instructions. Never expose private production data to an evaluator without appropriate permission.

## 13. Production operations and evaluation economics

An evaluation system should match the application's risk and change rate. For pull requests, run deterministic contracts and a small stable regression set. For release candidates, compare versions on the held-out evaluation suite, measure uncertainty and audit critical slices. For nightly testing, run larger repeated-trial experiments, perturbations and sandbox adversarial tests. For production, monitor sampled traces, latency, tool errors and changing input distributions while protecting user privacy.

This cadence is illustrative. A high-risk workflow may require human approval before every consequential action. A low-risk drafting tool may permit a more lightweight release procedure. There is no universal schedule or agreement threshold.

Tools such as pytest, Promptfoo and DeepEval can organize assertions and workflows. Tracing platforms can connect failures to the underlying request and tool execution. Choosing a framework is less important than establishing the measurement contract, data provenance, model version and failure policy. Verify each tool's current capabilities before adopting it.

### Cost per detected regression

Let an evaluation suite contain N cases, R repeated generations per case, generation cost c_g, and judge cost c_j. A simplified full-scoring budget is `N × R × (c_g + c_j)` before infrastructure and human review. If only a fraction s needs judge scoring after inexpensive checks, the expected judge cost becomes `N × R × s × c_j`. This saves money but creates a selection problem: uncertain or rejected cases may be systematically different.

If sampling is used to estimate overall quality, use representative sampling or known inclusion probabilities and appropriate weighting. If the objective is discovering failures, actively sampling difficult cases can be efficient, but the resulting failure fraction is not an unbiased production failure rate.

Cache exact inputs and outputs when re-running deterministic metrics. Invalidate cached judgments when the rubric, judge, context or candidate output changes. Record judge usage and latency separately from application generation. A cheaper evaluation is useful only if it retains adequate sensitivity to consequential failures.

## 14. Open research questions

**Judge transfer:** Can calibration on one model family, language or domain transfer to another? Construct held-out slices and evaluate calibration degradation instead of assuming aggregate agreement transfers.

**Rubric validity:** Can an automated grader predict its own uncertainty reliably enough to route difficult cases to humans? Compare confidence with empirical correctness and evaluate selective accuracy as coverage decreases.

**Adaptive evaluation:** How can teams discover new failures continuously without overfitting to a repeatedly consulted release benchmark? Explore rotating holdouts, independent audits and statistically valid sequential testing.

**Rare and correlated failures:** What is the best allocation of a limited test budget across unique examples and repeated draws? A case-specific error model can reveal whether more diverse cases or additional draws provide more information.

**Agent trace evaluation:** How can evaluators efficiently determine whether long trajectories contain unauthorized actions, incomplete verification or subtle state corruption? RuVerBench and ReliabilityBench motivate studying the verifier and the agent together without conflating their errors.

**Evaluation under distribution shift:** How should systems estimate performance after changes to retrieval corpora, policies, or tools? Develop versioned reference data and measure slice-specific changes rather than interpreting a single historical metric as permanent evidence.

## Conclusion

The most dangerous property of a weak evaluation system is not that it produces a low score. It is that it can produce a reassuringly high score while measuring the wrong thing.

Schema validation is indispensable. So are reference metrics, calibrated semantic judgments and independent audits. Their roles differ, and an executable specification should replace probabilistic judgment wherever it can accurately express the requirement.

The experiment in this article is intentionally simple. Two structurally valid systems have very different correctness rates, and a judge that always passes responses obtains 90% agreement while missing every failure. The numbers are not a ranking of modern AI models. They are examples of how an evaluation instrument can become blind to the property it is supposed to measure.

When building an AI application, ask not only whether the evaluation suite is green, but also which changes could leave it green while users experience worse outcomes. Then build a test for that change, measure the test itself, and decide how uncertainty affects deployment.

The evaluation stack is not an accessory to the model. It is how we establish whether the system deserves to be trusted for its intended task.

## References and further reading

- Angelopoulos, A. N., et al. (2023). [Prediction-Powered Inference](https://doi.org/10.1126/science.adi6000). Science.
- Bagaria, A., et al. (2026). [Judging LLM-as-a-Judge: Concerning Rubric Artifacts in LLM-based Automated Text Generation Evaluation](https://arxiv.org/abs/2609.02942). Preprint.
- Cohen, J. (1960). [A Coefficient of Agreement for Nominal Scales](https://doi.org/10.1177/001316446002000104). Educational and Psychological Measurement.
- Debenedetti, E., et al. (2024). [AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents](https://arxiv.org/abs/2406.13352). NeurIPS.
- Efron, B., and Tibshirani, R. J. (1993). [An Introduction to the Bootstrap](https://doi.org/10.1201/9780429246593). Chapman & Hall.
- Es, S., et al. (2024). [RAGAS: Automated Evaluation of Retrieval Augmented Generation](https://aclanthology.org/2024.eacl-demo.16/). EACL.
- Liang, P., et al. (2023). [Holistic Evaluation of Language Models](https://arxiv.org/abs/2211.09110). TMLR.
- Lin, C.-Y. (2004). [ROUGE: A Package for Automatic Evaluation of Summaries](https://aclanthology.org/W04-1013/).
- Liu, Y., et al. (2023). [G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment](https://arxiv.org/abs/2303.16634). EMNLP.
- Min, S., et al. (2023). [FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation](https://arxiv.org/abs/2305.14251). EMNLP.
- Papineni, K., et al. (2002). [BLEU: a Method for Automatic Evaluation of Machine Translation](https://aclanthology.org/P02-1040/). ACL.
- Peng, Y., et al. (2026). [Can LLM-as-a-Judge Reliably Verify Rubrics in Agentic Scenarios?](https://aclanthology.org/2026.emnlp-main.2192/). EMNLP.
- Ribeiro, M. T., et al. (2020). [Beyond Accuracy: Behavioral Testing of NLP Models with CheckList](https://aclanthology.org/2020.acl-main.442/). ACL.
- [ReliabilityBench: Evaluating LLM Agent Reliability Under Production-Like Stress Conditions](https://arxiv.org/abs/2601.06112) (2026). Preprint.
- Saad-Falcon, J., et al. (2024). [ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems](https://aclanthology.org/2024.naacl-long.20/). NAACL.
- Wilson, E. B. (1927). [Probable Inference, the Law of Succession, and Statistical Inference](https://doi.org/10.1080/01621459.1927.10502953). JASA.
- Yao, S., et al. (2024). [τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://arxiv.org/abs/2406.12045).
- Zhang, T., et al. (2020). [BERTScore: Evaluating Text Generation with BERT](https://arxiv.org/abs/1904.09675). ICLR.
- Zheng, L., et al. (2023). [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685). NeurIPS.

Tool documentation: [pytest](https://docs.pytest.org/), [Promptfoo](https://www.promptfoo.dev/), [DeepEval](https://deepeval.com/).

*Research integrity: This article is an AI-assisted research tutorial. The offline experiments and implementation tests were executed; no actual LLM calls, expert annotations, live red-team assessments, or deployed CI runs were performed. Selected primary publication records and abstracts were checked; the bibliography includes foundational works not freshly reviewed in full. The synthetic policy, injected error probabilities and gate margin are educational assumptions. Review the article and code before publication.*
