# You've Spent Hours Tuning Your RAG Chunk Size. What If You're Optimizing the Wrong Thing?

*The science of text embeddings, answer locality and retrieval quality, with a reproducible investigation into which RAG parameters actually deserve your attention.*

Imagine that you have built a retrieval-augmented generation system for your company's engineering manuals. It works brilliantly when someone asks for the operating temperature of a particular motor. Then a technician asks whether that motor can be restarted safely after a temperature alarm. The answer depends on a temperature threshold in one section and a restart delay several paragraphs later.

The system retrieves the first section, misses the second, and confidently delivers an incomplete answer.

You change the chunk size from 256 to 512 tokens. You increase the overlap. You raise the number of retrieved chunks. You replace the embedding model. Some answers improve; others get worse. Every new experiment seems to suggest a different explanation.

Which component was actually responsible for the failure?

Two recent studies make this question particularly interesting. In a chemistry retrieval study, embedding-model choice was associated with the largest observed performance differences (Amiri & Bocklitz, 2025, revised 2026). Yet in another study, the same embedding model's Recall@1 on TechQA increased from 4.86% to 61.92% when chunk size increased from 64 to 1,024 tokens (Bhat et al., 2025).

Both findings can be correct. They describe different evidence distributions, evaluation designs and retrieval budgets.

To isolate the underlying mechanisms, I built a small retrieval laboratory with 288 synthetic technical documents across three independently generated corpora. It contains 576 questions, four retrieval approaches, four chunk sizes, two overlap settings and seven retrieval budgets. The full sweep produces 129,024 query-configuration-budget measurements.

One result was particularly revealing. With BM25 and a fixed context budget of 128 words, 32-word chunks recovered all required evidence for 68.75% of distributed-evidence questions. Increasing chunk size to 64 words reduced that figure to 1.04%. Yet under a fixed top-five retrieval budget, the 64-word configuration achieved 91.32%.

The retrieval algorithm had not changed. The documents had not changed. What changed was how much evidence the retriever could deliver under the budget.

That distinction is the subject of this article. We are not simply choosing the right chunk size or embedding model. We are designing an information channel whose capacity, representation and ranking must match the structure of the evidence.

![Factorial experiment across evidence types and budgets](figures/01_factorial_grid.png)

*Figure 1. Original synthetic retrieval experiment. Each cell reports the percentage of questions for which every annotated evidence span is completely covered. The four panels distinguish local from distributed evidence and fixed top-k from fixed delivered-word budgets. These are classical retrieval methods, not a benchmark of pretrained embedding checkpoints.*

## Abstract

Retrieval-augmented generation (RAG) depends on the ability of a retrieval pipeline to expose sufficient supporting evidence to a generation model. Document segmentation and embedding selection are often tuned independently, although they jointly determine what information is representable, rankable and affordable within a downstream context budget. This article develops a source-span-centered framework for distinguishing segmentation feasibility, retrieval effectiveness, context packing and reader performance. It reviews recent controlled studies, derives an analytical boundary-coverage model and a simple factorial decomposition, and presents an executed offline retrieval experiment. The experiments compare word and character TF-IDF, latent semantic analysis and BM25, using exact exhaustive ranking and position-based annotations. Results demonstrate that chunk size remains consequential at top-five retrieval, that fixed-k and fixed-word comparisons can select different configurations, and that overlap can either improve evidence coverage or consume budget with duplicate content. An exact small-scale evidence-coverage oracle distinguishes capacity-limited failures from ranking failures. The findings are diagnostic rather than universal: the appropriate configuration depends on the corpus, objective, representation and resource constraints.

## Contents

1. Retrieval is an information bottleneck
2. Why embedding training matters
3. The difference between relevant and sufficient
4. The geometry of chunk boundaries
5. Why fixed k is not a fair resource comparison
6. What published studies actually establish
7. The model and chunk-size interaction
8. Building an evidence-centered benchmark
9. Implementing four retrieval approaches
10. Results from the factorial experiment
11. The evidence oracle and the ranking gap
12. A statistical framework for tuning
13. Beyond chunk-then-embed
14. A practical architecture for production RAG
15. How to reproduce and extend the experiments
16. Limitations and conclusion

## 1. Retrieval is an information bottleneck

Retrieval-augmented generation became an influential paradigm because it separates knowledge stored in model parameters from external information accessed at inference time (Lewis et al., 2020). In a simplified implementation, a query is encoded, candidate passages are retrieved, and the generator produces an answer conditioned on the retrieved material.

It is easy to draw this as a three-box diagram. In practice, there are at least six boundaries at which useful information can disappear.

The parser may omit a table or destroy a heading hierarchy. The chunker may separate a condition from its consequence. The encoder may compress distinct passages into nearby vectors. The search index may miss a good candidate. The context packer may discard it because the token budget is exhausted. Finally, the language model may ignore, misinterpret or contradict evidence it actually receives.

An evaluation system that measures only final-answer accuracy combines all these mechanisms into one number. That is useful for product monitoring but insufficient for diagnosing the underlying architecture.

Imagine two systems whose answer accuracy is 70%. In the first system, the retriever exposes sufficient evidence only 70% of the time and the reader always uses it correctly. In the second, sufficient evidence is present every time, but the reader succeeds only 70% of the time. The appropriate engineering response differs completely.

A useful decomposition defines G as the event that a valid sufficient evidence set survives ingestion and can fit into the context budget, R as the event that retrieval actually delivers one, and A as the event that the final answer is correct and grounded in that evidence.

For a task with a complete and exhaustive evidence annotation, and a grounded answer that requires that evidence, we can write:

`P(A) = P(G) × P(R | G) × P(A | R, G)`

This is a conditional probability identity under those nesting assumptions, not a claim that retrieval and generation are statistically independent. In an open-domain system, alternative supporting passages may exist; the gold annotation must allow alternative valid evidence sets. A language model may also answer correctly from memorized knowledge without being grounded in the retrieved corpus. Such an answer should not automatically count as an evidence-grounded success.

The decomposition gives a diagnostic strategy. Before tuning the embedding model, check whether the evidence can be represented and delivered. Before tuning the language model, check whether the retriever actually delivered it.

## 2. Why embedding training matters

An embedding model maps an input sequence to a vector. If the query vector is q and a candidate passage vector is d, the simplest dense retrieval score is cosine similarity:

`cos(q, d) = (q · d) / (||q|| × ||d||)`

When both vectors are normalized, cosine similarity reduces to a dot product. This allows a system to compute scores against millions of stored vectors using matrix operations or approximate nearest-neighbor search.

But the geometry of the space is not a law of nature. It is a learned property of the training objective and data.

A masked-language-model encoder learns to predict masked tokens given surrounding context. This is valuable for representation learning, but it does not explicitly require a query such as 'when can the motor restart?' to be close to a passage specifying a restart delay.

Retrieval training introduces precisely this kind of relationship. Dense Passage Retrieval uses question-passage pairs and contrastive objectives to learn representations useful for open-domain QA (Karpukhin et al., 2020). E5 scales contrastive training with weakly supervised text pairs (Wang et al., 2022). Sentence-BERT popularized efficient fixed-size sentence representations that avoid running a cross-encoder for every candidate pair (Reimers & Gurevych, 2019).

For a batch of B paired questions and passages, a typical contrastive objective is:

`Lᵢ = −log[exp(s(qᵢ, dᵢ⁺)/τ) / Σⱼ exp(s(qᵢ, dⱼ)/τ)]`

Here, τ is a temperature, the paired passage is positive and other passages in the batch act as negatives. In practice, multiple positive passages, hard negatives, false-negative filtering and task-specific instructions complicate this simple formulation.

The gradients encourage correct pairs to become more similar than competing pairs. Crucially, the model learns *relative ranking*, not merely semantic resemblance. An ideal retriever should distinguish a manual specifying a 90-second restart delay from a nearly identical manual specifying a 30-second delay.

A text-similarity model may find both passages semantically close. A well-trained retriever must learn which one supports the query. Hard negatives are valuable because they expose these subtle distinctions.

This explains why a domain-pretrained encoder and a retrieval-tuned encoder should not be treated as interchangeable. Domain pretraining can improve terminology and linguistic coverage; contrastive retrieval training shapes the geometry for ranking. Both can matter. A strong scientific retriever may combine the two.

Amiri and Bocklitz (2025, revised 2026) found that general retrieval-tuned E5, BGE and Nomic models were more competitive than several scientific encoders on their chemistry benchmarks. This is evidence for testing the training objective, not evidence that domain adaptation is generally ineffective.

There are additional practical considerations. A larger embedding model is not always more accurate on a target corpus. Some models require a query instruction or distinct query and passage prefixes. Vector normalization, pooling, maximum input length and truncation are all parts of the effective representation. Changing the model without verifying these settings can turn a model comparison into a configuration comparison.

## 3. The difference between relevant and sufficient

Information retrieval has several established metrics, each answering a different question. BEIR provides a broad test of retrieval generalization across domains (Thakur et al., 2021), and MTEB extends evaluation to multiple embedding tasks (Muennighoff et al., 2023). Neither aggregate leaderboard score substitutes for evaluating your application.

For a fixed gold set of relevant documents or chunks, Recall@k is the fraction recovered among the first k results. Hit@k measures whether at least one relevant item appears. MRR measures the reciprocal rank of the first relevant item. nDCG rewards ranking relevant items early, including graded relevance when available.

These metrics become subtle when chunking changes. If a source paragraph is split into three chunks, the number of relevant chunks may increase. A recall denominator defined over chunk IDs changes between systems, even though the underlying information need is unchanged.

Instead, define evidence on the original source.

For the motor question, suppose the first required fact occupies source positions 20 through 26 and the second occupies positions 110 through 116. Every candidate chunk records its document identifier and half-open position interval. The evaluation labels refer to the original document, not to the output of a particular chunker.

Let E be the set of required source positions and C be the union of positions delivered to the reader.

`Evidence coverage = |E ∩ C| / |E|`

`Evidence precision = |E ∩ C| / |C|`

For several separately annotated spans, evidence-span recall is the fraction of spans completely covered. Complete-evidence success is one only if every required span is covered, and zero otherwise.

For two required facts, retrieving one gives span recall of 0.5 but complete-evidence success of zero. Retrieving the same fact twice does not improve coverage, because we count the union of source positions. The duplicate still consumes context budget if both copies are delivered.

This distinction matters for multihop and context-dependent queries. A system can achieve a high hit rate while repeatedly failing to recover the full chain of evidence. The broader retrieval problem addressed by GraphRAG, iterative retrieval and query decomposition is not reducible to locating the first relevant passage.

The lab uses full-span coverage as a strict diagnostic. It is not the same as answer exact match, human-rated groundedness or semantic relevance. A real application should evaluate whether shorter excerpts or alternative passages are sufficient, and record them as alternative gold evidence sets.

## 4. The geometry of chunk boundaries

Before considering embeddings at all, we can derive a simple limit on the probability that a relevant span appears intact in a single chunk.

Suppose non-overlapping chunks have length L and a contiguous evidence span has length m, measured in discrete words or tokens. Assume the span's start position is uniformly distributed modulo L, far from the document edges. There are L possible start offsets. Exactly L − m + 1 offsets allow the entire span to fit, provided m ≤ L.

Therefore:

`P(span fits) = max(0, L − m + 1) / L`

With overlap O, the stride becomes S = L − O. Under the same idealized assumptions, the probability that at least one chunk contains the entire span is:

`P(span fits) = min(1, max(0, L − m + 1) / S)`

Take a 20-token evidence span and 64-token chunks. With no overlap, the containment probability is 45/64, approximately 70.3%. With 16-token overlap, it is 45/48, approximately 93.8%. Overlap of at least m − 1 guarantees containment for an interior span in this idealized setup.

This is only a segmentation bound. It says nothing about whether the candidate containing the answer will be ranked highly enough. It also assumes regular fixed-size windows and uniform boundary phase. Headings, paragraph boundaries and document structure make the real distribution non-uniform.

For distributed evidence, the relevant unit is the span extending from the first required source position to the last. If those positions are 100 tokens apart, a single 64-token chunk cannot cover them, regardless of the embedding model's quality.

Retrieving multiple chunks can overcome that impossibility, but only if the retriever actually identifies the required pieces and the context budget accommodates them. In the lab, two adjacent chunks can jointly cover a split fact even though neither chunk individually contains the full span. This is a different mechanism from the existence of one self-contained passage.

Overlap also has a predictable cost. Ignoring edges, an indexed document of N tokens creates approximately N/(L−O) chunks. The total number of processed tokens is approximately NL/(L−O). With 25% overlap, that ratio is about 1.33. More chunks mean more vectors, more index storage, and potentially more near-duplicate candidates in top-k retrieval.

The geometry therefore gives us two opposing effects: overlap can improve local containment while increasing duplication. Neither benefit nor cost should be hidden inside a single aggregate accuracy score.

## 5. Why fixed k is not a fair resource comparison

The usual comparison retrieves k chunks for every configuration. That is a reasonable diagnostic of ranking, but it is not necessarily a fair comparison of downstream generation cost.

At k = 5, a 64-token chunking scheme may deliver roughly 320 tokens. A 1,024-token scheme may deliver 5,120. We have given the latter model sixteen times as much material to work with. The comparison confounds segmentation with context capacity.

A second evaluation should impose a shared token budget B:

`Σ length(cᵢ) ≤ B`

The lab uses whitespace-delimited words as a transparent common unit, not transformer tokenizer tokens. It selects the longest ranked prefix that fits without truncating a chunk. If the next chunk exceeds the remaining budget, packing stops. This intentionally simple policy exposes a failure mode of rank-prefix packing; skipping non-fitting chunks, deduplicating or selecting a more diverse subset can improve it.

Production systems should count tokens using the actual generation model's tokenizer, reserving space for the user question, instructions, conversation history, source metadata and answer. Embedding models have their own token limits, which must be checked independently.

For a corpus with M vectors of dimension d stored in fp32, raw vector memory is approximately `4Md` bytes. Index graph overhead, metadata, replication and allocator overhead are extra. A million 1,024-dimensional vectors occupy 4.096 GB in decimal units before those additions. Halving the chunk size may nearly double M, even if the original document corpus is unchanged.

The relevant cost is not only embedding API expense. It includes indexing time, vector memory, reranking, downstream prefill, latency and ongoing updates. A system optimized for recall at unconstrained k may be a poor production design once these costs are counted.

## 6. What published studies actually establish

### 6.1 Chemistry-aware retrieval: representation is a powerful lever

Amiri and Bocklitz's *Chunk Twice, Embed Once* screens 41 embedding models on external chemistry retrieval tasks before shortlisting 13 for a constrained chunking grid on ChemQuests. The revised paper reports stronger variation across embedding models than across segmentation strategies in that evaluated grid. Its results also favor retrieval-tuned encoders over several scientific-domain pretrained encoders (Amiri & Bocklitz, 2025/2026).

This design is important. The 41 models were screened first; not every model was evaluated over every final chunking configuration. The study is evidence for practical model selection and staged evaluation, rather than an unrestricted fully crossed comparison across all possible methods.

### 6.2 Long-document retrieval: chunk size can dominate

Bhat et al. (2025) compare Stella and Snowflake across five non-overlapping fixed chunk lengths, with several datasets extended by concatenating source material. Their Table 2 reports opposite trends for SQuAD and TechQA. For Stella, the 64-to-1,024-token change increases TechQA Recall@1 from 4.86% to 61.92% and decreases SQuAD Recall@1 from 64.19% to 38.55%. TechQA Recall@5 also increases substantially, from 14.97% to 81.27%.

These are study-specific retrieval results on constructed long-document settings. They do not establish that every technical corpus benefits from larger chunks. They do decisively undermine a universal claim that chunk size stops mattering at k ≥ 2.

### 6.3 Engineering artifacts: inspect the experimental controls

Roßkothen et al. (2026) investigate retrieval over model-driven engineering artifacts, comparing 13 retrieval models or baselines, seven preprocessing strategies and seven serialization formats. Their Table 3 gives Recall@20 of 0.51 for text-embedding-3-large and 0.80 for Qwen3-Embedding-4B. But Section 5.2 explains that preprocessing and serialization were selected separately for each model. The table therefore compares optimized configurations rather than a pure embedding-only ablation. Their factorial analysis also identifies embedding choice and preprocessing as important factors.

This example illustrates how easy it is to overstate an apparently precise benchmark result. A 29-percentage-point difference is a valid reported comparison; attributing all 29 points to changing one model while holding everything else fixed is not.

### 6.4 End-to-end quality is a different target

Bennani and Moslonka (2026) evaluate chunking on Natural Questions using SPLADE retrieval and a Mistral-family generator. Within their tested configuration, overlap offers no measurable quality gain, sentence chunking is competitive with semantic chunking, and larger context budgets can eventually hurt generation quality. Their paired uncertainty estimates and explicit context budgeting are useful methodological examples.

Qu et al. (2025) also examine semantic chunking across retrieval and answer-generation tasks. They find that extra semantic segmentation computation does not consistently yield enough benefit to justify its cost. This motivates using simple fixed-size and sentence-based strategies as baselines rather than assuming a sophisticated chunker must be better.

Together, these studies establish a more useful conclusion than a universal chunk length: representation, segmentation, corpus structure, budget and evaluation objective must be considered together.

## 7. The model and chunk-size interaction

Why should changing chunk size affect different embedding models differently?

Consider an illustrative mean-pooling encoder. Suppose a passage contains m relevant token representations with mean vector μ and n irrelevant token representations with mean vector ν. Its pooled representation is:

`z = (mμ + nν) / (m+n)`

For a query whose direction is aligned with μ, unrelated content may dilute the signal or rotate the normalized vector. If unrelated text happens to point in a similar direction, it may instead improve the score for an incorrect candidate. Neither effect is guaranteed; transformer token representations are contextual and pooling strategies differ.

A short chunk can isolate a precise entity, identifier or numeric threshold. A larger chunk can provide coreference resolution, definitions and necessary qualifiers. An encoder trained for long-document retrieval may exploit that context more effectively than one trained predominantly on short query-passage pairs.

There is also an important truncation issue. If the chunk size plus prefixes and special tokens exceeds the encoder's actual maximum sequence length, the vector may describe only a prefix of the candidate passed to the generator. A retrieval failure can then arise from a silent preprocessing mismatch rather than an intrinsic weakness of the embedding model.

More representation capacity is not automatically better. A high-dimensional model may retain more distinctions, but the training distribution, pooling and normalization determine whether those distinctions are useful. A simple lexical model may be particularly competitive for exact product identifiers and error codes. A dense model can be preferable for paraphrases, but it may blur precise identifiers. Hybrid systems can exploit complementary signals rather than treating them as mutually exclusive.

## 8. Building an evidence-centered benchmark

The companion lab creates three synthetic corpora, with seeds 0, 1 and 2. Each corpus contains 96 documents, each exactly 192 whitespace-delimited words. Six equipment themes provide repeated vocabulary; each document has a distinct unit identifier.

Each document has two annotated seven-word facts at different positions, plus distractor mentions of other units that share topical words. One question requires a single local fact; another requires both separated facts. Half the questions replace one technical term with a simple synonym. The templates are intentionally artificial so that the evidence positions are exact and no external model is needed for judging.

The experiment uses four fixed window lengths: 16, 32, 64 and 128 words. Each runs at zero and 25% overlap. The four retrieval approaches are word TF-IDF, character TF-IDF, 48-dimensional LSA and BM25. Every method exhaustively scores all chunks; there is no approximate index or generative model.

For each ranking, we evaluate top 1, 2, 5 and 10 chunks, and separately 64-, 128- and 256-word rank-prefix budgets.

The factorial design produces:

`3 corpora × 192 queries × 4 sizes × 2 overlaps × 4 scorers × 7 budgets = 129,024 measurements`

This is not 129,024 independent questions. The same question is evaluated across many configurations, and two questions originate from the same document. That dependency is essential when interpreting statistical uncertainty.

The implementation stores the raw query-level results, summary cells, source-span oracle results and the code used to create each chart. The synthetic generation seed is reproducible. The retrievers do not receive the gold offsets during ranking. They are used only for evaluation and the explicitly privileged oracle.

## 9. Implementing four retrieval approaches

The first baseline is word TF-IDF. Term frequency measures how often a term appears locally; inverse document frequency reduces the weight of ubiquitous terms. A normalized vector provides a simple sparse similarity score.

Character TF-IDF replaces whole words with overlapping character n-grams. This can preserve partial spelling information and support matching variants, but may also confuse very similar product identifiers.

Latent semantic analysis (Deerwester et al., 1990) learns a low-dimensional linear representation by factorizing the term-document matrix. In the lab, truncated SVD maps TF-IDF vectors into a 48-dimensional space before normalization. It is a fitted dense representation, but not a pretrained semantic transformer. Compression may remove distinctions between rare identifiers; it can also recover latent co-occurrence structure.

BM25 is a lexical ranking function with term-frequency saturation and document-length normalization (Robertson & Zaragoza, 2009). For term t in candidate d, a simplified score is:

`score(q,d) = Σ IDF(t) × f(t,d)(k₁+1) / [f(t,d)+k₁(1−b+b|d|/avgdl)]`

The lab uses k₁ = 1.2 and b = 0.75. Its query term counts weight the contribution of repeated terms. The code implements it directly using sparse matrices.

For example, normalized TF-IDF search is only a few lines:

```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(ngram_range=(1, 2))
document_vectors = vectorizer.fit_transform(chunks)
query_vectors = vectorizer.transform(questions)
scores = (query_vectors @ document_vectors.T).toarray()
```

Fitting on the indexed corpus is part of these classical methods. Vocabulary and IDF statistics are recomputed after rechunking. This is a real interaction between corpus representation and segmentation rather than an independently frozen encoder comparison. Test questions and gold answers are not used to fit those representations.

The optional neural adapter uses the same corpus, offsets and ranking metrics with locally installed SentenceTransformer checkpoints. It accepts separate query and passage prefixes and rejects configurations that would silently truncate text. That extension lets readers substitute E5, BGE or MiniLM without redefining the relevance labels.

The pretrained-model extension has not been executed in this article. All numerical findings below come from the classical offline experiment.

## 10. Results from the factorial experiment

### 10.1 Chunk size remains important at top-five retrieval

For distributed-evidence questions at k = 5 and zero overlap, word TF-IDF recovers every required span for 18.40% of queries at 16 words, 62.15% at 32, 90.97% at 64 and 91.32% at 128. BM25 achieves 37.15%, 68.75%, 91.32% and 90.97% across the same lengths.

This shows that the smaller windows do not become equivalent simply because the retriever returns five results. The search has to rank both pieces of evidence, and partial chunks and distractors compete for the available slots.

![Retrieval depth and chunk size](figures/04_depth.png)

*Figure 2. Measured complete-evidence success for BM25 as retrieval depth increases. More results cannot make evidence disappear from a nested ranked prefix, but the improvement depends on the original ranking and window length.*

The LSA baseline is substantially worse than the lexical methods on many of these synthetic identifier-heavy queries. This is informative about the task, not a conclusion about all dense embeddings. A low-rank unsupervised projection has no explicit retrieval training and can compress away rare distinctions. It should not be used as a proxy for modern Qwen, E5 or BGE checkpoints.

### 10.2 Fixing context capacity reverses the comparison

Under a 128-word delivered-context limit and zero overlap, BM25's distributed-evidence results are 37.15% at 16 words, 68.75% at 32, 1.04% at 64 and 53.13% at 128. A 64-word setting can deliver at most two full-sized chunks. Those top-ranked chunks often contain competing mentions or incomplete evidence, whereas 32-word chunks allow four ranked entries.

With top-five retrieval, five 64-word windows can consume up to 320 words. They have more capacity to expose the missing fact. Thus, the apparent superiority of 64 words over 32 words at fixed k does not transfer to a fixed context budget.

![Evidence versus delivered context cost](figures/05_cost.png)

*Figure 3. Measured success and mean delivered words at k = 5, across window lengths. Points represent configurations, not a continuous physical law. Context costs include duplicated words.*

### 10.3 Overlap has both a benefit and a cost

At a 128-word budget, increasing overlap from zero to 25% improves the 16-word BM25 distributed-evidence result from 37.15% to 70.14%. It also increases the number of indexed chunks from 1,152 to 1,536 per corpus. In contrast, for 32-word chunks, the same overlap setting reduces distributed-evidence success from 68.75% to 21.53% under the lab's rank-prefix packer.

Why the reversal? A smaller stride can give the search multiple nearly identical candidates for one fact. Returning those candidates can consume slots or context space that would otherwise be available to the second fact. Changing overlap also changes corpus frequency statistics and rankings, so duplication is a plausible mechanism rather than the only proven cause.

A production experiment should compare raw overlap, overlap with source-position deduplication and diversified packing. Without such an ablation, a claim that overlap always helps or always hurts is too broad.

## 11. The evidence oracle and the ranking gap

We can diagnose retrieval more precisely by asking a privileged question: if we already knew the gold evidence, could any subset of chunks cover it within the same budget?

The lab implements a tiny exact set-cover oracle. Each annotated source position becomes a bit. Each chunk represents a bitmask of gold positions it contains. Dynamic programming computes the minimum delivered-word cost or chunk count required to cover every bit. Non-evidence chunks cannot improve the optimum, so they can be ignored. The method is exponential in the number of distinct evidence positions; here there are only seven or fourteen.

This oracle is not a deployable retrieval algorithm. It sees the gold answer locations. Its purpose is to establish a ceiling for the observed chunk inventory and cost model.

For 128-word chunks and a 128-word budget, only 53.13% of distributed-evidence questions are feasible even with perfect evidence selection. BM25 attains exactly that value in the zero-overlap condition. A better ranking model cannot raise this particular score without changing the budget or segmentation.

For 64-word chunks under the same budget, the oracle covers 90.97% of distributed-evidence questions, but BM25 covers just 1.04%. Most of the failure is now due to ranking and packing, rather than an inherent impossibility. This configuration may benefit from reranking, query decomposition or selecting a diverse set of passages.

![Oracle versus actual evidence delivery](figures/03_oracle.png)

*Figure 4. The exact gold-position oracle compared with BM25 under a 128-word budget. The gap between the curves is a diagnostic of ranking and selection opportunities under the specified inventory. The oracle is an upper bound only for full-span coverage under these budget rules, not for end-to-end answer quality.*

The same methodology generalizes to systems with document identifiers and character offsets. It can distinguish a missing-source problem from an indexing problem, and both from a ranking problem. For large evidence sets, exact set cover becomes computationally expensive; a relaxed or approximate oracle can still be useful if its limitations are stated.

## 12. A statistical framework for tuning

The original motivation for this experiment was to answer which design axis matters more. A two-dimensional response surface is more informative than comparing the best and worst observed configurations separately.

Let yᵢⱼ be mean complete-evidence success for representation i and chunk size j, with overlap, evidence type and budget fixed. Define μ as the grand mean, aᵢ as the difference between the row mean and μ, and bⱼ as the difference between the column mean and μ. The interaction is:

`γᵢⱼ = yᵢⱼ − μ − aᵢ − bⱼ`

For a balanced grid, the between-cell sum of squares decomposes into three orthogonal terms:

`SS_model = J Σᵢ aᵢ²`

`SS_size = I Σⱼ bⱼ²`

`SS_interaction = ΣᵢΣⱼ γᵢⱼ²`

Divide each by their sum to obtain a descriptive share of between-cell variation. This is not an inferential ANOVA over individual queries. The factors include specific algorithms and sizes selected for this experiment. Adding a much weaker model or a pathological chunk length will change the shares. The numbers do not express general causal importance across all RAG systems.

In the zero-overlap local-evidence condition at k = 5, chunk size accounts for 95.6% of this particular between-cell variation, representation/scorer for 3.2% and interaction for 1.2%. In distributed evidence at k = 5, the corresponding shares are 52.8%, 33.8% and 13.4%. Under a 128-word budget the distributed-evidence shares become 51.4%, 30.2% and 18.4%.

![Descriptive factorial decomposition](figures/02_effects.png)

*Figure 5. Descriptive shares of between-cell sum of squares. These are conditional on the sampled methods, sizes, corpora and evidence definition. They are not universal effect sizes or a significance test.*

There is a second question: how uncertain is a difference between two configurations? A paired comparison preserves the identity of each question. The lab resamples documents within each of the three fixed corpora, preserving the pairing between the 32- and 64-word BM25 configurations for the distributed-evidence subset. Five thousand bootstrap draws give a conditional 95% percentile interval of 62.50 to 73.26 percentage points around the observed 67.71-point difference under the 128-word budget.

This interval characterizes sampling variation under the synthetic task and the three fixed corpus realizations. The contrast was chosen after inspecting the sweep, so it is descriptive rather than a preregistered confirmatory result. It is not an estimate of the effect on unseen real-world documents.

For production evaluation, select configurations on a development set, reserve unseen documents or customer groups for test evaluation, and bootstrap at the appropriate document or entity level. When many configurations are searched, avoid interpreting the winning test-set cell as unbiased generalization. Keep the query distribution, gold evidence and generator unchanged when measuring the causal effect of a retrieval configuration.

## 13. Beyond chunk-then-embed

The conventional architecture first divides a source into chunks and then encodes every chunk independently. But this ordering is not inevitable.

Late chunking (Günther et al., 2024) contextualizes tokens using a long-context encoder before pooling tokens into individual chunk representations. A fragment referring to 'it' can then carry information from earlier text identifying the referenced entity. The index still contains relatively fine-grained vectors, but those vectors can reflect surrounding context. This changes the relationship between embedding and segmentation rather than merely searching for a better window length.

ConTEB examines contextual document embeddings more directly, including the ability to distinguish relevant passages within the same document (*Context is Gold to find the Gold Passage*, 2025). Its contextual training approach highlights a difficult problem: enriching local representations with document context without making unrelated passages from one document indistinguishable.

A 2026 taxonomy, *Beyond Chunk-Then-Embed*, organizes chunking approaches along segmentation and embedding-timing dimensions. Another recent preprint, *Contextual Embeddings Beyond the Gold Chunk* (2026), investigates contextual embeddings and evidence labels beyond a single answer-bearing chunk. These directions shift evaluation toward document-wide evidence and away from the assumption that independently encoded chunks are the only useful retrieval units.

There are several practical alternatives.

**Parent-child retrieval** indexes smaller child passages but returns a larger parent section when a child is relevant. It separates search granularity from reader granularity. The risk is excess context or repeatedly returning the same parent, so parent deduplication and a global budget are necessary.

**Late interaction** retains multiple token representations and scores the match between query tokens and document tokens. ColBERT (Khattab & Zaharia, 2020) is a prominent example. Instead of relying exclusively on a single compressed vector, it preserves finer matching structure, at increased index and computation cost.

**Hybrid retrieval** combines lexical and dense candidate lists. Reciprocal rank fusion (Cormack et al., 2009) assigns a score based on rank positions rather than treating incomparable similarity scales as calibrated probabilities. This is useful when lexical matching preserves exact identifiers and dense retrieval discovers paraphrased evidence.

**Reranking** applies a more expensive cross-encoder to a relatively small candidate set. It can use direct query-passage interactions to discriminate hard negatives. It cannot recover a candidate excluded before reranking, so candidate recall should be evaluated separately.

**Iterative retrieval** uses retrieved facts to reformulate later searches. For a restart-policy question, the first result may identify the model variant needed to retrieve the second fact. This is often more efficient than increasing k indiscriminately.

No technique eliminates the need for measuring evidence coverage. Each changes the way the system spends its finite retrieval and generation resources.

## 14. A practical architecture for production RAG

A robust design begins with reliable ingestion. Preserve document structure, stable source IDs, section ancestry, version information and offsets. Verify that scanned pages, tables, footnotes and code have been correctly extracted. If evidence is lost here, a better embedding model will not restore it.

Create a representative evaluation set before large-scale index tuning. Include direct fact questions, paraphrases, exact identifiers, multi-section questions, version-specific questions, ambiguous queries and unanswerable requests. Annotate evidence spans rather than just final answers. When several evidence sets suffice, allow alternatives. Include document-level access permissions and version constraints as part of relevance.

Next, choose a modest grid of retrievers and segmentation settings. Include BM25 or another lexical baseline. Use a few retrieval-tuned dense encoders appropriate for the languages and domain. Verify prefix conventions and actual maximum token lengths. Compare a simple fixed window with a structure-aware baseline. Do not tune 50 parameters before discovering whether the corpus has an ingestion problem.

Use exact search on a manageable sample to separate representational quality from approximate-search quality. Approximate nearest-neighbor indices such as HNSW trade search cost for retrieval fidelity (Malkov & Yashunin, 2018/2020). Measure the overlap with exact top-k results as well as application-level evidence recall. Changing efSearch or quantizing the index can alter retrieval performance even when embedding weights are identical.

Evaluate at fixed k and fixed downstream context budgets. Record source-span recall, complete evidence, evidence precision, number of retrieved documents, duplicate content, index size, embedding latency and query latency. Keep the same downstream prompt and reader for end-to-end comparisons. Include answer correctness, citation support and appropriate abstention rather than using retrieval coverage as a substitute for generation quality.

Use the oracle or a manually constructed sufficient context to diagnose the remaining failures. If even ideal evidence cannot fit, change segmentation or the budget. If the oracle succeeds and retrieval fails, improve ranking, query decomposition or packing. If sufficient evidence reaches the model but the answer fails, investigate reader behavior and instructions.

Finally, choose a configuration that meets reliability and latency constraints on the held-out data. A simple objective might be:

`utility = complete_evidence − λ × context_cost − μ × latency`

Here, λ and μ convert resource consumption into a common decision scale. For important workflows, hard reliability constraints are preferable to an unconstrained weighted score. For example, require a minimum complete-evidence rate on high-risk question classes before comparing costs.

The optimal deployment may use multiple retrieval paths. Exact identifier searches can prioritize lexical ranking. Broad questions can use dense search and document-level expansion. Distributed-evidence questions can trigger decomposition, diverse packing or iterative retrieval. Routing itself needs evaluation because misclassifying a broad question as a narrow one may exclude necessary evidence.

## 15. How to reproduce and extend the experiments

The companion repository includes an offline CPU benchmark and an optional pretrained-model adapter. There is no GPU requirement for the executed core experiment.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
python lab.py
python oracle.py
python compare.py
python figures.py
```

The generated `results.json` contains summary cells and factorial decompositions. `query_results.jsonl.gz` contains individual measurements. `oracle.json` records theoretical feasibility for the finite corpus. `comparison.json` records the paired bootstrap result. All five figures are generated from these files.

To run a pretrained checkpoint, install the optional dependency and point the adapter at a local model directory. For an E5 checkpoint whose model card calls for query and passage prefixes:

```bash
pip install sentence-transformers
python neural.py --model /path/to/e5-small-v2 \
    --query-prefix 'query: ' --passage-prefix 'passage: '
```

Use the model's documented instructions; not every model needs the same prefixes. The adapter does not enable remote code execution. It defaults to local files only; explicitly passing `--allow-download` permits fetching a named model. It skips configurations that exceed the checkpoint's token limit rather than comparing truncated embeddings silently.

To turn this into an application benchmark, replace `corpus()` with actual parsed documents and evidence annotations. Convert every gold interval and chunk interval to the same coordinate system. Hold out entire documents or entities. Extend the candidate index to your production scale and evaluate approximate search against exact search on a sample. Add a deduplicating packer and a cross-encoder reranker, keeping the original implementation as the control.

The most useful extension is not adding another embedding model to the leaderboard. It is determining why each missed question failed. Save the ranked chunks and scores for failures. Visualize the evidence offsets alongside candidate boundaries. Compare the retriever's results against the oracle. A single well-understood failure may be more valuable than another aggregate score.

## 16. Limitations and conclusion

The executed lab is deliberately small and artificial. Its vocabulary, document lengths, identifier-heavy queries and distractor templates do not represent the full diversity of real technical prose. The classical dense and sparse baselines are not equivalent to modern pretrained transformer encoders. Each uses corpus statistics that vary with chunking. The word budget is not a model-token budget. The exact ranking implementation does not represent ANN latency, and no LLM generates answers. The strict prefix packer is one possible policy, not an optimized context-selection algorithm. Three synthetic corpora cannot support broad claims about unseen domains. The optional neural adapter is syntax checked only; actual checkpoint results are left to the reader.

The external literature has its own limitations. Studies use different corpora, metrics, evidence labels, evaluation depths and model settings. Their numbers should be interpreted within those experimental designs. A result from automotive model-element retrieval and a result from SQuAD cannot be divided to claim that one RAG tuning lever is a certain number of times more important than another.

What the experiments do show is that the simplistic separation between representation quality and chunk size is misleading. They interact through evidence locality and available context. Better representations can raise the ranking ceiling, but no model can retrieve information omitted during ingestion or fit an infeasible evidence set into a constrained context. Better segmentation can improve feasibility, but it cannot guarantee that the right passages rank ahead of distractors.

If your RAG system fails, measure what was missing. Did the evidence survive parsing? Could it fit? Was it retrieved? Was it packed without duplication? Did the reader use it correctly?

Once you can answer those questions, the endless search for a universal chunk size becomes unnecessary. The right configuration is the one whose evidence-delivery mechanism matches the information need and the available resources.

**Stop tuning RAG parameters in isolation. Start measuring the information that survives the pipeline.**

## References

- Lewis, P., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS. [Paper](https://arxiv.org/abs/2005.11401).
- Deerwester, S., Dumais, S. T., Furnas, G. W., Landauer, T. K., & Harshman, R. (1990). Indexing by latent semantic analysis. JASIS. [DOI](https://doi.org/10.1002/(SICI)1097-4571(199009)41:6%3C391::AID-ASI1%3E3.0.CO;2-9).
- Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval. [DOI](https://doi.org/10.1561/1500000019).
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP-IJCNLP. [Paper](https://arxiv.org/abs/1908.10084).
- Karpukhin, V., et al. (2020). Dense Passage Retrieval for Open-Domain Question Answering. EMNLP. [Paper](https://arxiv.org/abs/2004.04906).
- Khattab, O., & Zaharia, M. (2020). ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT. SIGIR. [Paper](https://arxiv.org/abs/2004.12832).
- Thakur, N., et al. (2021). BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models. NeurIPS Datasets and Benchmarks. [Paper](https://arxiv.org/abs/2104.08663).
- Wang, L., et al. (2022). Text Embeddings by Weakly-Supervised Contrastive Pre-training. [Paper](https://arxiv.org/abs/2212.03533).
- Muennighoff, N., Tazi, N., Magne, L., & Reimers, N. (2023). MTEB: Massive Text Embedding Benchmark. EACL. [Paper](https://arxiv.org/abs/2210.07316).
- Malkov, Y. A., & Yashunin, D. A. (2018/2020). Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs. IEEE TPAMI. [Paper](https://arxiv.org/abs/1603.09320).
- Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009). Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods. SIGIR. [DOI](https://doi.org/10.1145/1571941.1572114).
- Günther, M., et al. (2024). Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models. [Paper](https://arxiv.org/abs/2409.04701).
- Bhat, S. R., Rudat, M., Spiekermann, J., & Flores-Herr, N. (2025). Rethinking Chunk Size for Long-Document Retrieval: A Multi-Dataset Analysis. [Paper, v2](https://arxiv.org/html/2505.21700v2).
- Amiri, M., & Bocklitz, T. (2025, revised 2026). Chunk Twice, Embed Once: A Systematic Study of Segmentation and Representation Trade-offs in Chemistry-Aware Retrieval-Augmented Generation. [Paper, v2](https://arxiv.org/html/2506.17277v2).
- Qu, R., et al. (2025). Is Semantic Chunking Worth the Computational Cost? Findings of NAACL. [Paper](https://aclanthology.org/2025.findings-naacl.114/).
- Bennani, S., & Moslonka, C. (2026). A Systematic Analysis of Chunking Strategies for Reliable Question Answering. ECIR. [Paper](https://arxiv.org/html/2601.14123v1).
- Roßkothen, J., Inca Pilco, D., Hey, T., Reichmann, C., & Reussner, R. (2026). Evaluating Embedding Models and Preprocessing for Retrieval of MDE Elements in RAG Systems. MODELS Companion. [Publication](https://doi.org/10.1145/3837062.3839371).
- Context is Gold to find the Gold Passage: Evaluating and Training Contextual Document Embeddings. (2025). EMNLP. [Paper](https://arxiv.org/abs/2505.24782).
- Beyond Chunk-Then-Embed: A Comprehensive Taxonomy and Evaluation of Document Chunking Strategies for Information Retrieval. (2026). Preprint. [Paper](https://arxiv.org/abs/2602.16974).
- Contextual Embeddings Beyond the Gold Chunk. (2026). Preprint. [Paper](https://arxiv.org/abs/2610.38854).

*Research integrity: The source paper sections and tables discussed in detail were checked against accessible primary texts. Other references support background concepts or emerging research directions; not every paper received a complete fresh full-text review. The offline classical retrieval experiments, exact oracle, paired bootstrap and implementation tests were executed. The original draft's SQuAD Zenodo percentages were omitted because its primary record could not be accessed. No pretrained embedding or downstream generation benchmark is claimed.*
