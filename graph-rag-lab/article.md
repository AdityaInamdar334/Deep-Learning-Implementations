# Your RAG System Found the Right Documents. It Still Couldn't Find the Answer.

*Why semantic similarity is not enough for relational reasoning, what GraphRAG changes about information retrieval, and how to build a hybrid retrieval system from first principles.*

Imagine that you are debugging an incident in a production system. You ask your AI assistant which team owns the database used by the service that processes payments.

The assistant retrieves five documents. Every one of them looks relevant. They talk about services, database ownership and payment infrastructure. The response sounds confident. But it names the wrong team.

The answer was in the knowledge base all along. The missing ingredient was not another paragraph about databases. It was a chain of relationships connecting the payment service to its dependency, and that dependency to its owner.

I built a small controlled experiment to isolate this failure. Across 1,200 synthetic questions, a one-shot TF-IDF retriever recovered all necessary evidence for every single-hop question, but none of the four-hop questions. A graph with complete relations recovered every path. Then I removed 20% of its edges, and four-hop completeness fell to 39.3%.

The most interesting result, however, came from an alternative that did not require a graph: iterative text retrieval also recovered every chain in this deliberately simple corpus.

That is a more useful conclusion than declaring vector search obsolete. The problem is not merely which data structure we store. It is whether our retrieval operation matches the structure of the question.

![Complete evidence retrieval](figures/complete.png)

*Figure 1. Executed synthetic experiment. TF-IDF is a sparse vector baseline, not a neural embedding model. Graph and iterative methods receive known relation sequences.*

## Abstract

Retrieval-augmented generation (RAG) couples language generation to external evidence. Conventional one-shot retrieval ranks passages independently, whereas many knowledge-intensive questions require compositions of relationships, aggregation or corpus-wide synthesis. This tutorial develops the mathematical distinction between relevance and evidence sufficiency, examines graph construction, path traversal, personalized PageRank, community summarization, iterative retrieval and hybrid routing, and connects these methods to recent literature. A CPU-only experiment illustrates path completeness, sensitivity to missing edges and the importance of strong non-graph baselines. The results are controlled demonstrations, not estimates of production LLM accuracy.

## Contents

1. The retrieval problem beneath RAG
2. Similarity, ranking and evidence sufficiency
3. Multi-hop reasoning as relational composition
4. Building a graph without destroying evidence
5. Traversal, path scoring and personalized PageRank
6. Microsoft GraphRAG and global sensemaking
7. LightRAG, HippoRAG and iterative retrieval
8. What the benchmarks actually establish
9. Aggregation, absence and temporal knowledge
10. Reproducible implementation laboratory
11. Cost-aware hybrid routing
12. Evaluation and production architecture
13. Recent research and open questions

## 1. The retrieval problem beneath RAG

Lewis et al. (2020) formalized retrieval-augmented generation as a combination of parametric generation and non-parametric memory. A model retrieves documents conditioned on a question and uses them to support generation. An idealized RAG-Sequence formulation marginalizes over retrieved documents:

p(y | q) ≈ Σ[d in top-k] pη(d | q) pθ(y | q, d).

Modern prompt-based RAG often concatenates passages rather than explicitly marginalizing over documents. That distinction matters: concatenation permits joint reasoning over multiple pieces of evidence, but the retriever must first deliver those pieces. The generator cannot reliably use facts that never reach its context.

We can separate three failure surfaces. Indexing determines whether information is represented at all. Retrieval determines whether useful evidence enters the context. Generation determines whether the model faithfully reasons over it. A wrong answer alone does not identify which component failed.

Suppose the source text correctly states that Service A depends on Database B and that Database B is maintained by Team C. If a retriever returns only the first statement, a better language model might guess Team C from prior knowledge. That is not successful grounding. It is an unsupported answer that happens to be correct. Conversely, if both statements arrive but the model says Team D, the failure is downstream reasoning rather than retrieval.

This separation is essential for experimentation. Evaluate retrieval with evidence identifiers before evaluating generation with answer labels. Otherwise, improvements in a stronger answer model can conceal weaknesses in retrieval, and failures in a weaker generator can make good retrieval appear ineffective.

## 2. Similarity, ranking and evidence sufficiency

Dense retrieval learns or uses an encoder f that maps a passage or question to a vector. A common score is cosine similarity:

score(q,d) = f(q) · f(d) / (||f(q)|| ||f(d)||).

With normalized vectors, this is simply a dot product. Dense Passage Retrieval (Karpukhin et al., 2020) trains a dual encoder to distinguish relevant passages from negatives. Sparse methods such as BM25 use lexical statistics rather than learned contextual representations. Both can rank highly useful evidence.

The crucial limitation is not that embeddings literally cannot encode relations. They can encode relational meaning, and training data, cross-encoders and query reformulation can improve relational retrieval. Rather, an independent top-k ranking does not explicitly enforce that the chosen set contains every link required by a reasoning chain.

Let E(q) be a gold evidence set and Rk(q) be the retrieved set. Define:

Recall@k = |E ∩ Rk| / |E|.

Complete evidence = 1 if E is a subset of Rk, otherwise 0.

These measure different things. A four-hop question with three of four necessary passages retrieved has 75% recall but zero complete-evidence success. Averages over individual relevant documents can therefore conceal severe downstream limitations.

There may be multiple valid evidence sets. In realistic evaluations, the completeness indicator should accept any sufficient set, rather than penalizing an alternative correct proof. Annotating those alternatives is expensive and incomplete gold evidence can distort comparisons.

Another subtlety is the context budget. If each hop requires a distinct passage and k is smaller than the number of hops, completeness is impossible by construction. A graph that returns four passages must not be compared against a vector baseline limited to two and described as a fair architectural victory. Our lab sets k=5 for paths of at most four facts; it avoids that particular confound, although the methods still have different computation budgets.

Approximate nearest-neighbor indexing introduces another distinction. An HNSW search may fail to find the exact top-k results of its own scoring function (Malkov and Yashunin, 2020). That is index approximation error, not necessarily an embedding problem. Before redesigning the retrieval architecture, compare approximate search with exact search on a representative subset.

## 3. Multi-hop reasoning as relational composition

A knowledge graph can be represented as directed labeled triples (subject, predicate, object). Let G contain:

```text
PaymentService --depends_on--> LedgerDB
LedgerDB --maintained_by--> PlatformTeam
PlatformTeam --reports_to--> EngineeringDirector
```

The question about the service's database owner requires two joins. In relational algebra, select a dependency edge whose subject is PaymentService, join its object against the subject of a maintenance edge, then project the final object.

An SQL implementation might look like this:

```sql
SELECT b.object AS owner
FROM facts a
JOIN facts b ON a.object = b.subject
WHERE a.subject = 'PaymentService'
  AND a.predicate = 'depends_on'
  AND b.predicate = 'maintained_by';
```

A graph implementation performs the equivalent labeled traversal. Neither operation is inherently an LLM task. If entities, predicates and constraints are already known, deterministic software can calculate the result.

For an adjacency matrix Aᵣ associated with relation r, ordinary matrix multiplication counts paths through intermediate nodes. Boolean multiplication instead records whether a path exists. Composing A_depends and A_maintained identifies entities reachable by the specified two-relation sequence. This is fundamentally different from ranking isolated chunks by cosine similarity.

However, the query is usually natural language. The system must identify the starting entity, infer the correct relation sequence, and handle ambiguities such as services that use multiple databases. These are separate inference problems. A graph alone does not solve them.

A learned query planner might output a typed intermediate representation:

```json
{
  "start": "PaymentService",
  "relations": ["depends_on", "maintained_by"],
  "limit": 20
}
```

Validate predicates against an allowlist and bind the starting identifier as a parameter. Never execute arbitrary database instructions emitted by a model without authorization, query limits and appropriate isolation. The output is a candidate plan, not a privileged command.

## 4. Building a graph without destroying evidence

Graph construction is often the expensive part of GraphRAG. Starting with raw text, a pipeline must segment documents, extract entities, identify relationships, resolve aliases and store source provenance. This can involve language models, named-entity recognizers, domain rules or existing structured records.

Entity resolution is particularly dangerous. Suppose two teams both use the abbreviation ML. Merging them incorrectly creates paths that never existed. Keeping every alias separate creates false disconnections. The best choice depends on context, not merely string similarity.

Store facts as assertions rather than eternal truths. An edge should carry a source identifier, evidence span, extraction timestamp, validity interval where known, and possibly extraction confidence. Contradictory assertions should coexist until a resolution rule or human review establishes which applies.

A minimal representation might be:

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Assertion:
    subject: str
    predicate: str
    object: str
    source_id: str
    evidence: str
```

A graph extracted from language is a lossy index of the corpus. Do not discard original passages after extraction. Return source evidence with graph results, particularly when a relationship is conditional, disputed or qualified by surrounding text.

Consider the sentence: "Team A does not maintain Database B after June." Naively extracting an affirmative maintenance edge inverts the meaning. A temporal edge without negation or provenance is not just incomplete; it is misleading.

If each required edge is retained independently with probability p, a unique h-hop chain survives with probability p raised to h. At p=0.8, the four-hop survival probability is 0.4096. Real extraction errors are correlated, alternative paths may exist, and entity linking adds more failure modes, so this is an illustrative model, not a universal graph accuracy law.

## 5. Traversal, path scoring and personalized PageRank

Breadth-first search explores neighbors in increasing hop distance. On a finite graph, unrestricted BFS is O(|V|+|E|), but the number of candidate paths in a bounded-depth expansion can grow approximately as b raised to h for branching factor b. A graph with many high-degree nodes can therefore produce enormous irrelevant contexts.

Typed traversal restricts expansion by predicates and direction. In the lab we know the requested relation sequence, so we follow only matching edges. This is easier than inferring a sequence from natural language. It demonstrates an upper-bound-like condition for the graph component, not an end-to-end system.

For ambiguous questions, personalized PageRank provides a soft alternative. Let P be a row-stochastic transition matrix over nodes, s a normalized distribution over query seed entities, and α the restart probability. The stationary vector satisfies:

π = αs + (1 − α) Pᵀπ.

For dangling nodes, define a redistribution rule so P remains stochastic. Restart repeatedly returns probability mass to query-relevant seeds. The resulting distribution favors nodes connected to the seeds without requiring one predetermined path. Power iteration computes successive estimates until convergence.

Personalized PageRank has limitations. A popular hub can attract probability mass for irrelevant reasons. Undirected edges can erase relation direction. A high score is not a proof that a particular predicate sequence is valid. Use it for candidate ranking, then verify required relationships separately.

Path scoring can combine entity relevance, edge confidence, length penalties and source diversity. Multiplying confidences implicitly assumes a particular probabilistic interpretation; calibration and dependence must be checked. A product of arbitrary model scores is not necessarily a probability. A practical system may instead use a learned reranker trained against annotated evidence paths.

## 6. Microsoft GraphRAG and global sensemaking

The GraphRAG system described by Edge et al. (2024) addresses a problem that is different from a simple two-hop lookup: broad questions about a whole corpus. For example, what themes emerge across thousands of incident reports?

A top-k query retrieves a small collection of passages. Even if each passage is highly relevant, the sample may omit entire classes of incidents. GraphRAG builds an entity-relationship graph, detects hierarchical communities and generates summaries for those communities. The query stage can produce intermediate responses from community reports, then combine them into a final response.

Community detection groups related nodes. Algorithms such as Leiden (Traag et al., 2019) aim to find partitions with strong internal connectivity under a selected quality objective. The partition is a representation of the extracted graph, not an objectively true taxonomy of the source material. Its granularity, extraction choices and high-degree entities affect which topics emerge.

Community summaries compress the evidence. Compression makes global analysis tractable but risks losing rare details or disagreements. A global query engine should expose source citations and allow readers to drill down from summaries into supporting assertions. If a user asks for an exact count or exhaustive compliance finding, community summaries alone are not a reliable database operation.

The original Microsoft study reported improvements in comprehensiveness and diversity on global sensemaking questions over corpora around one million tokens. Its evaluation is scoped to its corpora, questions, baselines and judging protocol. It does not establish universal multi-hop superiority or a specific break-even price for every deployment (Edge et al., 2024).

## 7. LightRAG, HippoRAG and iterative retrieval

GraphRAG is a family rather than one algorithm. LightRAG (Guo et al., 2024) combines graph-derived entity and relationship information with low-level and high-level retrieval signals. The motivation is to handle both specific factual information and broader thematic context without always requiring the same community-summary pipeline.

HippoRAG (Gutiérrez et al., 2024) draws inspiration from associative memory. It builds a graph from extracted relations, uses query-linked entities as entry points and applies personalized PageRank to recover associated evidence. HippoRAG 2 extends this direction with a richer retrieval architecture incorporating passages and semantic associations. These methods illustrate why dense retrieval and graphs need not be competing choices: embeddings can locate seeds and graphs can propagate from them.

There is an equally important alternative: perform retrieval iteratively. Trivedi et al. (2023) interleave retrieval with reasoning, allowing intermediate findings to reformulate later searches. Their IRCoT work reports improvements over non-interleaved retrieval across several multi-step QA datasets. It provides evidence that multi-hop difficulty is not exclusive to graph systems.

For our payment example, retrieve documents about PaymentService, discover LedgerDB, then search for its owner. The second query contains a bridge entity that did not appear in the original query. This process can solve relational questions without constructing a persistent graph. It may require additional sequential calls, and mistakes in the first hop can corrupt subsequent queries.

A tree of summaries offers another choice. RAPTOR (Sarthi et al., 2024) recursively clusters and summarizes text, supporting retrieval at multiple abstraction levels. A hierarchical summary index may be sufficient when the problem is global context rather than explicit relation composition.

Hybrid retrieval is not automatically superior. Reciprocal rank fusion combines ranked lists using Σ 1/(c + rank). It is useful when scores from different sources are incomparable. But combining all retrieved items increases context size and noise. Rerank evidence, deduplicate source passages, and ensure the final context preserves complete reasoning paths.

## 8. What the benchmarks actually establish

The supplied draft cites a vendor comparison associated with Diffbot's KG-LM benchmark. A later FalkorDB account reports 16.7% without knowledge-graph grounding versus 56.2% with it in the original comparison, and zero accuracy for vector retrieval in particular business categories. These are not interchangeable comparisons. The original five-entity threshold was not independently established for this revision, so it should not be presented as a universal cutoff.

The draft also cites a clinical guideline retrieval result and a specific IEEE comparison. Those exact numbers were not verified sufficiently for this article and are omitted. The mechanism can be explained without relying on a medical example whose details are uncertain.

Recent research more directly investigates when a graph is worthwhile. *When to use Graphs in RAG* introduces GraphRAG-Bench and systematically compares graph retrieval against ordinary RAG across different question categories (2025 preprint, accepted at ICLR 2026). *In-depth Analysis of Graph-based RAG in a Unified Framework* (2025) likewise motivates controlled comparisons rather than treating different published scores as interchangeable.

When reading a benchmark, ask whether the answer model, embedding model, extraction model, corpus, context budget and reranking strategy are fixed. Graph approaches sometimes receive a richer preprocessing pipeline or more evidence than a baseline. That may be a useful system comparison, but it does not isolate the effect of the graph itself.

Multi-hop datasets such as HotpotQA (Yang et al., 2018) and MuSiQue (Trivedi et al., 2022) provide useful test cases, but benchmark construction can introduce shortcuts. A question intended to need three hops might contain a lexical cue that reveals the answer directly. Conversely, gold evidence annotations may omit alternative routes. Report both final answer quality and evidence recovery, and inspect examples rather than relying exclusively on aggregate scores.

## 9. Aggregation, absence and temporal knowledge

Suppose a user asks how many production services lack a documented owner. Retrieval cannot establish the answer from a handful of related passages. A complete inventory and a definition of ownership are required.

```sql
SELECT s.id
FROM services s
WHERE NOT EXISTS (
    SELECT 1 FROM ownership o
    WHERE o.service_id = s.id
);
```

This query identifies services with no matching record in the database. It does not establish that those services have no owner in reality. The distinction is the open-world versus closed-world assumption. A missing graph edge may mean an absent relationship, incomplete data or failed extraction. Explicit negative evidence is different from lack of evidence.

Temporal questions require valid-time semantics. A service could have been owned by Team A in March and Team B in June. A graph storing both edges without dates can return contradictory answers. Model the relevant dates and apply them during traversal, not as an afterthought in the answer prompt.

For counts and compliance checks, prefer deterministic database operations over generating counts from retrieved text. Validate that the inventory covers the population being counted and label results as incomplete when it does not.

## 10. Reproducible implementation laboratory

The included lab runs without an API, GPU or downloaded model. It uses Python, scikit-learn, NetworkX and Matplotlib. The corpus generator creates 30 disjoint chains of four directed facts per seed, with random entity identifiers. Ten seeds produce 1,200 questions: 300 for each depth from one to four. Each corpus has 120 documents.

Four retrieval conditions are compared:

- One-shot TF-IDF cosine retrieval, top five documents.
- Iterative TF-IDF, one query per known relation, using the object from the retrieved triple as the next seed.
- Directed typed graph traversal over gold relations.
- The same graph traversal with independent 20% edge deletion.

The graph uses known triples rather than learned extraction. The iterative baseline also gets the known relation plan and reads the object directly from the source triple. These simplifying assumptions deliberately remove query planning and entity resolution errors. A strong dense encoder is not evaluated; TF-IDF is a sparse vector baseline. No answer LLM is used.

Run the code:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
python lab.py
```

The central traversal routine is a small relation-aware expansion:

```python
paths = [(start, [])]
for relation in relations:
    paths = [
        (target, evidence + [data['doc']])
        for node, evidence in paths
        for _, target, data in graph.out_edges(node, data=True)
        if data['relation'] == relation
    ]
```

The complete implementation additionally handles missing nodes and deduplicates evidence identifiers. A failed path returns no evidence, which means partial recall and complete-evidence success coincide in the edge-deletion condition. A production system could retain partial paths and request fallback evidence.

### Results

One-shot TF-IDF complete-evidence rates for one through four hops were 100%, 13.3%, 6.7% and 0%. Individual evidence recall was 100%, 56.7%, 37.8% and 28.3%. The fact that four-hop recall remained positive while completeness was zero is the point: finding some relevant evidence does not mean finding enough.

Both iterative TF-IDF and complete graph traversal reached 100% completeness at every depth in this easy, uniquely identified corpus. The noisy graph reached 77%, 60%, 49% and 39.3%. These means are close to the illustrative independent edge-survival curve, although questions share edges and are not statistically independent.

![Evidence recall](figures/recall.png)

*Figure 2. Mean individual evidence recall across 300 questions per depth. The graph baseline and iterative baseline overlap. No neural embedding or answer generation was tested.*

The perfect iterative result matters. It shows that the experimental failure belongs to the one-shot retrieval strategy, not to all vector representations. The graph is useful, but the ability to discover bridge entities dynamically can accomplish the same task here.

### Extend the experiment

First, add distractor facts with overlapping relation names. Next, replace random identifiers with real names, aliases and homonyms. Test whether entity resolution changes graph completeness. Introduce false-positive edges as well as missing edges. Measure both recall and precision, because a graph that returns many paths may achieve high recall while misleading the answer model.

Then introduce a dense embedding model and a cross-encoder reranker. Compare them with BM25 or TF-IDF, and compare one-shot retrieval with iterative variants. Hold the final evidence-token budget fixed. Track search calls, elapsed time and memory separately. Add a model to predict relation plans only after validating the retrieval mechanism under known plans. This sequence prevents a failure of one component from being mistaken for a failure of another.

## 11. Cost-aware hybrid routing

A graph requires investment before the first query. Let I be the incremental cost of building the graph, M the incremental monthly maintenance cost, and H the number of months over which we allocate indexing. Let N be monthly query volume and f the fraction routed to graph retrieval. If the graph saves Δ dollars of expected downstream failure or correction cost per routed query, but adds g dollars of inference expense, then a simplified net monthly benefit is:

Benefit = N f (Δ − g) − I/H − M.

When Δ exceeds g, the break-even volume is (I/H + M)/(f(Δ − g)). When it does not, additional volume does not pay back the investment under these assumptions. This is an illustrative accounting model, not an empirical estimate of the cost of GraphRAG.

For example, assume $600 incremental indexing cost, amortized over six months, $50 monthly maintenance, 20% graph-routed queries and $0.03 net savings per routed query. Break-even requires 25,000 monthly queries. Changing the failure cost or routed fraction changes the answer substantially. There is no universal $500–$15,000 indexing rule; measure extraction tokens, model pricing, retries, storage and updates for your actual corpus.

The router itself can fail. A false negative sends a relational query to insufficient retrieval; a false positive incurs unnecessary graph expense. Train or calibrate the router on held-out queries with labels based on actual retrieval outcomes rather than merely counting entities. A single-entity question can require multiple hops, and a question mentioning ten entities may be answered by one passage.

For some workloads, begin with one-shot retrieval and trigger iterative retrieval only if an evidence verifier identifies missing facts. For recurring relational workloads with a stable ontology, a persistent graph may amortize repeated discovery. For corpus-wide thematic analysis, hierarchical summaries or community reports may be more appropriate. For aggregation over structured records, execute a database query.

## 12. Evaluation and production architecture

A useful production pipeline separates query interpretation, authorization, retrieval, evidence verification and answer synthesis. Store access-control information with source records. Apply authorization before graph expansion or summary generation; filtering final answer text is not sufficient if restricted facts influenced the context. Summaries derived from multiple documents require their own provenance and permission model.

Use an immutable source version and an assertion identifier. When documents change, update dependent edges, cached summaries and embeddings. Deletion is not simply removing a passage from a vector index; graph-derived summaries and merged entities may retain its information.

Measure several quantities rather than one accuracy score: evidence recall, complete evidence, precision, answer exact match or task-specific scoring, citation support, abstention quality, p95 latency, index build cost, incremental update cost and cost per successful task. For broad sensemaking, evaluate coverage and diversity with human review or carefully calibrated judges. LLM judges can prefer verbosity or stylistic features, so report the judge configuration and check agreement with human judgments.

Use paired comparisons on the same questions. Bootstrap over independent documents or question groups when observations share evidence, rather than treating every hop from the same chain as independent. Use a held-out development set for choosing routing thresholds and a separate final evaluation set. Report failure cases and not just favorable means.

## 13. Recent research and open questions

The 2026 literature continues to investigate whether graph construction and traversal costs are justified. *Is GraphRAG Needed?* (2026) examines a spectrum from basic retrieval to graph and agentic approaches over semi-structured knowledge bases. This is valuable because practitioners usually choose a complete system, not a single isolated retrieval algorithm.

*Mitigating KG Quality Issues* (2026) explicitly investigates imperfect knowledge graphs. The importance is clear from our edge-deletion experiment: graph quality and graph search cannot be treated as independent operational concerns. A method that handles missing or noisy edges may outperform strict traversal even if strict traversal would be ideal on a complete graph.

*Beyond Similarity through Zero-Token Geometric Graphs for Multi-Hop RAG* (September 2026) investigates geometric graph construction as an alternative to expensive LLM-based extraction. Its motivation raises an interesting distinction between a semantic proximity graph and a typed knowledge graph: connectivity can help discover candidates without necessarily providing explicit relational proofs.

*Lightfoot* (November 2026) targets exact, model-free document deletion in graph retrieval systems and compares several approaches under shared extraction, answer and embedding models. This is a particularly relevant direction for systems where documents expire, users revoke access or records must be removed. These recent works are preprints; their reported results should not be treated as settled universal conclusions.

Several open problems remain. How can we estimate the completeness of an extracted graph without annotating the whole corpus? Can a query planner distinguish missing evidence from a genuinely negative answer? Can retrieval systems learn when to switch from semantic search to typed traversal without relying on brittle heuristics? How should a system propagate changes through graph-derived summaries while maintaining access controls? Can benchmark design distinguish better retrieval from extra compute? These questions connect information retrieval, databases, uncertainty estimation and systems engineering.

## Conclusion

The choice between vector RAG and GraphRAG is not a choice between an obsolete technology and its replacement. Similarity search, graph traversal, iterative retrieval, aggregation and hierarchical summarization are different operations. Each has useful applications and characteristic failure modes.

Our controlled experiment demonstrates why one-shot relevance ranking can fail to recover complete paths. It also demonstrates why a perfect graph should not be the only alternative baseline, and why a graph extracted from imperfect data deserves scrutiny.

Build a retrieval system that matches the question. Preserve evidence, verify paths, account for indexing and maintenance, and measure whether the additional architecture helps on your own corpus.

The goal is not to retrieve documents that sound like the answer. It is to retrieve enough evidence to establish the answer.

## References and further reading

- Lewis et al. (2020). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401).
- Karpukhin et al. (2020). [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906).
- Malkov and Yashunin (2020). [Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs](https://arxiv.org/abs/1603.09320).
- Yang et al. (2018). [HotpotQA](https://arxiv.org/abs/1809.09600).
- Trivedi et al. (2022). [MuSiQue: Multihop Questions via Single-hop Question Composition](https://arxiv.org/abs/2108.00573).
- Trivedi et al. (2023). [Interleaving Retrieval with Chain-of-Thought Reasoning](https://arxiv.org/abs/2212.10509).
- Traag et al. (2019). [From Louvain to Leiden](https://doi.org/10.1038/s41598-019-41695-z).
- Edge et al. (2024). [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130).
- Guo et al. (2024). [LightRAG: Simple and Fast Retrieval-Augmented Generation](https://arxiv.org/abs/2410.05779).
- Gutiérrez et al. (2024). [HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models](https://arxiv.org/abs/2405.14831).
- [From RAG to Memory: Non-Parametric Continual Learning for Large Language Models](https://arxiv.org/abs/2502.14802) (2025).
- Sarthi et al. (2024). [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://arxiv.org/abs/2401.18059).
- [In-depth Analysis of Graph-based RAG in a Unified Framework](https://arxiv.org/abs/2503.04338) (2025).
- [When to use Graphs in RAG: A Comprehensive Analysis for Graph Retrieval-Augmented Generation](https://arxiv.org/abs/2506.05690) (2025; ICLR 2026).
- FalkorDB (2025). [GraphRAG vs Vector RAG: Accuracy Benchmark Insights](https://www.falkordb.com/blog/graphrag-accuracy-diffbot-falkordb/) (vendor account, not independent replication).
- [Mitigating KG Quality Issues: A Robust Multi-Hop GraphRAG Retrieval Framework](https://arxiv.org/abs/2603.14828) (2026 preprint).
- [Is GraphRAG Needed? From Basic RAG to Graph-/Agentic Solutions with Context Optimization](https://arxiv.org/abs/2606.25656) (2026 preprint).
- [Beyond Similarity through Zero-Token Geometric Graphs for Multi-Hop RAG](https://arxiv.org/abs/2609.19622) (2026 preprint).
- [Lightfoot: Graph Retrieval-Augmented Generation with Exact, Model-Free Document Deletion](https://arxiv.org/abs/2611.11010) (2026 preprint).

*Research integrity: selected publication pages and abstracts were checked; not every reference was read in full. All laboratory results are executed synthetic retrieval results. No dense neural retrieval, live LLM, learned graph extraction, or production latency was measured. Review the article and AI-assisted code before publication.*
