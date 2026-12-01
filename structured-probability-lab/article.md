# How Does AI Figure Out What It Cannot See?

*From a broken car to diffusion models and AI world models, a practical guide to the mathematics of reasoning under uncertainty.*

Imagine your car refuses to start on Monday morning. The battery might be dead. The starter might be faulty. You turn on the headlights and hear a click. Each observation changes your belief about a problem you cannot directly see.

An AI system faces similar questions when it fills missing pixels, estimates a robot's hidden state, or generates a plausible image from noise. The challenge is not merely predicting an answer. It is representing how possibilities relate and deciding what follows from incomplete evidence.

The difficulty is enormous: a tiny binary RGB image has 2³⁰⁷² possible configurations. Yet the world is not an arbitrary collection of independent possibilities. It has structure. This is the mathematical insight behind probabilistic graphical models.

This article follows all seven sections of Chapter 16 of Goodfellow, Bengio and Courville (2016), with selected subsequent research and original CPU experiments. The companion lab is educational, not a reproduction of large-scale research benchmarks.

## Contents

1. The exponential problem
2. Bayesian networks
3. Conditional independence and d-separation
4. Undirected models and normalization
5. Energy-based models
6. Graph conversion and factor graphs
7. Sampling and inference
8. Structure learning and latent variables
9. Variational inference and neural encoders
10. Restricted Boltzmann machines
11. Modern generative models
12. Research through 2026
13. Practical applications and reproducibility
14. References

## 1. The exponential problem

An image classifier may identify a dog without understanding the background. A generative model instead needs to support density estimation p(x), denoising p(clean | corrupted), missing-value imputation p(missing | observed), and sampling x ~ p(x). These queries need different information. Likelihood is a density or mass, not necessarily a reliable measure of semantic typicality.

A 32 × 32 RGB binary image contains 3,072 variables. For n variables each taking k values, a full probability table has kⁿ entries and kⁿ − 1 independent parameters. This is expensive in memory, statistical sample requirements, marginalization and naive sampling. Chapter 16.1 explains how local dependence provides a way out.

![Figure 1. Analytical parameter counts.](figures/scaling.png)

*Figure 1. The logarithm of parameter count for an unrestricted binary joint distribution and a chain with separate transition tables.*

A binary chain requires only 1 + 2(n − 1) free parameters. At 100 variables the comparison is about 1.27 × 10³⁰ versus 199. The chain is cheaper because it cannot express every joint distribution. This is an inductive assumption, not a compression algorithm for arbitrary probability tables.

## 2. Bayesian networks

Imagine Alice, Bob and Carol running a relay. Carol starts after Bob finishes. Given Bob's finishing time, Alice's finishing time supplies no additional information about Carol's under the assumed model.

![Figure 2. Relay chain.](figures/relay.png)

*Figure 2. Direct and indirect dependencies in a relay race.*

The joint distribution factorizes:

p(A, B, C) = p(A) p(B | A) p(C | B)

A Bayesian network is a directed acyclic graph (DAG) with locally normalized conditional distributions. In general:

p(x) = ∏ᵢ p(xᵢ | parents(xᵢ))

If each variable takes k states and node i has dᵢ parents, the total free table parameters are Σᵢ (k − 1) kᵈⁱ. For bounded parent count d the cost is O(n kᵈ⁺¹). If the three relay times take 100 values each, the full table needs 999,999 parameters while the chain needs 19,899.

![Figure 3. A car diagnosis network.](figures/bayes.png)

*Figure 3. A deliberately simplified model of car faults and observations, not a real diagnostic system.*

The conditional distribution may be a table, Gaussian, neural network, or another normalized distribution. A graph over finishing times cannot encode every simplification: if each runner's personal lap duration is independent, the conditional can be parameterized by differences between finishing times, further reducing parameters. This is a property of the conditional function, not the graph.

A directed arrow specifies a factorization. It is not automatically proof of causation. Graphical-model depth and neural computational depth are also different concepts: a single conditional can be implemented by a hundred-layer neural network.

## 3. Conditional independence and d-separation

A and C are conditionally independent given B if p(A,C | B) = p(A | B)p(C | B) wherever the conditioning event is defined. They can be dependent without B. In an undirected graph, conditioning blocks paths through observed vertices. If all paths between two sets are blocked, separation implies independence.

In a DAG, noncolliders block a path when observed; colliders block a path unless the collider or a descendant is observed. A path is active when every noncollider is unobserved and every collider has itself or a descendant observed. D-separation means no active path remains. An active path permits, but does not guarantee, dependence in a particular parameterization.

![Figure 4. Chain, fork and collider.](figures/dseparation.png)

*Figure 4. The three elementary cases.*

In a chain A → B → C, observing B blocks information flow. In a fork A ← B → C, observing the shared cause B blocks the path. In a collider A → B ← C, observing B opens the path. For example, two unrelated faults can each activate an alarm. Once the alarm is observed, confirming one fault explains away the need for the other.

Our synthetic alarm model sets each fault probability to 0.1, alarm sensitivity to 0.95 when either is present, and false alarm probability to 0.01. Exact enumeration gives P(A)=10%, P(A | alarm)=50.37%, and P(A | alarm,B)=10%. These numbers are calculated from specified probabilities, not measured hardware faults.

![Figure 5. Explaining away.](figures/collider.png)

*Figure 5. Exact posterior calculations.*

```python
from lab import collider
print(collider())
```

Selection on a collider can create misleading correlations in research data. Observing its descendant can also open a path. A graph may omit real independences: context-specific independence, for example, occurs only for particular values of a conditioning variable. A complete DAG can represent any joint distribution but implies no useful independences.

For another example, a binary chain with probability 0.9 of retaining the previous state gives P(Xₙ=1 | X₁=1) = 0.5 + 0.5 × 0.8ⁿ⁻¹. At n=5 this equals 0.7048, and at n=100 it is essentially 0.5.

![Figure 6. Propagation of uncertainty.](figures/chain.png)

*Figure 6. Evidence weakens with distance in this particular Markov chain.*

## 4. Undirected models and normalization

Neighboring image pixels or interacting spins have relationships without a natural direction. A Markov random field (MRF) uses an undirected graph. A clique is a set of pairwise connected vertices. Nonnegative clique potentials express compatibility, rather than individual normalized probabilities:

p̃(x) = ∏꜀ φ꜀(x꜀)

p(x) = p̃(x) / Z

Z = Σₓ p̃(x), or the corresponding integral for continuous variables.

For two binary variables, give equal states weight 3 and different states weight 1. Z=8 and the four probabilities are 3/8, 1/8, 1/8 and 3/8. But for a 100-variable general model, normalization may require exponential work. A sparse graph does not necessarily have low treewidth. Representation and inference complexity are different.

For real-valued variables, φ(x)=x² is not normalizable on the real line. φ(x)=exp(−βx²) is normalizable for β>0, with Z=√(π/β). An arbitrary positive score is not enough to define a density.

The domain also matters. If p̃(x)=exp(bᵀx) and x is a vector of independent binary coordinates, Z=∏ᵢ(1+exp(bᵢ)) and each coordinate has sigmoid probability. If x is restricted to one-hot vectors, Z=Σᵢ exp(bᵢ) and probabilities are softmax. If x ranges freely over real space the same linear score does not normalize. This explains why sigmoid and softmax express different output assumptions.

## 5. Energy-based models

Rather than constraining the potentials to be positive, define an energy E(x) and set p̃(x)=exp(−E(x)). Finite energies give positive weights. The normalized distribution is p(x)=exp(−E(x))/Z, assuming Z is finite. If E(x)=Σ꜀ E꜀(x꜀), the probability is proportional to a product of corresponding expert factors. Different soft constraints can jointly prefer coherent configurations.

With latent h, free energy is F(v)=−log Σₕ exp(−E(v,h)). Hence p(v)=exp(−F(v))/Z. This differs from the variational free-energy functional used in other contexts.

For maximum likelihood, the gradient of negative log likelihood is the observed energy gradient minus its model expectation. The model expectation can be expensive. Contrastive divergence (Hinton, 2002), noise-contrastive estimation (Gutmann and Hyvärinen, 2010), pseudolikelihood and score matching (Hyvärinen, 2005) offer different approximations or alternative objectives. They should not be treated as identical estimators. Score matching learns gradients of log density without directly computing Z. For a differentiable normalized EBM, ∇ₓ log p(x)=−∇ₓE(x).

## 6. Converting graphs and factor graphs

A distribution can be represented by a complete directed or undirected graph. A compact representation that captures many independences is preferable. Directed and undirected languages can lose different independences when converted.

Moralization joins co-parents and then removes directions. A collider's parents must be linked to represent their conditional dependence, so their original marginal independence is no longer encoded by the undirected graph.

![Figure 7. Moralization.](figures/moral.png)

*Figure 7. The triangle retains the distribution as a product of factors but no longer encodes marginal independence of A and B.*

An undirected chordless four-cycle cannot have a perfect DAG representation of its independences. Add a chord to obtain a chordal graph, then orient edges using a suitable perfect elimination ordering (reversed if directing earlier to later). Arbitrary orientations can introduce extra unshielded colliders. Triangulation adds edges and can lose graph-encoded independences, while preserving the ability to represent the original distribution.

![Figure 8. Triangulation.](figures/chord.png)

*Figure 8. A fill-in edge makes this four-cycle chordal.*

Factor graphs resolve ambiguity in MRFs. A triangle might represent three pairwise factors or one three-variable factor. In a bipartite factor graph, circles represent variables, squares represent factors, and edges specify factor arguments. There are no variable-variable or factor-factor edges.

![Figure 9. Factor graph.](figures/factor.png)

*Figure 9. Two overlapping pairwise factors.*

## 7. Sampling and inference

Ancestral sampling visits a DAG in topological order and draws each variable from its local conditional given its sampled parents. This produces exact joint samples when the local samplers are exact. Conditional sampling is not always ancestral: observing a downstream node can change upstream posteriors. In a Bayesian network, inference means computing quantities such as p(hidden | evidence), marginal probabilities or MAP assignments. Prediction, learning and inference are distinct operations.

Variable elimination multiplies factors involving an eliminated variable and sums that variable out. Complexity depends on the largest intermediate factor, often characterized by induced width or treewidth. On a chain, dynamic programming avoids enumerating all joint assignments:

```python
import numpy as np
T = np.array([[.9,.1],[.1,.9]])
m = np.array([0.,1.])
for _ in range(4):
    m = m @ T
print(m)  # [0.2952, 0.7048]
```

Belief propagation computes messages on a factor graph. The variable-to-factor message is the product of incoming messages excluding the recipient. The factor-to-variable message sums the factor times incoming messages over all its other arguments. On a tree, these give exact marginals; on cyclic graphs, loopy BP can be approximate and need not converge. Kschischang et al. (2001) give the classic sum-product framework.

Gibbs sampling instead updates one variable at a time from its conditional given the others. For an MRF, only its neighbors matter. Repeating updates leaves the target distribution invariant and, under suitable ergodicity conditions, converges to it. One sweep is not a guaranteed independent sample. Mixing can be extremely slow.

Our eight-spin Ising ring uses spins sᵢ ∈ {−1,+1} and energy E(s)=−β Σᵢ sᵢsᵢ₊₁ with periodic boundaries. The conditional probability of +1 at site i is sigmoid(2β(sᵢ₋₁+sᵢ₊₁)). Exact enumeration uses 256 configurations. Start Gibbs at all +1, run 2,500 sweeps and discard the first 500.

![Figure 10. Gibbs mixing.](figures/gibbs.png)

*Figure 10. Recorded magnetization traces for three coupling strengths.*

At β=0.3 the sample mean magnetization is −0.006; at β=1.5 it is −0.043875; at β=3 it remains +1. The exact mean is zero in every case by symmetry. Total variation distance at β=3 is 0.500086. At the lower couplings it is 0.12005 and 0.03988, respectively. These single-seed finite-sample errors do not establish monotonic error across all coupling strengths. The striking result is the missed mode at β=3. A sampler can produce plausible-looking states without correctly exploring the distribution.

General exact marginal inference is #P-hard: encode Boolean clauses using local deterministic factors and a tree computing whether all clauses hold. Under uniformly random inputs, the marginal probability that the root is true equals the number of satisfying assignments divided by 2ⁿ. Small factors therefore do not ensure cheap exact inference. The textbook uses this argument in §16.6.

## 8. Learning dependencies: structures versus latent variables

Structure learning searches for a graph. Classical methods include constraint-based independence tests and score-based search, often balancing fit with a complexity penalty such as BIC. A graph learned from observational data may only be identifiable up to a Markov equivalence class. For example, a chain and a fork can encode the same conditional independences. Causal orientation requires assumptions or additional information such as interventions.

NOTEARS (Zheng et al., 2018) represents the graph by a real weighted adjacency matrix W and imposes the smooth acyclicity condition tr(exp(W ⊙ W)) − d = 0. The exponential is a matrix exponential; ⊙ denotes elementwise multiplication. This turns a discrete DAG search into constrained continuous optimization, but does not eliminate nonconvexity or establish causality by itself. DAGMA (Bello et al., 2022) uses a log-determinant acyclicity characterization on an appropriate matrix domain. NOTIME (Berrevoets et al., 2025) investigates identifiability under additional conditions, and Li et al. (2026) study regularization paths in continuous DAG learning.

An alternative is to keep a fixed graph with latent variables and learn parameters. Suppose a hidden state H is true with probability 0.2. Two sensors independently detect it with sensitivity 0.9 and false-positive probability 0.1.

![Figure 11. Latent common cause.](figures/latent.png)

*Figure 11. Conditional independence does not imply marginal independence.*

Each sensor is positive with probability 0.26, but P(both)=0.17 rather than 0.26²=0.0676. Given both positive, P(H=1)=0.95294. The latent cause introduces marginal dependence without a direct sensor-sensor edge. Mixtures, latent topic models, sparse coding and neural latent-variable models exploit this principle. Posterior means E[h | v] or MAP estimates can serve as representations. Meaningful latent variables are not automatically identifiable; refer to Chapter 15 for that distinction.

## 9. Variational inference and amortization

When p(h | v) cannot be computed efficiently, choose an approximate posterior q(h | v). The evidence lower bound (ELBO) is:

ELBO = E_q[log p(v,h) − log q(h | v)]

log p(v) = ELBO + KL(q(h | v) || p(h | v))

KL divergence is nonnegative, so maximizing the ELBO improves a lower bound on log likelihood. Mean-field approximations factorize q across variables, which reduces cost but can miss posterior dependencies and underestimate uncertainty. Structured approximations retain selected dependencies.

A VAE defines p(z)pθ(x | z), and uses an encoder qφ(z | x). For a diagonal Gaussian posterior, sample z=μ+σ⊙ε with ε~N(0,I); this reparameterizes randomness so gradients can reach μ and σ. The ELBO becomes expected reconstruction log likelihood minus KL(qφ || p). The reconstruction term is determined by the chosen observation model, not always MSE.

```python
import torch
mu = torch.zeros(8, 4)
logvar = torch.zeros_like(mu)
z = mu + torch.exp(.5 * logvar) * torch.randn_like(mu)
kl = -.5 * (1 + logvar - mu.square() - logvar.exp()).sum(-1)
```

Amortized inference trains a shared inference network instead of solving a new optimization for every observation. Cremer et al. (2018) distinguish approximation error of the posterior family from amortization error of the shared network. Iterative amortized inference (Marino et al., 2018) combines learned updates with refinement. Fan et al. (2026) incorporate latent neighborhood structure into amortized VI. Sun et al. (2026) study amortized simulation-based generalized Bayesian inference. These are specific research results, not universal replacements for MCMC.

## 10. Restricted Boltzmann machines: the textbook's deep-learning example

The RBM has visible binary variables v and hidden binary variables h. The energy is:

E(v,h) = −bᵀv − cᵀh − vᵀWh

There are no within-layer edges. Hence p(h | v)=∏ⱼp(hⱼ | v), and p(v | h)=∏ᵢp(vᵢ | h). Marginally, visible variables are generally dependent, as are hidden variables.

![Figure 12. RBM.](figures/rbm.png)

*Figure 12. A six-visible, four-hidden RBM.*

P(hⱼ=1 | v)=sigmoid(cⱼ+ΣᵢvᵢWᵢⱼ). P(vᵢ=1 | h)=sigmoid(bᵢ+ΣⱼWᵢⱼhⱼ). We use c for the hidden bias, consistently with the energy equation. Block Gibbs can sample each complete layer in parallel conditioned on the other. Differentiating E with respect to Wᵢⱼ gives −vᵢhⱼ. Free energy for a visible vector is −bᵀv − Σⱼ softplus(cⱼ+(vᵀW)ⱼ).

Our lab fits six visible and four hidden units on two complementary six-bit patterns with independent 8% bit corruption. There are 4,000 training and 1,000 test samples. Enumerating all 64 visible states after summing hidden units analytically makes exact likelihood possible. Adam runs for 160 full-batch steps at learning rate 0.03.

```python
from lab import rbm
r = rbm()
print(r['test_nll'], r['independent_nll'])
```

Held-out negative log likelihood falls from 4.16311 to 2.34295 nats/example. A fitted independent Bernoulli baseline obtains 4.15945. The RBM captures relationships between bits that the baseline cannot. Block Gibbs sampling with 1,024 chains and 100 sweeps has TV distance 0.05104 from the fitted model. This does not establish that the fitted model perfectly recovers the data generator.

![Figure 13. Training curve.](figures/rbm_loss.png)

*Figure 13. Actual training negative log likelihood.*

![Figure 14. Samples.](figures/rbm_samples.png)

*Figure 14. Actual generated six-bit samples.*

The textbook emphasizes dense matrix interactions, distributed learned latents and efficient approximate inference rather than individually engineered semantics. A shallow probabilistic graph can contain deep neural conditionals. RBMs have factorial posteriors but generally nonfactorial priors over hidden variables; sparse coding can exhibit the reverse trade-off. Neither architecture is universally better. Modern models also combine sparse graph structures and learned neural computation, so the 2016 contrast is historical, not a rigid division.

## 11. Modern generative models through a graphical-model lens

### Autoregressive language models

The chain rule gives p(x₁,…,xₜ)=∏ᵢp(xᵢ | x₁,…,xᵢ₋₁). A causal transformer parameterizes those normalized conditionals with shared weights. This is a dense dependency structure over ordered tokens, not necessarily a first-order Markov chain. Teacher-forced likelihood can be evaluated in parallel across positions, while ordinary ancestral generation follows the token order. Attention weights are not automatically edges in a probabilistic causal graph. Exact likelihood is tractable for ordinary autoregressive sequences, but arbitrary conditioning on future tokens can still be hard.

### Diffusion and score-based models

A DDPM (Ho et al., 2020) defines a forward corruption chain q(xₜ | xₜ₋₁) and a learned reverse chain pθ(xₜ₋₁ | xₜ). Starting from a noise prior, ancestral reverse sampling generates data. Training commonly predicts added noise, related to denoising score matching. Song et al. (2021) describe continuous-time forward and reverse stochastic differential equations using the time-dependent score ∇ₓ log pₜ(x). A score field need not be explicitly parameterized as a scalar energy network. Diffusion does not require exact enumeration of every image; its likelihood and sampling have different computational costs.

![Figure 15. Reverse diffusion.](figures/diffusion.png)

*Figure 15. A directed latent-variable chain with intermediate steps abbreviated.*

Flow matching (Lipman et al., 2023) trains a time-dependent vector field along probability paths, then integrates an ODE to transport noise toward data. It is related to diffusion but is not identical to the stochastic reverse chain. Normalizing flows (Rezende and Mohamed, 2015) use invertible transformations and change-of-variables densities; their architectural constraints enable tractable likelihoods for suitable flows.

### Latent state-space models and world models

A hidden Markov model factorizes p(z₁)∏ₜp(xₜ | zₜ)∏ₜ>1 p(zₜ | zₜ₋₁). A control model can condition transitions on actions. Filtering estimates current state from past observations; smoothing also uses future observations; prediction estimates future state. Dreamer (Hafner et al., 2025) learns a recurrent latent world model and improves a policy using imagined trajectories. Its neural transition and observation models are richer than the small Markov chain in our lab. Model error can accumulate during long imagined rollouts. Latent prediction methods such as JEPA do not necessarily define a normalized likelihood; distinguish learned prediction from a fully specified probabilistic model.

### Probabilistic programming and neural message passing

Pyro (Bingham et al., 2019) separates a probabilistic generative program from a guide or inference algorithm, making it easier to express latent variables and fit models via stochastic variational inference. NumPyro provides related tools in JAX. Probabilistic programs can express dynamic execution and do not all correspond to one fixed finite DAG. Neural belief propagation (Kuck et al., 2020) learns message-passing operators over factor graphs; ordinary GNNs share the local aggregation idea but do not automatically implement probabilistically valid inference. The chapter's statement that loopy BP is uncommon in deep learning describes the historical preference, not a ban on its use.

## 12. Research through 2026: making expressive inference tractable again

Probabilistic circuits use sums to represent mixtures and products to combine factors. Smooth sums have children with the same variable scope; decomposable products have children with disjoint scopes. For normalized leaves and mixture weights, these properties make marginalization efficient in circuit size. Other queries such as MAP may require extra restrictions, including determinism. Efficient querying does not guarantee that learning the circuit or representing any distribution is cheap (Choi et al., 2020; Peharz et al., 2020).

![Figure 16. Sum-product circuit.](figures/circuit.png)

*Figure 16. The two-sensor mixture is a small smooth, decomposable circuit. Replace missing normalized leaves by 1 to marginalize them.*

Recent primary research selected for this article:

- Papez et al. (2025), Probabilistic Graph Circuits, investigate tractable generative inference over graph-valued data, not merely ordinary distributions represented by graphs.
- Seng et al. (2025), Scaling Probabilistic Circuits via Data Partitioning, address the practical scaling bottleneck of learning circuits.
- Sidheekh and Natarajan (2026), Geometry-Aware Probabilistic Circuits, investigate geometry-aware mixture structure to better represent local data geometry while preserving relevant tractability properties.
- Fan et al. (2026), Amortized Structural Variational Inference, use local latent neighborhoods to structure neural inference.
- Sun et al. (2026), Amortized Simulation-Based Inference in Generalized Bayes, investigate reusable inference across data and loss-tempering settings.
- Rodriguez and Mihaljević (2026), BNqMark, evaluate LLMs on exact Bayesian network queries and report worsening performance as graph and query complexity increase. This supports using dedicated probability solvers rather than relying on verbal reasoning alone.
- Neural Probabilistic Circuits (2026) combines learned attribute recognition with a circuit-based predictor to support compositional reasoning. Interpretability depends on the quality of attribute predictions and the specified circuit.
- An Energy-Based Perspective on Machine Learning (November 2026 preprint) organizes energy-based methods by energy, inference and learning choices. It is a useful synthesis, not evidence that every modern neural model is literally an identical EBM.

These are selected published abstracts and public research pages, not independently replicated results. The continuing theme is the same as in Chapter 16: how can we build expressive distributions while still answering useful questions efficiently?

## 13. Practical applications and reproducibility

A robot with noisy sensors needs a posterior state and a transition model conditioned on actions. An imputation system needs a conditional distribution rather than only a single guessed value. A medical decision-support model needs validated probabilities and a way to incorporate evidence; the toy alarm is not clinical advice. A recommendation system may use latent common factors to model correlated preferences. A scientific inverse problem may use a simulator with approximate posterior inference. A generative image system needs a tractable training objective and practical sampling strategy. Choose the graph and inference method jointly, not independently.

To run the lab, extract the companion repository and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python lab.py
python diagrams.py
python -m unittest -v
```

Five unit tests passed. The JSON and logs contain actual results. Try changing the fault prior, increasing chain length, initializing Gibbs in both modes, or training the RBM on data with weaker bit dependencies. Compare samples with exact probabilities whenever enumeration is possible. The lab uses synthetic data, a single seed for stochastic experiments and tiny models; it does not benchmark large-scale diffusion or world models. The graph diagrams are original conceptual illustrations. Numerical results can vary across library versions.

## Conclusion

The next time your car fails to start, remember that you are solving a problem of inference. You do not observe every underlying variable. You exploit relationships, update beliefs and avoid considering every possible combination of events.

Graphical models formalize that idea. Their most important contribution is not the drawing of a graph. It is the separation of what a distribution represents, how we learn its parameters and how we answer questions about it. A model can be compact but hard to query, expressive but hard to sample, or simple but wrong under a distribution shift.

Modern deep learning has not eliminated this problem. Neural networks allow us to specify much richer local distributions and inference procedures. Diffusion, VAEs, probabilistic circuits and world models illustrate different compromises. The art is deciding which dependencies deserve modeling and which queries must remain affordable.

## References

1. Goodfellow, Bengio and Courville (2016). [Deep Learning, Chapter 16](https://www.deeplearningbook.org/contents/graphical_models.html).
2. Koller and Friedman (2009). [Probabilistic Graphical Models: Principles and Techniques](https://mitpress.mit.edu/9780262013192/probabilistic-graphical-models/).
3. Kschischang, Frey and Loeliger (2001). [Factor Graphs and the Sum-Product Algorithm](https://doi.org/10.1109/18.910572).
4. Hinton (2002). [Training Products of Experts by Minimizing Contrastive Divergence](https://doi.org/10.1162/089976602760128018).
5. Hyvärinen (2005). [Estimation of Non-Normalized Statistical Models by Score Matching](https://jmlr.org/papers/v6/hyvarinen05a.html).
6. Gutmann and Hyvärinen (2010). [Noise-Contrastive Estimation](https://proceedings.mlr.press/v9/gutmann10a.html).
7. Kingma and Welling (2014). [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114).
8. Rezende and Mohamed (2015). [Variational Inference with Normalizing Flows](https://proceedings.mlr.press/v37/rezende15.html).
9. Blei, Kucukelbir and McAuliffe (2017). [Variational Inference: A Review for Statisticians](https://doi.org/10.1080/01621459.2017.1285773).
10. Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
11. Zheng et al. (2018). [DAGs with NO TEARS](https://arxiv.org/abs/1803.01422).
12. Cremer et al. (2018). [Inference Suboptimality in Variational Autoencoders](https://proceedings.mlr.press/v80/cremer18a.html).
13. Marino et al. (2018). [Iterative Amortized Inference](https://proceedings.mlr.press/v80/marino18a.html).
14. Bingham et al. (2019). [Pyro](https://jmlr.org/papers/v20/18-403.html).
15. Kuck et al. (2020). [Belief Propagation Neural Networks](https://papers.neurips.cc/paper_files/paper/2020/hash/07217414eb3fbe24d4e5b6cafb91ca18-Abstract.html).
16. Ho et al. (2020). [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239).
17. Song et al. (2021). [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456).
18. Choi, Vergari and Van den Broeck (2020). [Probabilistic Circuits](https://yoojungchoi.github.io/publications/ProbCirc20/).
19. Peharz et al. (2020). [Einsum Networks](https://proceedings.mlr.press/v119/peharz20a.html).
20. Bello et al. (2022). [DAGMA](https://github.com/kevinsbello/dagma).
21. Lipman et al. (2023). [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747).
22. Hafner et al. (2025). [Mastering Diverse Control Tasks through World Models](https://doi.org/10.1038/s41586-025-08744-2).
23. Berrevoets et al. (2025). [Differentiable Causal Structure Learning with Identifiability by NOTIME](https://proceedings.mlr.press/v258/berrevoets25a.html).
24. Papez et al. (2025). [Probabilistic Graph Circuits](https://proceedings.mlr.press/v286/papez25a.html).
25. Seng et al. (2025). [Scaling Probabilistic Circuits via Data Partitioning](https://proceedings.mlr.press/v286/seng25a.html).
26. Fan et al. (2026). [Amortized Structural Variational Inference](https://proceedings.mlr.press/v300/fan26b.html).
27. Sidheekh and Natarajan (2026). [Geometry-Aware Probabilistic Circuits via Voronoi Tessellations](https://proceedings.mlr.press/v306/sidheekh26a.html).
28. Sun et al. (2026). [Amortized Simulation-Based Inference in Generalized Bayes via Neural Posterior Estimation](https://proceedings.mlr.press/v306/sun26ae.html).
29. Rodriguez and Mihaljević (2026). [BNqMark](https://proceedings.mlr.press/v343/rodriguez26a.html).
30. [Neural Probabilistic Circuits (2026)](https://link.springer.com/article/10.1007/s10994-026-07118-7).
31. [Regularization Paths for Continuous DAG Learning (2026)](https://www.cs.cornell.edu/~diyang01/papers/regularization-paths/).
32. [An Energy-Based Perspective on Machine Learning (2026 preprint)](https://arxiv.org/abs/2611.14383).
