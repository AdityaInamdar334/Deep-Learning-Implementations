# The Mathematics That Turned Impossible Probability Calculations Into Neural Networks

*How machines learn to discover hidden information without calculating every possibility, from expectation maximization and sparse coding to VAEs and modern probabilistic AI.*

For a long time, researchers faced an uncomfortable problem in machine learning.

They knew how to construct mathematical models describing how observations were generated. But reversing those models to discover what produced an observation was often computationally intractable.

Even a modest model containing 40 binary hidden variables can have more than a trillion possible explanations for a single observation.

Researchers needed a different approach. Instead of calculating the exact probability distribution, they began constructing simpler distributions that could approximate it.

Then came an even more interesting discovery: rather than repeatedly solving these approximation problems, they could train neural networks to perform inference themselves.

But what happens when the approximation throws away information that actually matters?

In one of my experiments, a mathematically optimal approximation recovered the exact posterior mean while underestimating its marginal variance by 98.01%. In another, two identical algorithms became almost completely certain about opposite explanations of the same observation.

The mathematics explains why. And understanding that mathematics reveals how some of the most important architectures in modern artificial intelligence actually work.

[FIGURE: cover.png]

*Illustration: the exact posterior and the optimal independent approximation share the same mean, but not the same uncertainty.*

## Abstract

Approximate inference is a computational response to the difficulty of marginalizing latent variables in probabilistic models. This article presents a unified treatment of variational objectives, expectation maximization, maximum a posteriori inference, sparse coding, mean-field factorization, amortized inference and modern neural posterior estimation. We derive the evidence lower bound (ELBO), coordinate-ascent updates for binary and Gaussian latent variables, and the relationship between proximal optimization and learned inference. Five reproducible CPU experiments isolate the effects of distributional restrictions, initialization and inference-function capacity. In a correlated Gaussian with correlation 0.99, the optimal independent reverse-KL approximation preserves the exact posterior mean but underestimates each marginal variance by 98.01%. In a two-cause binary model, different initializations favor opposing explanations with near-unit marginal probabilities despite symmetric exact posterior marginals. Additional experiments investigate mixture-model learning, sparse reconstruction and a restricted shared inference function. We distinguish analytical results, measured synthetic results and findings from published literature. The discussion extends to variational autoencoders, normalizing flows, simulation-based inference, sparse autoencoders and selected 2026 research. The central conclusion is that computationally convenient inference must be evaluated against the information and decisions it is intended to support.

**Keywords:** Approximate inference; variational inference; ELBO; Bayesian computation; amortization; sparse coding; latent-variable models; neural posterior estimation.

**Article type:** Technical review with reproducible educational experiments. Research coverage: selected publications through 2026.

## Contributions and scope

1. A mathematical derivation of the major inference objectives, with practical interpretations.
2. Controlled examples with exact reference distributions that isolate approximation error from model uncertainty.
3. A reproducibility package with five experiments, numerical outputs, five tests and 21 original visuals.
4. A comparison of established methods and contemporary research, with attention to computational cost, calibration and model misspecification.

The experiments are demonstrations of known mathematical phenomena, not claims of newly discovered inference algorithms or state-of-the-art benchmark results.

## Table of contents

- **1. Problem formulation and notation**
  - 1.1 Observations, hidden causes and Bayes’ rule
  - 1.2 Three questions that a posterior can answer
  - 1.3 Notation and assumptions
- **2. Computational complexity and explaining away**
  - 2.1 Combinatorial growth and posterior dependence
  - 2.2 Exact inference and graphical structure
  - 2.3 Sampling versus optimization
- **3. Variational inference and the evidence lower bound**
  - 3.1 The variational objective and KL identity
  - 3.2 Derivation using Jensen's inequality
  - 3.3 Numerically stable implementation
- **4. Divergence objectives and posterior geometry**
  - 4.1 Forward and reverse KL
  - 4.2 The effect of support mismatch
- **5. Expectation maximization**
  - 5.1 E-step, M-step and the Gaussian mixture experiment
  - 5.2 Why monotonic improvement does not establish identifiability
  - 5.3 Generalized and stochastic EM
- **6. Maximum a posteriori inference and sparse coding**
  - 6.1 Point estimates and the sparse objective
  - 6.2 Prior assumptions and decision consequences
- **7. Proximal optimization: ISTA and FISTA**
  - 7.1 Soft thresholding and the original experiment
  - 7.2 Proximal gradients and convergence
- **8. Mean-field and structured variational inference**
  - 8.1 Factorization and coordinate updates
  - 8.2 Conditional independence is not the same as independent computation
- **9. Binary latent variables and explaining away**
  - 9.1 Binary fixed-point equations and measured results
  - 9.2 Exact enumeration as a debugging oracle
- **10. Calculus of variations**
  - 10.1 Functional optimization and maximum entropy
  - 10.2 Functional derivative as a limiting perturbation
- **11. Continuous latent variables and uncertainty**
  - 11.1 Exact Gaussian posterior and the variance experiment
  - 11.2 Conditional variance, marginal variance and the geometry of error
  - 11.3 A direct computational reference
- **12. Interactions between inference and learning**
  - 12.1 Joint optimization of the model and guide
  - 12.2 A useful decomposition for model selection
- **13. Amortized inference and its approximation gaps**
  - 13.1 Shared inference and the two gaps
  - 13.2 When does amortization pay off?
- **14. Wake-sleep, LISTA and sparse autoencoders**
  - 14.1 Recognition networks and algorithm unrolling
  - 14.2 Sparse inference as a reusable computational module
- **15. Variational autoencoders**
  - 15.1 ELBO and reparameterization
  - 15.2 The decoder likelihood determines the reconstruction loss
  - 15.3 A follow-along training step
- **16. Expressive posteriors and stochastic objectives**
  - 16.1 IWAE, black-box inference and flows
  - 16.2 Importance weights and numerical stability
  - 16.3 Deriving a simple affine flow
- **17. Simulation-based inference and diffusion posteriors**
  - 17.1 Learning to invert a simulator
  - 17.2 Likelihood-free inference and validation
- **18. Research developments through 2026**
  - 18.1 Selected directions in the literature
  - 18.2 What the verified 2026 studies contribute
- **19. Software and practical applications**
  - 19.1 Probabilistic programming and generative AI
  - 19.2 From research prototype to production inference service
- **20. Evaluation, limitations and open problems**
  - 20.1 Metrics beyond the training loss
  - 20.2 A validation protocol for engineers
  - 20.3 Threats to validity and open questions
- **21. Experimental methodology and reproducibility**
  - 21.1 Running the companion laboratory
  - 21.2 Experimental methodology and reproducibility record
  - 21.3 Results summary and interpretation
- **Conclusion**
- **References**

## 1. Problem formulation and notation

### 1.1 Observations, hidden causes and Bayes’ rule

Imagine arriving at work and discovering that your web application has become slow. CPU utilization, memory consumption and request latency are observable. The underlying cause is not. Perhaps the database is overloaded, perhaps traffic has increased, or perhaps both problems are happening simultaneously.

A probabilistic model distinguishes observed variables x from hidden, or latent, variables z. It describes their relationship through the joint distribution pθ(x,z). Inference reverses the generative relationship: given x, estimate pθ(z | x).

Bayes' rule gives us:

pθ(z | x) = pθ(x,z) / pθ(x)

pθ(x) = Σz pθ(x,z)

For continuous z, the sum becomes an integral. This denominator is the evidence, or marginal likelihood. Learning estimates model parameters θ; inference estimates latent variables given those parameters and an observation. These operations interact, but they are not the same.

[FIGURE: inference.png]

*Figure 1. A generative model explains observations through latent causes; inference reverses the relationship.*

### 1.2 Three questions that a posterior can answer

A posterior is a reusable representation of uncertainty. In a fault-diagnosis system, a marginal probability answers whether a particular component has failed. A joint probability answers whether two components have failed together. A posterior expectation answers how costly the probable failures might be. These queries require different information, even though they arise from the same distribution.

For a function g, the posterior expectation is E[g(z) | x] = ∫ g(z)p(z | x) dz. (1)

Replacing p with q yields an approximation whose error depends on g. An approximation that estimates a mean accurately can perform poorly when g is an indicator of a rare event. Thus posterior quality is not reducible to one number. In a decision system, choose an action a that minimizes E[loss(a,z) | x]. This formulation separates statistical inference from the cost of acting on its result. A classifier optimized for accuracy and a maintenance system optimized for costly missed faults may make different decisions using the same posterior.

### 1.3 Notation and assumptions

Throughout, x denotes observed data, z or h denotes hidden variables, θ denotes generative parameters, φ denotes shared inference parameters and λ denotes local variational parameters (unless explicitly used for a sparsity coefficient or multiplier). Expectations are taken under the subscripted distribution. Logarithms are natural; KL and log likelihood are reported in nats. We assume well-defined probability models and finite expectations wherever a derivation requires them. Continuous densities depend on a reference measure, and a density value itself need not be bounded by one.

## 2. Computational complexity and explaining away

### 2.1 Combinatorial growth and posterior dependence

With m binary hidden variables, there are 2ᵐ possible configurations. Ten variables give 1,024 states. Forty give 1,099,511,627,776. One hundred give approximately 1.27 × 10³⁰.

[FIGURE: scaling.png]

*Figure 2. The exponential growth of a binary latent space.*

Enumeration is not always necessary. Tree-structured graphical models can exploit message passing; linear-Gaussian models have analytical posteriors; restricted Boltzmann machines have conditionally independent hidden units given visible units. Deep Boltzmann machines and nonlinear directed models often lack those convenient structures. The actual difficulty depends on dependencies, not just the number of variables [1, 40].

Imagine a wet office floor. A spilled bottle and a leaking pipe could both explain it. Finding a spilled bottle makes the pipe explanation less necessary. Even if these causes were independent beforehand, conditioning on the wet floor can make them dependent. This phenomenon is called explaining away.

[FIGURE: collider.png]

*Figure 3. Conditioning on a common consequence can create posterior dependence between independent causes.*

### 2.2 Exact inference and graphical structure

For a chain with T latent variables and K possible states per variable, direct enumeration has Kᵀ terms. Yet if the joint distribution factors into adjacent transitions and local observation likelihoods, the forward recursion can sum over states in O(TK²) arithmetic operations. Define α₁(j) = p(z₁=j)p(x₁|z₁=j); then αₜ(j) = p(xₜ|zₜ=j) Σᵢ αₜ₋₁(i)p(zₜ=j|zₜ₋₁=i). Summing α_T gives the evidence. Forward-backward recursions recover smoothing marginals. This is an example of exact message passing, not approximate inference [40].

For general graphs, eliminating a variable can create a new factor connecting its neighbors. The largest intermediate factor depends on the elimination order and graph treewidth. A binary model with large treewidth may require exponentially large factors, even when each original factor is small. This is why selecting a graphical architecture is also a decision about inference cost.

### 2.3 Sampling versus optimization

Markov chain Monte Carlo represents a posterior by a collection of dependent samples. Variational inference instead selects a distribution from a tractable family. Sampling can asymptotically target the full posterior under appropriate conditions, but finite chains can mix poorly. Variational inference can be faster and provide a compact representation, but its family and objective can introduce systematic bias. Neither strategy dominates on every problem. The experiments below use exact reference distributions to avoid confusing one approximation with ground truth.

## 3. Variational inference and the evidence lower bound

### 3.1 The variational objective and KL identity

Instead of computing the true posterior pθ(z | x), introduce a tractable distribution qφ(z | x). Choose its parameters to approximate the posterior. This is variational inference [2].

The variational family determines what shapes q can represent. A diagonal Gaussian is cheap but cannot express correlations; a full-covariance Gaussian represents correlations but not arbitrary multimodality. Mixtures and flows offer more expressive alternatives at additional cost.

The objective follows from KL divergence:

KL(q || p) = E_q[log q(z | x) − log pθ(z | x)]

Substituting Bayes' rule and rearranging gives:

**log pθ(x) = ELBO(θ, q) + KL(q || pθ(z | x))**  (2)

where

ELBO(θ, q) = E_q[log pθ(x,z) − log q(z | x)]  (3)

Because KL divergence is nonnegative, the evidence lower bound cannot exceed log evidence. At fixed θ, maximizing the ELBO is equivalent to minimizing reverse KL to the posterior. The exact posterior need not be evaluated to compute the bound, provided we can evaluate the joint density and sample or integrate under q.

[FIGURE: elbo.png]

*Figure 4. At fixed model parameters, the gap between the ELBO and log evidence is the reverse KL divergence.*

Equivalently, ELBO = E_q[log pθ(x,z)] + H(q). The first term rewards explanations compatible with the probabilistic model, while entropy prevents unnecessary concentration. For continuous distributions this is differential entropy, which can be negative.

### 3.2 Derivation using Jensen's inequality

When q has sufficient support, pθ(x) = E_q[pθ(x,z)/q(z|x)]. Because log is concave, log E_q[w] ≥ E_q[log w]. This is another route to the ELBO. Equality holds when the importance ratio is constant q-almost surely, with appropriate support; this occurs for the exact posterior. If q excludes regions of positive posterior mass, the expectation may integrate only part of the evidence, but the ELBO inequality still follows from the nonnegative KL identity.

The ELBO identity is useful because evidence is constant with respect to φ at fixed θ. It is not constant with respect to θ. This matters when jointly optimizing the generative model and inference model. A tighter bound at one parameter setting does not imply a better generative model than another parameter setting.

### 3.3 Numerically stable implementation

For discrete problems with a small state space, compute log weights first and normalize using log-sum-exp. If a is the largest log weight, log Σᵢ exp(lᵢ) = a + log Σᵢ exp(lᵢ−a). This prevents overflow when scores are large and reduces underflow. For entropy calculations, use a stable xlogy implementation so that 0 log 0 is treated as zero. Never add arbitrary epsilons to probabilities without considering whether that changes the objective or masks a support error.

## 4. Divergence objectives and posterior geometry

### 4.1 Forward and reverse KL

Suppose a forecast says either heavy rain or no rain is equally plausible. Reporting light drizzle may have a sensible average but misses the structure of the uncertainty.

KL(p || q) = E_p[log(p/q)]

KL(q || p) = E_q[log(q/p)]

These quantities are generally different. Forward KL strongly penalizes missing target mass; reverse KL strongly penalizes placing approximate mass where the target density is small. With a single Gaussian approximating separated modes, forward KL may cover both modes while reverse KL may prefer one. These are tendencies in restricted approximation problems, not universal laws.

[FIGURE: kl.png]

*Figure 5. Illustrative mass-covering and mode-seeking Gaussian approximations to a bimodal target.*

### 4.2 The effect of support mismatch

If q assigns positive probability where p assigns zero, KL(q || p) is infinite. If p assigns positive probability where q assigns zero, KL(p || q) is infinite. A reverse-KL solution may therefore omit some target support, while a forward-KL solution must cover it. This explains the common mode-seeking and mass-covering descriptions. The behavior still depends on the family, relative mode masses and geometry of the problem.

In a separated two-mode target, a Gaussian covering both modes may assign substantial probability to the valley between them. A narrow Gaussian centered at one mode may avoid that valley but miss the second explanation. Changing the divergence does not create expressive capacity. A two-component mixture or appropriate flow may be able to represent both, though it introduces another optimization problem. For an application such as risk estimation, missing a rare but costly mode can matter more than obtaining a low average divergence.

## 5. Expectation maximization

### 5.1 E-step, M-step and the Gaussian mixture experiment

A coffee shop records customer spending but does not know which visitors bought only coffee and which bought a meal. Start with guesses for the two groups' average spending. Estimate which transactions belong to each group, update the groups using those estimates, and repeat.

Expectation maximization (EM) formalizes this procedure [3, 4].

E-step: q⁽ᵗ⁾(z) = pθ⁽ᵗ⁾(z | x)

M-step: θ⁽ᵗ⁺¹⁾ = argmaxθ E_q[log pθ(x,z)]

The exact E-step makes the ELBO tight at the old parameters. An improving M-step raises that bound, so the new observed-data likelihood cannot decrease. This argument does not guarantee a global optimum. Variational EM replaces the exact E-step with restricted optimization of q, and improvements in the bound then need not imply improvements in exact likelihood.

[FIGURE: em_cycle.png]

*Figure 6. EM alternates posterior inference and parameter estimation.*

For a Gaussian mixture, p(x) = Σk πk N(x; μk, σk²). The responsibility of component k for observation i is its weighted density divided by the sum of all weighted component densities. Set Nk = Σi rik. Then πk = Nk/N, μk = Σi rik xi / Nk, and σk² = Σi rik (xi − μk)² / Nk.

```python
import numpy as np
from scipy.special import logsumexp

def em(x, steps=50):
    mu = np.array([-1., 1.])
    var = np.ones(2)
    pi = np.ones(2) / 2
    history = []
    for _ in range(steps):
        logp = np.log(pi) - .5 * (
            np.log(2*np.pi*var) + (x[:, None]-mu)**2/var)
        norm = logsumexp(logp, axis=1)
        history.append(norm.sum())
        r = np.exp(logp - norm[:, None])
        n = r.sum(0)
        pi = n / len(x)
        mu = r.T @ x / n
        var = (r * (x[:, None]-mu)**2).sum(0) / n
    return mu, var, pi, np.array(history)
```

In the original lab, 700 samples came from N(−2, 0.7²) and 300 from N(3, 1.1²). Without component labels, EM estimated means −2.02258 and 3.01413, standard deviations 0.69308 and 1.06942, and weights 70.19% and 29.81%. The recorded log likelihood increased from −2887.01 to −1784.73 over 50 iterations. This is a synthetic single-seed demonstration. Production mixture fitting needs variance floors, empty-component handling and multiple initializations.

[FIGURE: em.png]

*Figure 7. Original measured EM likelihood trajectory.*

### 5.2 Why monotonic improvement does not establish identifiability

Mixture likelihood is invariant to component permutations. Exchanging the two sets of component parameters produces the same observed density, so component labels have no intrinsic meaning. Moreover, an unconstrained Gaussian mixture likelihood can become unbounded if one component collapses onto a single observation with vanishing variance. Practical systems constrain covariance or regularize the optimization. Run several initializations and compare held-out log likelihood, not merely the likelihood of the training data. The present experiment uses a favorable separation and one initialization, and should not be interpreted as evidence that EM always discovers the generating clusters.

### 5.3 Generalized and stochastic EM

A generalized M-step need only improve the expected complete-data objective; it need not maximize it exactly. This matters when the model contains a neural decoder whose parameters require gradient optimization. Stochastic or minibatch approaches can scale to larger datasets, but individual noisy updates do not carry the same deterministic monotonicity guarantee. Variational EM introduces another distinction: its restricted E-step may improve the bound while leaving the exact observed likelihood unchanged or lower. These distinctions are essential when interpreting training curves [3,4].

## 6. Maximum a posteriori inference and sparse coding

### 6.1 Point estimates and the sparse objective

Sometimes we only need the most plausible hidden explanation. Maximum a posteriori inference [1, 40] selects z* = argmax_z p(z | x) = argmax_z log p(x,z). Evidence cancels because it is independent of z. MAP differs from maximum likelihood parameter estimation because MAP includes a prior. A Gaussian prior induces a quadratic penalty; a Laplace prior induces an absolute-value penalty.

The posterior mean minimizes squared-error Bayes risk, a median minimizes absolute-error risk, and a discrete mode minimizes zero-one loss. No point estimate preserves the whole distribution. For discrete variables, MAP can be interpreted as optimizing over point-mass variational distributions; a continuous Dirac mass is singular relative to a continuous posterior and does not have an ordinary finite-KL ELBO interpretation.

Imagine hearing a song and recognizing the guitar, drums and piano. Sparse coding decomposes observations into a small number of reusable dictionary elements [5]. Let x ≈ Wh and assume independent Laplace priors on h and Gaussian observation noise of variance σ². MAP inference minimizes:

J(h) = ½‖x − Wh‖² + α‖h‖₁

where α = λσ² and λ is the Laplace rate. If learning W too, constrain dictionary-column norms to prevent arbitrary rescaling of W and h. Alternating sparse inference and dictionary updates is generally nonconvex jointly.

[FIGURE: sparse.png]

*Figure 8. A sparse code selects a subset of reusable dictionary atoms.*

### 6.2 Prior assumptions and decision consequences

For a Gaussian likelihood with known observation variance σ², a Gaussian parameter prior with variance τ² gives a MAP objective proportional to squared reconstruction error plus (σ²/τ²) times the squared parameter norm. A Laplace prior gives an L1 term after rescaling. The penalty strength therefore depends on the relationship between prior scale and observation noise. Choosing a regularization coefficient is equivalent to choosing a particular relative weighting of these assumptions.

Sparse recovery is not identical to sparse prediction. If two dictionary columns are identical, multiple coefficient vectors can produce the same reconstructed observation. No deterministic algorithm can uniquely recover which of the two generated the observation without additional information. This is a question of identifiability rather than computational effort. When reporting sparse coding experiments, distinguish reconstruction error, objective value, number of nonzero coefficients and exact support recovery.

## 7. Proximal optimization: ISTA and FISTA

### 7.1 Soft thresholding and the original experiment

The L1 penalty is nondifferentiable at zero. Proximal gradient descent handles it by combining a smooth reconstruction gradient with soft thresholding.

u = h − η Wᵀ(Wh − x)

h_new = sign(u) max(|u| − ηα, 0)

With η = 1/‖W‖₂², this is the iterative shrinkage-thresholding algorithm (ISTA). Small coefficients become exactly zero. FISTA introduces acceleration for appropriate convex objectives [6].

[FIGURE: threshold.png]

*Figure 9. Soft thresholding removes small coefficients exactly.*

```python
def ista(x, W, alpha=.12, steps=300):
    h = np.zeros(W.shape[1])
    L = np.linalg.norm(W, 2)**2
    history = []
    for _ in range(steps):
        u = h - W.T @ (W @ h - x) / L
        h = np.sign(u) * np.maximum(abs(u)-alpha/L, 0)
        history.append(.5*np.linalg.norm(W@h-x)**2
                       + alpha*abs(h).sum())
    return h, np.array(history)
```

In the lab, a normalized 16 × 32 dictionary generated a noisy observation using three nonzero coefficients. After 300 steps, the recorded objective decreased from 1.02182 to 0.48905. Yet the inferred code contained six coefficients exceeding 10⁻⁶ in magnitude. A low objective does not establish exact latent recovery. Dictionary coherence, noise, regularization and identifiability matter.

[FIGURE: ista.png]

*Figure 10. Measured optimization trajectory, not a guarantee of support recovery.*

### 7.2 Proximal gradients and convergence

ISTA solves a composite convex objective f(h)+g(h), where f is smooth and g is the L1 penalty. Its update minimizes a local quadratic surrogate: h_new = argmin_u [g(u) + (1/2η)||u−(h−η∇f(h))||²]. The minimization separates over coefficients and yields soft thresholding. For the fixed dictionary quadratic, the Lipschitz constant L is the largest eigenvalue of WᵀW. With η ≤ 1/L, exact ISTA updates decrease the objective. FISTA uses extrapolation and improves the standard worst-case objective-gap rate from O(1/t) to O(1/t²) for suitable convex problems [6]; ordinary FISTA objective values need not decrease monotonically at every step.

A practical stopping criterion monitors relative objective improvement or the proximal-gradient residual. Using a fixed 300 steps is convenient for reproducibility, but the required number of iterations depends on dictionary conditioning. A sparse representation obtained early may look plausible even while the optimizer is far from its best objective.

## 8. Mean-field and structured variational inference

### 8.1 Factorization and coordinate updates

Imagine trying to model every interaction between employees in a large company. A simplified approximation describes each employee independently, while allowing their estimated behavior to respond to the others' average behavior.

Mean field imposes q(z) = ∏i qi(zi). For m binary variables this uses m Bernoulli parameters rather than 2ᵐ − 1 arbitrary joint probabilities. It is an assumption about the approximation, not necessarily the generative model.

[FIGURE: meanfield.png]

*Figure 11. Mean field removes posterior dependencies; structured inference can preserve some of them.*

Holding other factors fixed, define fi(zi) = E_q−i[log p(x,z)]. The relevant ELBO is the expectation of fi plus the entropy of qi. Its optimal coordinate is:

**qi*(zi) ∝ exp(E_q−i[log p(x,z)])**  (4)

Sequential exact coordinate updates cannot decrease the ELBO under appropriate regularity conditions. But the joint optimization may have multiple stationary points. Parallel updates may oscillate; damping can help without universally ensuring monotonicity. Structured variational inference retains dependencies inside groups rather than factorizing every variable [7].

### 8.2 Conditional independence is not the same as independent computation

A mean-field approximation permits the factors to be represented independently, but finding their optimal parameters can still require iterative interaction. Each factor update depends on expectations under all other relevant factors. This explains why the algorithm resembles recurrent computation rather than a collection of unrelated predictions. Conjugate exponential-family models make many updates analytical; a nonconjugate neural likelihood may require Monte Carlo estimates or further bounds. Stochastic variational inference uses noisy natural-gradient or related updates to scale suitable models to minibatches [36].

Structured approximations keep selected dependencies. A block containing b binary variables can require up to 2ᵇ−1 probability parameters, but still avoids the 2ᵐ−1 parameters of an unrestricted m-variable joint. The block structure should be chosen according to which interactions are essential for posterior queries, not simply according to which implementation is easiest.

## 9. Binary latent variables and explaining away

### 9.1 Binary fixed-point equations and measured results

Let hi ∈ {0,1}, independent prior probabilities sigmoid(bi), and x | h ~ N(Wh, Σ). Write B = Σ⁻¹ and ri = q(hi=1). The mean-field expected reconstruction error is

E_q[(x−Wh)ᵀB(x−Wh)] = (x−Wr)ᵀB(x−Wr) + Σi ri(1−ri) wiᵀBwi.

The ELBO also includes the expected Bernoulli log prior Σi[ri bi − log(1+exp(bi))] and Bernoulli entropy −Σi[ri log ri + (1−ri) log(1−ri)]. Differentiating yields

ri = sigmoid(bi + wiᵀBx − ½wiᵀBwi − Σj≠i wiᵀBwj rj).

The last term expresses competition. Two similar dictionary atoms inhibit one another when both try to explain the same evidence. With G = WᵀBW and a = b + WᵀBx − ½diag(G), the update is r = sigmoid(a − G_off r). This resembles recurrent neural computation with lateral interactions.

Consider two independent Bernoulli(0.5) variables and x = h1 + h2 + ε, where ε ~ N(0, 0.2²). Observe x = 1. Exact enumeration gives about 49.99981% each to states (1,0) and (0,1); each of the remaining states has probability 0.0001863%. Both marginals are 50%, but the two causes are almost mutually exclusive.

```python
from scipy.special import expit

def mean_field(x, W, b, sigma, initial, sweeps=100):
    r = initial.copy()
    G = W.T @ W / sigma**2
    a = b + W.T @ x / sigma**2 - .5*np.diag(G)
    np.fill_diagonal(G, 0)
    for _ in range(sweeps):
        for i in range(len(r)):
            r[i] = expit(a[i] - G[i] @ r)
    return r
```

Start at (0.9,0.1) and the algorithm assigns feature 1 marginal probability 99.99963%. Start at (0.1,0.9) and feature 2 gets the same certainty. Start exactly at (0.5,0.5) and the implementation stays symmetric, putting 25% on each joint state. The two mode-selecting approximations have reverse KL 0.69314 nats; the symmetric solution has 5.55686 nats. Better ELBO, worse marginal certainty. The optimization objective is doing precisely what it is designed to do.

[FIGURE: explaining_away.png]

*Figure 12. Original exact and approximate joint probabilities for two competing causes.*

### 9.2 Exact enumeration as a debugging oracle

In the two-variable example, unnormalized log joint weights are log p(h) − (1−h₁−h₂)²/(2σ²) − log(σ√(2π)). The two good states have zero residual; the two bad states have residual magnitude one. Their relative likelihood is exp(−12.5). Normalization yields the four exact probabilities without approximation. The posterior covariance between h₁ and h₂ is approximately −0.249998, while every independent Bernoulli approximation has covariance exactly zero.

The exact posterior entropy is close to log 2, because two mutually exclusive explanations remain plausible. The near-deterministic solutions remove this uncertainty. The symmetric mean-field solution preserves individual expectations but incorrectly treats the joint events as independent. This is a concrete illustration of why marginal accuracy and joint accuracy must be evaluated separately.

A practical implementation can track the ELBO after each sequential update, repeat from diverse initializations, and compare the final q values. Restarting may find a better local optimum but cannot repair the independence restriction. A two-variable structured factor can represent the exact four-state distribution. For larger models, preserving selected pairs or groups may provide a computational compromise.

## 10. Calculus of variations

### 10.1 Functional optimization and maximum entropy

A function maps numbers to numbers. A functional maps a function to a number, for example J[f] = ∫ f(x)² dx. For an integral functional ∫g(f(x),x)dx without derivatives of f, the functional derivative is ∂g/∂f evaluated pointwise. More general integrands require Euler-Lagrange equations.

For one mean-field factor, maximize ∫qi fi − ∫qi log qi subject to ∫qi=1. Introduce multiplier λ. The functional derivative is fi − log qi − 1 + λ. Setting it to zero gives qi ∝ exp(fi), recovering the coordinate update. The new factor still needs normalization, which is easy in certain conjugate models but not generally.

Another elegant application is maximum entropy. Fix the mean μ and variance σ² of a continuous real-valued variable. Maximizing −∫p log p subject to these moments and normalization yields log p(x) = constant + λ1 x + λ2(x−μ)². Normalization and the constraints identify the Gaussian N(μ,σ²) [8]. This does not mean a Gaussian is appropriate for every posterior. Differential entropy with fixed variance can be arbitrarily negative, for example using two increasingly narrow components with appropriate separation.

### 10.2 Functional derivative as a limiting perturbation

Write q_ε(z)=q(z)+εv(z), with ∫v(z)dz=0 so that normalization is preserved to first order. For admissible perturbations, the derivative of J[q_ε] at ε=0 equals ∫v(z)δJ/δq(z) dz. At an interior constrained optimum, this must vanish for all admissible v; equivalently the unconstrained functional derivative is constant across the support. Introducing a multiplier enforces that constraint. This argument requires suitable regularity and positivity; boundary optima need separate treatment.

For the coordinate update, the entropy term is strictly concave in the factor on its support, and the expected log joint is linear in the factor. Consequently the normalized exponential of the expected log joint is the coordinate optimum whenever its normalizer is finite and the objective is well-defined. This local concavity does not make the full product-family optimization jointly concave.

## 11. Continuous latent variables and uncertainty

### 11.1 Exact Gaussian posterior and the variance experiment

Take a linear-Gaussian model z ~ N(0,I), x = wᵀz + ε, ε ~ N(0,σ²). Its posterior covariance is Σ = (I + wwᵀ/σ²)⁻¹ and mean μ = Σwx/σ². For two coordinates the mean-field factor is Gaussian, with vi = 1/(1 + wi²/σ²) and mi = vi wi(x − Σj≠i wj mj)/σ². The Gaussian form arises directly from the quadratic log joint.

Now consider any Gaussian target p = N(μ,Σ) and independent Gaussian approximation q = N(m,D). Let P = Σ⁻¹ and d be the dimension.

KL(q || p) = ½[tr(PD) + (m−μ)ᵀP(m−μ) − d + log(det Σ / det D)].

Optimizing the mean gives m = μ. Differentiating with respect to diagonal variance vi gives ½(Pii − 1/vi) = 0. Thus vi = 1/Pii, not Σii.  (5)

For a two-dimensional target with unit marginal variances and correlation ρ, the optimal independent reverse-KL variance is 1−ρ². At ρ = 0.99, it is 0.0199 rather than 1. The underestimate is 98.01%, despite the exact mean. The approximate central 95% marginal interval is [−0.2765, 0.2765], which contains only about 21.8% of the true marginal probability.

[FIGURE: gaussian.png]

*Figure 13. Original analytical posterior contour comparison at correlation 0.99.*

[FIGURE: variance.png]

*Figure 14. The optimal mean-field variance as a function of correlation.*

Forward KL over the diagonal Gaussian family instead matches the true marginal means and variances. Neither diagonal approximation captures correlations. A full-covariance Gaussian can exactly represent this particular target. That is why we must diagnose the family and objective separately.

### 11.2 Conditional variance, marginal variance and the geometry of error

For a multivariate Gaussian, 1/Pᵢᵢ equals the variance of zᵢ conditional on all remaining coordinates. Mean field retains this conditional scale while eliminating dependence. The true marginal variance also includes variability of the conditional mean as the other coordinates change. The law of total variance gives Var(zᵢ) = E[Var(zᵢ|z₋ᵢ)] + Var(E[zᵢ|z₋ᵢ]). The second term is precisely the kind of uncertainty that is lost when the coordinate interactions disappear.

The ρ=0.99 Gaussian has covariance eigenvalues 1.99 and 0.01, corresponding to the directions (1,1) and (1,−1). The mean-field approximation instead uses equal eigenvalues 0.0199. It is not merely a smaller version of the true ellipse; it changes its shape. For the sum z₁+z₂, the exact variance is 3.98 while the independent approximation gives 0.0398. For the difference z₁−z₂, the exact variance is 0.02 while the independent approximation also gives 0.0398. Thus it underestimates uncertainty in one direction and overestimates it in another. The marginal 98.01% result must not be generalized to every possible posterior functional.

### 11.3 A direct computational reference

```python
import numpy as np
from scipy.stats import norm
rho = 0.99
cov = np.array([[1., rho], [rho, 1.]])
precision = np.linalg.inv(cov)
var_q = 1 / np.diag(precision)
half_width = norm.ppf(.975) * np.sqrt(var_q[0])
true_mass = 2 * norm.cdf(half_width) - 1
print(var_q, true_mass)
```

The expression for the true mass uses the fact that the exact marginal has mean zero and standard deviation one. It is an analytical posterior-mass calculation, not an empirical frequentist coverage study. A full-covariance Gaussian q with a Cholesky factor L, D=LLᵀ, can represent the exact target. In larger models, low-rank-plus-diagonal approximations can retain selected directions of dependence without storing a dense covariance.

## 12. Interactions between inference and learning

### 12.1 Joint optimization of the model and guide

Jointly optimizing θ and q changes the situation. A generative model may adapt to produce posteriors easier for a restricted inference family to represent. A small final variational gap only establishes that q approximates the posterior of the learned model; it does not establish that this model maximizes the exact marginal likelihood over all θ. Model misspecification, approximation error and optimization error can interact.

### 12.2 A useful decomposition for model selection

At fixed θ the optimized variational objective is log pθ(x) minus the smallest reverse KL achievable within the family. The optimizer therefore trades data likelihood against posterior approximability. Two equally expressive generative models may behave differently under the same inference restriction. A model that induces a posterior easily represented by q can achieve a better bound even if its exact likelihood is worse. When comparing architectures, use a common evaluation method for held-out likelihood when feasible, and separately report posterior fidelity for tractable cases. Increasing the number of importance samples for evaluation may reduce some bound bias, but large weight variance can make the estimate unstable [9,17,18].

## 13. Amortized inference and its approximation gaps

### 13.1 Shared inference and the two gaps

Suppose a million images each require a hundred inference iterations. Instead of repeating that optimization independently, learn a shared function fφ(x) predicting the best approximate posterior parameters. The upfront training cost is amortized across observations.

[FIGURE: amortized.png]

*Figure 15. Per-observation optimization versus shared neural inference.*

For a fixed model, let q* be the best approximation in the chosen family. The total gap is

log p(x) − ELBO(qφ) = [log p(x) − ELBO(q*)] + [ELBO(q*) − ELBO(qφ)].  (6)

The first term is the approximation gap; the second is the amortization gap [9, 10, 38]. More expressive distributions address the first. Better encoders or local refinement address the second.

In the original lab, an exact posterior probability sigmoid(4x) was approximated by clipped linear regression fitted on 4,000 synthetic supervised targets. On 501 uniformly spaced evaluation points from −3 to 3, the mean reverse KL was 0.04833 nats. The analytical reference has zero KL. This is a deliberately restricted supervised illustration, not an ELBO-trained encoder or a benchmark of iterative refinement.

[FIGURE: amortization.png]

*Figure 16. Original comparison of a restricted inference mapping and the exact posterior.*

### 13.2 When does amortization pay off?

Suppose a local solver costs C_local per observation, an encoder costs C_enc per observation, and training the encoder costs C_train. Under a simple constant-cost model, amortization breaks even after N > C_train/(C_local−C_enc), assuming C_local>C_enc and comparable quality. This expression is illustrative, not a measured speedup. Hardware utilization, batch size, simulator cost, distribution shifts and required refinement all affect the actual break-even point.

For a fixed model and variational family, the approximation gap is irreducible within that family. The amortization gap is the difference between the best local solution and the shared inference network's solution. If the local solver used to estimate q* has not converged globally, the measured gap is only a proxy. In our supervised binary example, the exact sigmoid function is known, so no local optimization is needed for the reference. Replacing the linear predictor by that known function is an oracle comparison, not an experimentally demonstrated refinement algorithm.

## 14. Wake-sleep, LISTA and sparse autoencoders

### 14.1 Recognition networks and algorithm unrolling

The wake-sleep algorithm trains two networks [11, 12]. During wake, infer z from real x using qφ and update the generative model to increase E_q log pθ(x,z). During sleep, generate z and x from pθ, then train qφ to recover the generated latent variables. The sleep objective minimizes expected forward KL from the model posterior to qφ, averaged over model-generated observations. Early model samples may be unrealistic, limiting the usefulness of that training. Analogies to biological dreaming remain speculative.

Predictive sparse decomposition trains a shallow encoder to predict sparse codes. A deeper recurrent encoder can represent competition between features. Learned ISTA (LISTA) unrolls the mathematical update h_new = Sτ(Ax + Bh), with A initially ηWᵀ and B initially I−ηWᵀW, into trainable layers [13].

[FIGURE: lista.png]

*Figure 17. Algorithm unrolling replaces fixed optimization steps with trainable refinement stages.*

```python
import torch
from torch import nn

class LISTA(nn.Module):
    def __init__(self, W, steps=8):
        super().__init__()
        eta = 1 / torch.linalg.matrix_norm(W, ord=2)**2
        self.A = nn.Parameter(eta * W.T)
        self.B = nn.Parameter(torch.eye(W.shape[1], device=W.device,
                                      dtype=W.dtype) - eta*W.T@W)
        self.raw_tau = nn.Parameter(W.new_tensor(-3.))
        self.steps = steps

    def forward(self, x):
        h = x.new_zeros(x.shape[0], self.B.shape[0])
        tau = torch.nn.functional.softplus(self.raw_tau)
        for _ in range(self.steps):
            u = x @ self.A.T + h @ self.B.T
            h = u.sign() * torch.relu(u.abs()-tau)
        return h
```

Train against reference sparse codes or directly optimize reconstruction plus sparsity. These objectives differ, and learned updates do not automatically preserve ISTA convergence guarantees. This optional architecture example was not benchmarked in the original lab.

Modern sparse autoencoders for interpreting language-model activations similarly infer sparse feature combinations and reconstruct dense vectors. Top-k, L1 and threshold-based architectures use different sparsity mechanisms. A learned dictionary may contain a useful feature while its amortized encoder fails to recover it under compositional shifts. Recent work investigates this distinction by comparing encoders to iterative sparse inference [14].

### 14.2 Sparse inference as a reusable computational module

A learned sparse encoder typically receives a vector and predicts a code in one pass or several unrolled steps. A reference solver instead searches for a code specific to the input under a fixed dictionary. To compare them fairly, freeze the same dictionary, evaluate the same objective and hold the test data constant. If a code is inaccurate, inspect whether the dictionary lacks the relevant features or whether the inference network failed to find them. This distinction is especially important when interpreting pretrained language models [14].

The recurrent form of LISTA is useful because it exposes the residual correction explicitly. A learned step can compensate for slow directions of a conventional optimizer, but an unconstrained learned matrix B need not be a contraction. Increasing the number of steps beyond training depth can therefore hurt performance. Evaluate the learned solver at its trained depth, inspect objective trajectories and compare with a converged reference. For an engineer, unrolling is a design choice between fixed mathematical structure and learned adaptation, not a guarantee of faster or more accurate inference.

## 15. Variational autoencoders

### 15.1 ELBO and reparameterization

A VAE defines pθ(x,z) = p(z)pθ(x|z). The encoder predicts qφ(z|x) and the decoder predicts the observation distribution. Its objective is [15,16]:

ELBO = E_q[log pθ(x|z)] − KL(qφ(z|x) || p(z)).  (7)

For diagonal Gaussian q and standard Gaussian prior, KL = ½Σj(μj² + σj² − 1 − log σj²). Use log variance ℓ to ensure positive scales, then sample z = μ + exp(ℓ/2) ⊙ ε with ε ~ N(0,I). This reparameterization makes stochastic latent sampling differentiable with respect to encoder parameters.

[FIGURE: vae.png]

*Figure 18. The encoder predicts a distribution, reparameterization samples a latent, and the decoder defines an observation likelihood.*

```python
import torch
from torch import nn
import torch.nn.functional as F

class VAE(nn.Module):
    def __init__(self, dim=784, hidden=256, latent=16):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU())
        self.mu = nn.Linear(hidden, latent)
        self.logvar = nn.Linear(hidden, latent)
        self.dec = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(),
                                 nn.Linear(hidden, dim))

    def forward(self, x):
        h = self.enc(x)
        mu, lv = self.mu(h), self.logvar(h)
        z = mu + (.5*lv).exp()*torch.randn_like(mu)
        return self.dec(z), mu, lv

def vae_loss(x, logits, mu, lv):
    recon = F.binary_cross_entropy_with_logits(
        logits, x, reduction='none').sum(-1)
    kl = .5*(mu.square()+lv.exp()-1-lv).sum(-1)
    return (recon+kl).mean()
```

For the Bernoulli likelihood in this example, use binary observations (for example dynamic binarization of normalized grayscale images). A Gaussian likelihood instead leads to a variance-scaled squared-error term. This optional VAE example is not a measured benchmark.

Posterior collapse occurs when q(z|x) approaches the prior and the latent carries little observation-specific information. An expressive autoregressive decoder may bypass latent information using previous tokens. Optimization dynamics can also cause collapse. KL warmup, free bits, architectural changes and improved inference are possible interventions, not guarantees.

The average KL to the prior decomposes into mutual information I_q(X;Z) plus KL(q(z)||p(z)), where q(z) is the aggregate posterior. This explains why KL regularization can penalize both prior mismatch and observation-specific information.

### 15.2 The decoder likelihood determines the reconstruction loss

For binary observations, the decoder produces logits l and pθ(x|z)=∏ᵢ Bernoulli(xᵢ; sigmoid(lᵢ)). Taking the negative logarithm yields the summed binary cross-entropy. For real observations with fixed Gaussian noise variance σ², the negative log likelihood is ||x−fθ(z)||²/(2σ²) plus a constant. If σ² is learned, the Gaussian log-normalization term must remain in the objective. Arbitrarily changing the scaling of the reconstruction term changes its relative weight against KL and may change the implied probabilistic model.

### 15.3 A follow-along training step

```python
import torch
from torch import nn
# Use the VAE and vae_loss definitions above.
model = VAE()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
# Educational synthetic binary batch; replace with normalized,
# dynamically binarized images for a real MNIST experiment.
x = torch.bernoulli(torch.rand(32, 784))
logits, mu, lv = model(x)
loss = vae_loss(x, logits, mu, lv)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

A single optimization step illustrates the mechanics; it does not establish a useful generative model. A meaningful evaluation would split the data before training, report held-out reconstruction likelihood and KL, inspect latent usage and compare generated samples from the prior. The companion lab's measured results do not include VAE training.

## 16. Expressive posteriors and stochastic objectives

### 16.1 IWAE, black-box inference and flows

Importance-weighted autoencoders draw K latent samples with weights wk = pθ(x,zk)/qφ(zk|x). The objective E[log((Σk wk)/K)] is the ordinary ELBO at K=1 and is nondecreasing in K under appropriate assumptions [17]. But tighter bounds can worsen inference-network gradient signal-to-noise [18].

Black-box variational inference uses Monte Carlo score-function gradients E_q[(log p−log q)∇φ log q] under appropriate regularity conditions [19]. It supports discrete latent variables but can have high variance. Reparameterized gradients exploit differentiable noise transformations. ADVI automatically transforms constrained parameters and optimizes an approximate posterior in unconstrained coordinates [20].

Gumbel-Softmax relaxes categorical sampling using yi = softmax((ai+gi)/τ), with independent gi = −log(−log ui), ui uniform [21]. Small temperature approaches one-hot samples, but the relaxed objective and straight-through gradients need not equal exact discrete gradients.

Normalizing flows transform z0 through invertible maps fk. The final log density is log q0(z0) − Σk log|det Jfk|. They can express dependencies beyond diagonal Gaussian encoders, but add computational cost and may still suffer from optimization or mode-coverage failures [22].

[FIGURE: flow.png]

*Figure 19. An invertible transformation changes both samples and their density.*

Semi-amortized inference initializes variational parameters using a network and refines them by local ELBO optimization [23,24]. A fast initial prediction can therefore be improved using extra computation. This is conceptually related to iterative prediction but does not imply that ordinary LLM reasoning is variational inference.

### 16.2 Importance weights and numerical stability

To implement the K-sample bound, calculate log weights lₖ=log pθ(x,zₖ)−log qφ(zₖ|x). Then compute logsumexp(l)−log K. Exponentiating directly may overflow. More samples can tighten the expected bound, but the sample estimate remains stochastic. Individual realizations need not improve monotonically, and poor posterior overlap can concentrate nearly all weight on one draw. An effective sample size diagnostic (Σw)²/Σw² is useful for detecting concentration, although it is not proof that unvisited modes are absent.

### 16.3 Deriving a simple affine flow

Start with ε ~ N(0,I), and let z=m+Lε, with L invertible. The density is log q(z)=log N(L⁻¹(z−m);0,I)−log|det L|. For triangular L with positive diagonal, log|det L|=Σᵢ log Lᵢᵢ. This already constructs a full-covariance Gaussian. Stacking nonlinear invertible transformations allows more flexible densities, but their Jacobians, invertibility and numerical conditioning matter [22]. A learned flow can improve the variational family while leaving the amortization gap intact.

## 17. Simulation-based inference and diffusion posteriors

### 17.1 Learning to invert a simulator

A scientist may have a simulator that generates x from θ without supplying a tractable likelihood. Sample θ from a prior, simulate x, and train qφ(θ|x) by minimizing expected negative log conditional density. At the population optimum, this minimizes expected forward KL to the simulator-defined posterior. This resembles wake-sleep but can use powerful conditional density estimators.

[FIGURE: sbi.png]

*Figure 20. Neural posterior estimation trains on known parameters and simulated observations, then applies the learned estimator to new observations.*

Conditional diffusion models can learn scores of noisy parameter posteriors ∇θt log pt(θt|x), then sample through reverse dynamics. They offer expressive alternatives to Gaussian or flow-based inference, with different sampling and density-evaluation costs. Simulator misspecification, simulation budget, and calibration remain major challenges [25,26].

### 17.2 Likelihood-free inference and validation

Neural posterior estimation minimizes expected negative log density on simulated pairs. Neural likelihood estimation instead learns q(x|θ), which can be combined with the prior and a separate sampler. Neural ratio estimation learns a density ratio through classification and can also support posterior inference. Each method pays for different computations at training and inference time. Conditional posterior estimation is attractive when many observations will be analyzed under the same simulator, but it requires the learned conditional to generalize across relevant observations.

An important failure mode arises when the real observation lies outside the simulator's plausible outputs. Even a well-trained network may produce a narrow posterior because it has learned a misspecified model. Check simulator adequacy using prior and posterior predictive simulations, assess coverage on held-out simulations, and investigate sensitivity to priors and model assumptions. A more expressive posterior estimator cannot correct a fundamentally incorrect forward simulator without additional modeling assumptions.

## 18. Research developments through 2026

### 18.1 Selected directions in the literature

The following selected work extends the classical ideas. These are research directions discussed in the literature, not benchmarks reproduced by our lab.

**Structured amortized inference.** Amortized Structural Variational Inference (AISTATS 2026) explores preserving structural dependencies while reusing inference computations [27]. Related work on structured stochastic inference for Gaussian-process latent-variable models investigates dependencies between latent and inducing variables [33].

**Generalized Bayesian posterior estimation.** ICML 2026 work explores amortized neural posterior estimation for generalized Bayes, where a temperature can control the contribution of likelihood or loss [28]. A shared conditional estimator can learn across observations and inference settings.

**Predictive variational inference.** ICML 2026 work asks whether optimizing the posterior approximation for predictive performance can be preferable under model misspecification [29]. Predictive usefulness does not necessarily imply faithful Bayesian posterior approximation.

**Variational predictive resampling.** A 2026 preprint explores combining variational prediction with predictive resampling to improve posterior representations [30]. This is relevant to underrepresented uncertainty, but claims depend on the method's assumptions and empirical setting.

**Sparse representation inference.** Stop Probing, Start Coding (UAI 2026) studies compositional generalization failures of probes and sparse autoencoders and investigates iterative inference as an alternative [14]. The distinction between dictionary quality and encoder quality is central.

**Simulation efficiency.** Double-flow neural posterior estimation research investigates learning summaries and conditional flows for agent-based simulation [31]. Amortization is only beneficial when the upfront simulation and training investment is justified by accuracy and reuse.

**Reliable black-box inference.** Research on reliability frameworks examines stochastic optimization and approximation diagnostics [32]. Convergence of an objective cannot by itself establish posterior correctness or model adequacy.

### 18.2 What the verified 2026 studies contribute

Four of the conference papers were rechecked against their official proceedings for this revision. Fan et al. (AISTATS 2026) encode local graph neighborhoods into a shared inference architecture; their reported simulations and real-data experiments compare posterior fidelity, predictive accuracy and cost with mean-field and structured alternatives [27]. The relevant distinction is that changing the neural architecture can retain more structural information without reoptimizing every input independently.

Sun, Nicholls and Lee (ICML 2026) study the tempered posterior pβ(θ|x) proportional to π(θ)p(x|θ)^β. Their two training routes use either modified simulation pairs or self-normalized importance weights, with competitive two-sample comparisons on four SBI benchmarks including Lorenz–96 [28]. This is a specific power-posterior family, not an arbitrary generalized Bayesian loss. The upfront training and required weight variance conditions remain part of the trade-off.

Lai, Linero and Yao (ICML 2026) deliberately optimize predictive distributions using scoring rules rather than insisting on recovery of the Bayesian posterior. Their interpretation involves an implicit hierarchical expansion, and the resulting distribution generally is not intended to approximate the ordinary posterior [29]. This is particularly relevant to model misspecification: exact inference and useful predictive inference are distinct objectives.

Barin-Pacela and colleagues (UAI 2026) analyze concept recovery under superposition. Their study attributes substantial compositional-shift failures to amortized encoders, motivating iterative inference rather than simply training larger probes or collecting more examples [14]. The results concern the studied models and shifts; they should not be treated as a universal indictment of sparse autoencoders.

Together these studies suggest four practical axes of investigation: posterior structure, inference reuse, predictive objectives and robustness to unfamiliar inputs. They are complementary rather than interchangeable improvements. The original companion experiments isolate simplified versions of these issues without reproducing the reported conference benchmarks.

## 19. Software and practical applications

### 19.1 Probabilistic programming and generative AI

**Pyro and NumPyro.** Probabilistic programming separates the model from the guide and supports stochastic variational inference. Automatic guides provide diagonal and richer posterior approximations. NumPyro uses JAX; Pyro uses PyTorch [42,43].

**Stan and PyMC.** These frameworks support variational methods and sampling-based inference. Where uncertainty matters, compare variational results with carefully diagnosed reference sampling, rather than treating a fast answer as exact [44,46].

**Stable Diffusion and Diffusers.** Latent diffusion uses learned image encoders and decoders to move generation into a compressed latent space. AutoencoderKL exposes a latent distribution. Production objectives may include perceptual and adversarial losses alongside KL penalties; they are not identical to the toy Bernoulli VAE [37,45].

**Robotics and world models.** A robot sees partial observations. A learned filtering network estimates q(z_t | x≤t,a<t), while a transition model predicts future states. Dreamer uses latent dynamics and imagined trajectories for control [34]. Reconstruction accuracy alone does not guarantee a useful state representation.

**Scientific AI.** The sbi Python package provides tools for simulation-based inference [47]. Posterior estimation can amortize scientific inference across observations, but simulator fidelity and calibration remain essential.

**Language-model reasoning.** Sampling and search can approximate marginalization over possible reasoning trajectories if an explicit probabilistic formulation is defined. Ordinary transformer activations or majority voting over generated answers do not automatically constitute Bayesian or variational inference.

### 19.2 From research prototype to production inference service

A useful software architecture separates the probabilistic model, the approximate inference method and the evaluation pipeline. The model exposes a log joint or simulator. The inference module exposes sample, log probability where available, and posterior summaries. The evaluation module compares predictions with reference solutions and records latency and uncertainty diagnostics. This separation makes it possible to replace mean-field guides with richer distributions without rewriting the application.

For an inference service, version the generative model and guide together. Monitor input shifts and maintain a fallback path for difficult observations, such as local refinement or a carefully diagnosed sampling method. Record the approximation family and inference budget alongside each result. Do not silently mix uncertainty estimates from incompatible model versions. These are engineering recommendations, not claims about the internal deployment architecture of any named product.

## 20. Evaluation, limitations and open problems

### 20.1 Metrics beyond the training loss

Evaluate more than the training loss. Compare held-out likelihood when feasible and remember that differently tight ELBOs are not directly equivalent. Test posterior uncertainty and correlations against analytical or carefully diagnosed MCMC references. Use simulation-based calibration to assess coverage across repeated simulated parameter-observation pairs [35]. Perform posterior predictive checks to determine whether generated observations reproduce relevant data properties. Test distribution shifts and measure total compute, including amortized training or simulation cost.

For sparse coding, evaluate support recovery separately from reconstruction. For learned inference, compare against a locally optimized approximation within the same family to isolate amortization error. For VAEs, examine latent information and posterior collapse rather than reconstruction alone. MCMC is not infallible: poor mixing can also miss modes.

### 20.2 A validation protocol for engineers

Begin with an analytically tractable case and test normalization, moments and the objective identity. Next compare a restricted and richer family at identical model parameters. This isolates approximation capacity. Then compare amortized and local optimization within the same family. This isolates the shared inference function. Finally repeat on shifted observations, measure computational cost and inspect posterior predictive behavior. For real systems, also check whether the probabilistic model's assumptions fit the data.

Use proper scoring rules such as negative log predictive density or Brier score when the outcomes are observable. For continuous parameters, inspect marginal interval coverage and joint dependence, not only posterior means. For simulation-based calibration, draw θ from the prior, simulate x, run inference and compute the rank of the generating θ among posterior draws. Uniform ranks are expected under appropriate exact-posterior sampling assumptions [35]. Correlated samples, ties and finite simulation budgets require care. A calibration failure may indicate approximation error, a coding mistake or a mismatch in the simulation protocol. Successful simulation-based calibration validates behavior under the simulator, not necessarily under real-world distribution shift.

### 20.3 Threats to validity and open questions

The experiments use small controlled models with known answers, making causal interpretation of the mathematical assumptions easier but limiting external validity. The Gaussian result generalizes analytically to Gaussian targets with diagonal reverse-KL approximations; it does not establish a 98% uncertainty error in real AI systems. The binary experiment demonstrates a particular initialization-sensitive optimization problem, not universal failure of coordinate ascent. EM and ISTA use a single seeded sequence and should be repeated across multiple problem instances for statistical comparisons. The amortization experiment is supervised and uses a known analytical reference; it does not establish neural-network performance. Future experiments could add a trained VAE, a full-covariance variational guide and an equal-compute MCMC baseline, and could measure calibration across repeated datasets. These remain proposed work.

## 21. Experimental methodology and reproducibility

### 21.1 Running the companion laboratory

[Insert public GitHub companion-lab URL here before publishing.]

The included Python repository runs five CPU experiments using NumPy, SciPy and Matplotlib. No external dataset or pretrained weights are needed. It includes measured results, unit tests and original plots.

```bash
cd approximate-inference-lab
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python lab.py
python -m unittest -v
```

Experiment 1: vary Gaussian correlation and compare exact and mean-field marginal variance. Experiment 2: change binary observation noise and initialization; compare joint mass, marginal uncertainty and KL. Experiment 3: vary mixture overlap and EM initialization. Experiment 4: vary sparsity regularization and inspect reconstruction versus support recovery. Experiment 5: replace clipped linear regression with a sigmoid or neural inference function. These extensions are exercises, not completed benchmark results.

The experiments are small synthetic demonstrations. The Gaussian result is analytical; the learned-inference example is supervised, not a VAE. Optional LISTA, VAE and production frameworks are not benchmarked here. The original tests check exact posterior normalization, Gaussian variance, EM likelihood, ISTA descent and mean-field behavior. Results should not be generalized to production systems without further evaluation.

### 21.2 Experimental methodology and reproducibility record

All numerical results come from the included `lab.py` and `results.json`. The shared NumPy random generator uses seed 42. The Gaussian and binary experiments are analytical or deterministic. The EM experiment uses fixed counts of 700 and 300 observations, rather than drawing the component counts randomly. It runs 50 E/M iterations, recording log likelihood before each M-step. The ISTA dictionary has 16 rows and 32 unit-norm columns; the generating support is indices 1, 9 and 21 with amplitudes 2, −1.5 and 1, and additive Gaussian noise has standard deviation 0.03. The L1 coefficient is 0.12 and 300 proximal iterations are used. The first recorded objective is after the first update, not the zero-code objective. The amortized example fits least squares to 4,000 normally distributed inputs with exact sigmoid(4x) targets and evaluates KL on 501 equally spaced grid points. The sigmoid reference is an oracle and not a measured learned refinement.

### 21.3 Results summary and interpretation

**Gaussian approximation.** Exact mean zero; exact marginal variance 1; optimal independent variance 0.0199; reverse KL 1.95852 nats. The discrepancy is structural, not caused by optimization failure.

**Binary inference.** Exact log evidence −0.002644 nats as a log density; the two asymmetric initializations yield ELBO −0.695788 and KL 0.693143. The symmetric solution yields ELBO −5.559501 and KL 5.556857. This provides a direct check of the ELBO identity.

**EM.** Fitted means −2.022575 and 3.014135; standard deviations 0.693079 and 1.069424. Recorded likelihood rises to −1784.7314 from −2887.0147. These are training likelihood values, not held-out results.

**ISTA.** Recorded objective falls to 0.489054 from 1.021817. Six inferred coefficients exceed 10⁻⁶, compared with three generating nonzeros. This is not a claim about exact recovery precision or recall, which the saved output does not report.

**Restricted amortization.** Fitted intercept 0.500792 and slope 0.365585; mean reverse KL 0.048331 nats on the evaluation grid. The exact posterior reference has zero KL by definition. The five unit tests exercise key mathematical invariants; they do not establish the correctness of every optional example or production system.

## Conclusion

The most interesting thing about approximate inference is not that it makes difficult calculations cheaper. It forces us to decide which information is worth preserving.

A point estimate may answer a practical question without representing uncertainty. Mean field may make an otherwise expensive posterior manageable while eliminating crucial relationships. Amortized inference may predict a useful solution without repeating optimization, but its learned mapping can fail on unfamiliar observations.

Our experiments make these trade-offs concrete. A mathematically optimal approximation recovered the correct mean yet discarded 98.01% of marginal variance. Two initializations gave almost certain opposite explanations. Sparse inference reduced its objective without recovering the exact generating code.

These are not arguments against approximation. They are arguments for understanding it.

When building a machine learning system, ask not only whether the algorithm produces an answer, but what information it has discarded to produce that answer. That is the difference between an efficient calculation and a reliable inference system.

## References

[1] Goodfellow, Bengio & Courville (2016). [Deep Learning: Approximate Inference](https://www.deeplearningbook.org/contents/inference.html).

[2] Blei, Kucukelbir & McAuliffe (2017). [Variational Inference: A Review for Statisticians](https://arxiv.org/abs/1601.00670).

[3] Dempster, Laird & Rubin (1977). [Maximum Likelihood from Incomplete Data via the EM Algorithm](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x).

[4] Neal & Hinton (1998). [A View of the EM Algorithm](https://doi.org/10.1007/978-94-011-5014-9_12).

[5] Olshausen & Field (1996). [Emergence of Simple-Cell Receptive Field Properties by Learning a Sparse Code for Natural Images](https://doi.org/10.1038/381607a0).

[6] Beck & Teboulle (2009). [A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse Problems](https://doi.org/10.1137/080716542).

[7] Saul & Jordan (1996). [Exploiting Tractable Substructures in Intractable Networks](https://scholar.google.com/scholar?q=Exploiting+Tractable+Substructures+in+Intractable+Networks).

[8] Cover & Thomas (2006). [Elements of Information Theory](https://doi.org/10.1002/047174882X).

[9] Cremer, Li & Duvenaud (2018). [Inference Suboptimality in Variational Autoencoders](https://proceedings.mlr.press/v80/cremer18a.html).

[10] Margossian & Blei (2024). [Amortized Variational Inference: When and Why?](https://proceedings.mlr.press/v244/margossian24a.html).

[11] Hinton et al. (1995). [The Wake-Sleep Algorithm for Unsupervised Neural Networks](https://pubmed.ncbi.nlm.nih.gov/7761831/).

[12] Bornschein & Bengio (2015). [Reweighted Wake-Sleep](https://arxiv.org/abs/1406.2751).

[13] Gregor & LeCun (2010). [Learning Fast Approximations of Sparse Coding](https://scholar.google.com/scholar?q=Gregor+LeCun+Learning+Fast+Approximations+of+Sparse+Coding+2010).

[14] Barin-Pacela, V., Joshi, S., Camacho, I., Lacoste-Julien, S., & Klindt, D. (2026). UAI, PMLR 337, 364–412. [Stop Probing, Start Coding: Why Linear Probes and Sparse Autoencoders Fail at Compositional Generalization](https://proceedings.mlr.press/v337/barin-pacela26a.html).

[15] Kingma & Welling (2014). [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114).

[16] Rezende, Mohamed & Wierstra (2014). [Stochastic Backpropagation and Approximate Inference in Deep Generative Models](https://proceedings.mlr.press/v32/rezende14.html).

[17] Burda, Grosse & Salakhutdinov (2016). [Importance Weighted Autoencoders](https://arxiv.org/abs/1509.00519).

[18] Rainforth et al. (2018). [Tighter Variational Bounds Are Not Necessarily Better](https://proceedings.mlr.press/v80/rainforth18b.html).

[19] Ranganath, Gerrish & Blei (2014). [Black Box Variational Inference](https://proceedings.mlr.press/v33/ranganath14.html).

[20] Kucukelbir et al. (2017). [Automatic Differentiation Variational Inference](https://www.jmlr.org/papers/v18/16-107.html).

[21] Jang, Gu & Poole (2017). [Categorical Reparameterization with Gumbel-Softmax](https://arxiv.org/abs/1611.01144).

[22] Rezende & Mohamed (2015). [Variational Inference with Normalizing Flows](https://proceedings.mlr.press/v37/rezende15.html).

[23] Marino, Yue & Mandt (2018). [Iterative Amortized Inference](https://proceedings.mlr.press/v80/marino18a.html).

[24] Kim et al. (2018). [Semi-Amortized Variational Autoencoders](https://proceedings.mlr.press/v80/kim18e.html).

[25] [Diffusion Models in Simulation-Based Inference: A Tutorial Review](https://arxiv.org/abs/2512.20685).

[26] [A Review of Diffusion-based Simulation-Based Inference](https://arxiv.org/abs/2512.23748).

[27] Fan, S., Madrid Padilla, C. M., Yang, Y., & Lin, L. (2026). AISTATS, PMLR 300, 3700–3708. [Amortized Structural Variational Inference](https://proceedings.mlr.press/v300/fan26b.html).

[28] Sun, S., Nicholls, G. K., & Lee, K. (2026). ICML, PMLR 306, 117032–117053. [Amortized Simulation-Based Inference in Generalized Bayes via Neural Posterior Estimation](https://proceedings.mlr.press/v306/sun26ae.html).

[29] Lai, J., Linero, A. R., & Yao, Y. (2026). ICML, PMLR 306, 62230–62254. [Predictive Variational Inference](https://proceedings.mlr.press/v306/lai26c.html).

[30] (2026). [Variational Predictive Resampling](https://arxiv.org/abs/2605.11168).

[31] (2026). [Simulation-Efficient Double-Flow Neural Posterior Estimation for Agent-Based Models](https://arxiv.org/abs/2610.35442).

[32] [A Framework for Improving the Reliability of Black-box Variational Inference](https://pmc.ncbi.nlm.nih.gov/articles/PMC12668294/).

[33] (2026). [Amortized Structured Stochastic Variational Inference for Gaussian Process Latent Variable Models](https://anguilla.dbs.ifi.lmu.de/publications/tff%2B26/).

[34] Hafner et al. (2025). [Mastering Diverse Control Tasks through World Models](https://doi.org/10.1038/s41586-025-08744-2).

[35] Talts et al. (2018). [Validating Bayesian Inference Algorithms with Simulation-Based Calibration](https://arxiv.org/abs/1804.06788).

[36] Hoffman et al. (2013). [Stochastic Variational Inference](https://jmlr.org/papers/v14/hoffman13a.html).

[37] Rombach et al. (2022). [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752).

[38] [Neural Methods for Amortized Inference](https://doi.org/10.1146/annurev-statistics-112723-034123).

[39] Tipping & Bishop (1999). [Probabilistic Principal Component Analysis](https://doi.org/10.1111/1467-9868.00196).

[40] Wainwright & Jordan (2008). [Graphical Models, Exponential Families, and Variational Inference](https://doi.org/10.1561/2200000001).

[41] (2024). [Black Box Variational Inference with a Deterministic Objective](https://jmlr.org/papers/v25/23-1015.html).

[42] [Pyro Automatic Guides](https://docs.pyro.ai/en/stable/infer.autoguide.html).

[43] [NumPyro Stochastic Variational Inference](https://num.pyro.ai/en/latest/svi.html).

[44] [Stan Variational Inference](https://mc-stan.org/docs/2_39/reference-manual/variational.html).

[45] [Diffusers AutoencoderKL](https://huggingface.co/docs/diffusers/api/models/autoencoderkl).

[46] [PyMC](https://www.pymc.io/).

[47] [Simulation-Based Inference Package](https://sbi.readthedocs.io/).
