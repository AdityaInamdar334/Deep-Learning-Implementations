# AI Can Score a Trillion Possibilities. But How Does It Turn Them Into Probabilities?

*The hidden mathematical problem behind energy-based models, diffusion, language generation and AI reasoning, and how researchers learned to avoid calculating every possible outcome.*

Imagine a friend visiting a coffee shop for the first time. You know they love chocolate and prefer cold drinks. You can rank the twenty options without knowing what they will order. But ranking an iced mocha above an espresso does not tell you the probability of either choice. That requires considering the other possibilities.

Now replace the menu with every possible 8 × 8 black-and-white image. There are 2⁶⁴ configurations. Even at a hypothetical billion evaluations per second, enumeration takes about 585 years. A neural network can score a single image without being able to turn all its scores into probabilities.

This is the partition function problem. It inspired methods that teach models to distinguish data from noise, correct their own generated samples and learn the direction in which probability increases. The last idea helped lay the foundations for diffusion models. This article follows Chapter 18 of Goodfellow, Bengio and Courville (2016), extending it into modern research and practical software. We also build a CPU laboratory where the mathematical answers are known, so we can measure the cost of approximation.

## 1. Scores, probabilities and energies

For four choices with positive weights 8, 4, 2 and 1, normalization divides each by 15. The first choice receives probability 8/15. For a model with energy Eθ(x), define the unnormalized weight exp(−Eθ(x)). Then:

pθ(x) = exp(−Eθ(x)) / Zθ

Zθ = Σₓ exp(−Eθ(x))

For continuous observations the sum becomes an integral. Z must be finite and positive. The energy need not be a physical quantity measured in joules. It measures compatibility. Ranking candidates or finding a minimum-energy configuration can avoid Z, but calibrated probabilities and normalized likelihoods require it.

![Exponential state count](figures/scaling.png)

*Figure 1. The logarithm of the number of binary configurations grows linearly with dimension, meaning the number itself grows exponentially. Special model structure can still permit efficient normalization.*

## 2. The positive and negative phases

Minimizing energy on observed dog images alone encourages a trivial solution: assign low energy to every image. Maximum likelihood prevents this. The negative log likelihood is Eθ(x) + log Zθ. Differentiate the normalizer under appropriate regularity conditions:

∇θ log Zθ = −Eₓ∼pθ[∇θ Eθ(x)]

Therefore the population negative log-likelihood gradient is:

∇θ NLL = Edata[∇θ Eθ(x)] − Emodel[∇θ Eθ(x)]

The first term is the positive phase, which encourages observed configurations. The second is the negative phase, which counteracts excessive model probability mass. When the distributions match, these expectations cancel. The historical term fantasy particles refers to negative samples, not factual hallucinations in contemporary chatbots. The chapter mentions a hypothesis about biological dreaming, not an established neuroscientific result.

The problem is nested computation: each optimization step may require a long MCMC run. Chapter 18 describes several strategies for making this cheaper or bypassing it.

## 3. Contrastive divergence and persistent contrastive divergence

Think of exploring a city. Instead of starting randomly, begin at a known interesting location. Contrastive divergence (Hinton, 2002) initializes chains at training examples and runs k Gibbs transitions. The resulting model samples approximate the negative phase. Conventional CD ignores derivatives through those sampled states. It is biased at finite k and is not generally a gradient field (Sutskever and Tieleman, 2010).

Persistent CD (Tieleman, 2008), also called stochastic maximum likelihood, instead continues chains from the previous training update. If the model changes slowly, the old particles can provide useful starting states. Short CD chains may never visit a remote spurious mode. Persistent chains can explore further, but can also lag behind changing model parameters. Use fresh chains to evaluate a trained model rather than recycling training particles.

Fast PCD introduces slow and fast parameter copies, added together to define the current energy. Fast parameters move rapidly and decay strongly, encouraging exploration. This alters learning-time dynamics; it does not guarantee rapid equilibrium sampling after training. Parallel tempering can also improve negative-phase exploration. Deep latent models may have difficult positive phases too: initializing visible units at observed data does not solve posterior inference over hidden units.

## 4. A controlled Ising experiment

We use a periodic ring of 12 spins, each −1 or +1. S(s) is the sum of neighboring products, including the wraparound edge. The log unnormalized density is βS(s). There are 4,096 configurations. The true coupling is 1.2; 4,000 training and 2,000 held-out samples are drawn independently from the exact distribution.

```python
import numpy as np
from scipy.special import logsumexp, expit
N = 12
states = 2*((np.arange(2**N)[:,None] >> np.arange(N)) & 1)-1

def statistic(x):
    return (x*np.roll(x,1,axis=-1)).sum(-1)
S = statistic(states)
def logz(beta):
    return logsumexp(beta*S)
```

The exact gradient of log likelihood is the difference between the data and model means of S. The Gibbs probability of spin i being +1 is sigmoid(2β times the sum of its neighbors). CD1 restarts from a minibatch, PCD1 retains particles, and both use one full random-order sweep per update. After 400 updates over five seeds, learned mean β values were 1.20406 (exact), 1.19181 (CD1), 1.20709 (PCD1). Held-out NLL values were 3.04022, 3.04009 and 3.04138 nats respectively. There is no meaningful winner here. The correctly specified one-parameter model is easy. Its exact Z also has a closed-form transfer-matrix expression.

![Training traces](figures/training.png)

*Figure 2. Training trajectories for the final seed; the dashed line marks the generating parameter.*

## 5. Pseudolikelihood: replace global normalization with local questions

A crossword solver can infer one missing letter without enumerating every completed crossword. Pseudolikelihood uses the sum of log p(xᵢ | x₋ᵢ). The global normalizer cancels: the denominator contains only the alternatives for the missing variable. For n variables with k values, naive evaluation requires at most nk energy evaluations rather than kⁿ global configurations, with additional savings from local structure.

For the Ising ring:

log p(sᵢ | s₋ᵢ) = log sigmoid(2βsᵢ(sᵢ₋₁+sᵢ₊₁))

Generalized pseudolikelihood predicts blocks rather than individual variables. Larger blocks capture richer dependencies at higher computational cost. The full block gives the joint likelihood. Pseudolikelihood is consistent under suitable assumptions, but not identical to finite-sample maximum likelihood (Besag, 1975). It can be especially useful for imputation. Local objectives cannot be substituted naively for the global likelihood when only a variational lower bound on unnormalized probabilities is available: a lower bound in a denominator need not produce a lower bound on the conditional.

## 6. Ratio matching: compare a data point to its neighbors

A probability ratio p(x)/p(y) equals exp(E(y)−E(x)). For binary data, flip bit i and call the result x⁽ⁱ⁾. Ratio matching minimizes the sum of [1/(1+p(x)/p(x⁽ⁱ⁾))]². This penalizes probability assigned to the flipped configuration relative to the observed one, with a squared rather than logarithmic penalty.

```python
from scipy.optimize import minimize
neighbors = np.roll(data,1,axis=1)+np.roll(data,-1,axis=1)
margin = 2*data*neighbors
pseudo = minimize(lambda b: np.logaddexp(0,-b[0]*margin).mean(), [.5], bounds=[(0,4)])
ratio = minimize(lambda b: (expit(-b[0]*margin)**2).mean(), [.5], bounds=[(0,4)])
```

Here `data` is the training array generated in the full lab. Pseudolikelihood recovered β=1.19644 and ratio matching β=1.19446, both with test NLL near 3.03994. They use deterministic optimization on the whole fixed dataset, not the same compute as the stochastic baselines. Local terms can be subsampled to reduce cost, an idea discussed in the chapter for sparse high-dimensional inputs.

![Held-out NLL](figures/likelihood.png)

*Figure 3. All five training objectives produced similar likelihoods in this small example.*

## 7. Score matching: knowing the slope without knowing the height

Imagine having a hiking instrument that tells you which direction is uphill but not the absolute elevation. The score of a continuous distribution is ∇ₓ log p(x). Because Z depends on parameters rather than the observation, the score of an energy model is −∇ₓ Eθ(x). The partition function vanishes.

Hyvärinen (2005) proposed minimizing the expected squared difference between model and data scores. The true data score is unknown. Expanding the square and integrating by parts under suitable boundary and regularity conditions eliminates that unknown quantity. Up to a parameter-independent constant, the objective is:

J = Edata[½‖sθ(x)‖² + div sθ(x)]

Equivalently, J = Edata[½‖∇ₓ Eθ(x)‖² − Δₓ Eθ(x)]. Ordinary score matching applies to continuous observations; discrete extensions require different objectives. A lower bound on the unnormalized log density does not generally tell us its derivatives.

For E(x)=(x−μ)²/(2σ²), the objective is E[(x−μ)²/(2σ⁴)−1/σ²]. Its optimum is the empirical mean and variance. In our 12,000-sample Gaussian experiment with true μ=1.5 and σ=.8, these were 1.50184 and .80337 respectively. This equivalence to MLE is specific to the family. Sliced score matching (Song et al., 2020) uses random projections to estimate derivative traces without materializing the full Hessian. With E[vvᵀ]=I, E[vᵀAv]=tr(A).

![Gaussian energy](figures/energy.png)

*Figure 4. The Gaussian energy is quadratic; its score is linear.*

## 8. Denoising score matching

If two islands have identical local hills but different populations, their slope maps do not reveal the relative number of inhabitants. For disjoint-support mixtures, multiplying each component by its mixture weight does not alter the local score. Nearly separated modes can be similarly difficult in practice. This motivates learning across noise scales.

Corrupt a clean x using y=x+σε, with ε standard Gaussian. The known conditional score is −ε/σ. Minimize the squared distance between the predicted score sθ(y,σ) and this target. The optimum is the score of the noisy marginal, not the score of the original distribution. Vincent (2011) connects this to denoising autoencoders. Tweedie's identity gives E[x|y]=y+σ²∇ᵧ log pσ(y). Denoising is therefore a way to learn probability geometry.

```python
def dsm_loss(model, x, sigma):
    import torch
    eps = torch.randn_like(x)
    noisy = x + sigma*eps
    return .5*(model(noisy,sigma)+eps/sigma).square().mean()
```

For a Gaussian with σdata=.8 and independent corruption σnoise=.6, the noisy variance is 1. The recorded empirical noisy standard deviation was 1.00415. This is a moment check, not a trained neural DSM result.

![Clean and noisy scores](figures/score.png)

*Figure 5. Analytical Gaussian score before and after noise smoothing.*

## 9. From scores to diffusion

Sohl-Dickstein et al. (2015), Song and Ermon (2019), Ho et al. (2020), and Song et al. (2021) developed related generative approaches using corruption, denoising and score-based dynamics. In a DDPM, αt=1−βt and ᾱt is their cumulative product. A noisy sample is xₜ=√ᾱₜ x₀+√(1−ᾱₜ)ε. The score associated with a noise predictor is −εθ(xₜ,t)/√(1−ᾱₜ). Training can minimize squared noise prediction error without explicitly normalizing an arbitrary image energy. Sampling still requires a compatible reverse process. A diffusion score network need not be the gradient of an explicitly parameterized scalar energy.

Our neural lab trains a 2-input, two-hidden-layer MLP with SiLU activations on an unequal Gaussian mixture: .75 N(−3,.25)+.25 N(3,.25), with the second arguments denoting variances. It receives a noisy scalar and log noise standard deviation. It predicts negative noise, equivalent to σ times the score. Five noise scales (.25,.5,1,2,4), 3,000 Adam steps, batch size 256, learning rate .003, one seed. It never sees analytic score targets. See `dsm.py` for the complete training loop.

![Learned score estimates](figures/dsm.png)

*Figure 6. Analytical and learned scores at three noise scales. Uniform-grid RMSE was 2.24184, .10879 and .01704 at σ=.5,2,4. Score magnitudes change with noise, so these raw errors are not normalized comparisons. We have not benchmarked generated samples or trained a full diffusion model.*

## 10. Noise-contrastive estimation: turn density estimation into classification

Gutmann and Hyvärinen (2010) introduced a classifier that distinguishes data from a known noise distribution q. Let log pθ,c(x)=log p̃θ(x)+c, where c is learned and ideally equals −log Z. Ordinary likelihood alone would allow c to increase without bound. With k noise examples per data example, the classifier's logit is log p̃θ(x)+c−log q(x)−log k. Optimize logistic cross-entropy using labels generated by the sampling procedure. Under suitable conditions this consistently estimates parameters and normalizer. The learned c need not be exact in finite data.

```python
def nce_loss(params):
    mu, ls, c = params
    logits = -.5*((x-mu)/np.exp(ls))**2 + c - log_q
    return np.mean(np.logaddexp(0,logits)-labels*logits)
```

The lab uses 12,000 data and 12,000 noise examples from N(0,9). Estimates: μ=1.50196, σ=.80465, log Z=.71857. The true log Z is .69579. Noise that is too easy to distinguish may stop teaching useful structure, particularly in high-dimensional spaces. Self-contrastive estimation uses a frozen copy of the current model as noise, recovering the expected likelihood gradient up to a constant scaling but potentially reintroducing sampling cost.

![Data and noise](figures/nce.png)

*Figure 7. The known noise density overlaps the target Gaussian.*

## 11. Why actual normalizers still matter

Two models can produce excellent-looking samples while assigning very different normalized likelihoods. The difference in total held-out log likelihood over m observations is the sum of log unnormalized density ratios minus m log(ZA/ZB). An unknown additive energy offset changes Z but not the normalized model. Consequently raw energies from separately trained models cannot be compared as normalized likelihoods. We may need only a normalizer ratio rather than both absolute constants.

Let p₀=f₀/Z₀ be a tractable proposal and f₁ an unnormalized target. Importance sampling gives Z₁/Z₀=Eₚ₀[f₁(x)/f₀(x)]. An average of these ratios estimates the quantity without enumerating all states. A poor proposal creates extremely variable weights; stable log-sum-exp arithmetic prevents overflow but does not repair statistical variance. The estimator of Z can be unbiased even though the logarithm of the estimator is biased.

## 12. Annealed importance sampling

Imagine crossing a river using stepping stones instead of making one enormous jump. AIS (Neal, 2001) introduces distributions fβ=f₀^(1−β)f₁^β, with β increasing from zero to one. Begin at an exact base sample. At each stage add the log density ratio between successive intermediates evaluated at the current state, then apply a transition preserving the new intermediate distribution. The average of exponentiated accumulated weights estimates Z₁/Z₀. The proof treats the entire trajectory as an importance-sampled extended state, using time-reversed invariant kernels in the target path distribution. Exact mixing at each stage is not required for unbiased Z estimation, but poor mixing can lead to large variance. Final particles are not automatically exact independent target samples.

```python
x = rng.choice([-1,1], (256,12))
w = np.zeros(len(x))
betas = np.linspace(0,1.2,65)
for a,b in zip(betas[:-1],betas[1:]):
    w += (b-a)*statistic(x)
    x = gibbs(x,b,rng)
logZ = 12*np.log(2)+logsumexp(w)-np.log(len(w))
```

Here `gibbs` is the invariant one-sweep kernel in `lab.py`. The base is uniform with Z₀=2¹². The exact target log Z is 15.5488023181. In 30 independent repetitions, each with 256 initial particles, direct importance sampling log-Z RMSE was 1.19796 while AIS with 64 intermediate transitions achieved .04896, about 24.5 times lower. AIS uses far more computation per particle, so this is not a runtime-matched comparison.

## 13. Bridge sampling and free energy

Suppose independent samples from both p₀ and p₁ are available. Choose a common unnormalized bridge g. The ratio Eₚ₀[g/f₀] / Eₚ₁[g/f₁] equals Z₁/Z₀. An effective bridge overlaps both targets; an equal-sample optimal bridge has the form g=f₀f₁/(r f₀+f₁), where r=Z₁/Z₀. Iteratively update r. Unequal sample sizes require corresponding weighting. This is related to Bennett's acceptance ratio and Meng and Wong's bridge sampling. Linked importance sampling combines intermediate bridges. The textbook also describes tracking Z during training by combining bridge ratios across temperatures with short AIS paths across parameter updates.

Our bridge experiment uses 256 independent samples from each distribution, including privileged exact target draws. Its log-Z RMSE was .29434. Do not infer that AIS always wins: the methods have different inputs and costs, and overlap matters.

![Measured partition-function estimates](figures/normalizers.png)

*Figure 8. Thirty recorded runs per estimator. Exact log Z is the dashed line.*

For physical energy U, p∝exp(−U/kBT) and Helmholtz free energy is F=−kBT log Z, for a specified ensemble and measure. Ratios of partition functions determine free-energy differences. PyMBAR and OpenMMTools use related multistate statistical methods for molecular simulation; R bridgesampling estimates marginal likelihoods and Bayes factors.

## 14. How the ideas appear in modern AI

A language model normalizes each next-token conditional over a finite vocabulary. It does not need a global summation over all sentences. The product of normalized conditionals is normalized for fixed length (or an appropriate terminating sequence model). Word2Vec negative sampling resembles NCE but generally does not estimate a normalized language model. CLIP and InfoNCE use batch-relative contrastive probabilities, not an exact global image-text density. A softmax over a batch is not the same as global normalization.

For a reward-modified language model p*(y|x)∝pθ(y|x)exp(βR(x,y)), the global normalizer can again be hard. Sequential Monte Carlo, importance reweighting and search offer different approximations. A best-of-N output is a decision, not necessarily an exact sample from p*.

Discrete diffusion cannot differentiate a categorical token as a continuous variable. SEDD (Lou, Meng and Ermon, 2024) learns ratios of probabilities between discrete configurations; ratio-based objectives therefore have a modern use beyond binary image models. The method is not identical to classical ratio matching.

Normalizing flows offer another solution: construct an invertible map from a normalized base, evaluate densities using a Jacobian determinant. Boltzmann generators (Noé et al., 2019) apply learned transports to physical equilibrium sampling; importance correction may be necessary. Flow AIS Bootstrap (Midgley et al., 2023) combines flows and annealed importance sampling to improve coverage. Kofler et al. (2025) explore applications in differentiable particle physics.

## 15. Selected research in 2025 and 2026

Energy Matching (NeurIPS 2025) connects flow-based generative dynamics with energy-based equilibrium modeling. Equilibrium Matching (2025 preprint) studies implicit energy-based generation. These directions investigate ways to design learning and inference jointly rather than fit an energy and only afterward discover it is difficult to sample.

Diffusive Classification Loss (Ouyang, Grenioux and Hernández-Lobato, ICML 2026) uses classification across noise levels to address the limited global information in local score matching. The authors explore combining the loss with existing score objectives. Spatiotemporal NCE (Yu et al., 2026 preprint) investigates learning energies through joint space-time differences along stochastic interpolants. Both reconnect classification and score estimation, the themes introduced in this chapter.

Blondel et al. (ICML 2026) provide a unified perspective on autoregressive and energy-based models and investigate how next-token predictions can encode information about later sequence positions. This does not make every globally normalized EBM efficient to decode. Minimax Optimality of Score-Entropy Discrete Diffusion (2026 preprint) investigates statistical error bounds for discrete score estimation.

Energy-Based Transformers (Gladstone et al., ICLR 2026) assign learned compatibility energies to inputs and candidate predictions, then refine predictions through optimization. Energy-Based Reasoners (Chen et al., November 2026 preprint) extend the idea to recurrent latent reasoning states. A schematic update is z←z−η∇z Eθ(x,z). Lower energy is not guaranteed factual correctness; these are research architectures, not proof that every task benefits from iteration. Optimization is not the same as sampling.

Martino (2026) reviews connections between NCE, reverse logistic regression, bridge sampling, Bennett's acceptance ratio and multiple importance sampling. Dai and Du (November 2026 preprint) organize a broad range of machine-learning methods around energy representation, inference and learning. These are useful unifying perspectives, not claims that all methods have identical objectives.

## 16. Where to use this in real software

- scikit-learn BernoulliRBM implements persistent contrastive divergence / stochastic maximum likelihood.
- Hugging Face Diffusers implements schedulers for diffusion pipelines including Stable Diffusion XL. Schedulers determine how to update a noisy state; they are not interchangeable without respecting model parameterization.
- TensorFlow's Word2Vec tutorial demonstrates negative sampling and discusses NCE. These are related but distinct objectives.
- AlphaFold 3 (Abramson et al., Nature 2024) uses a diffusion-based architecture to predict biomolecular structures. Predicted structures are not automatically thermodynamic equilibrium samples.
- PyMBAR and OpenMMTools estimate free-energy differences and simulate multiple thermodynamic states. R bridgesampling estimates Bayesian model evidence and normalizers.
- PyTorch autograd and logsumexp provide the numerical building blocks for custom score and energy objectives.

## 17. Reproduce the experiments

Download the companion repository and run:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python lab.py
python dsm.py
python -m unittest -v
```

All six tests passed in the recorded CPU run. Tests check the exact normalizer against the ring's transfer matrix, a finite-difference gradient, valid spin updates, and zero-coupling AIS/bridge results. They do not certify convergence on arbitrary models. Results are stored in JSON, and figures are reproducibly generated. The experiments are intentionally small. All learning results are original synthetic measurements, not reproductions of published large-scale benchmarks. The five training seeds share one fixed dataset. NCE and DSM have one recorded seed. The AIS comparison is not compute-matched and bridge sampling uses exact target draws.

## Conclusion

The partition function asks a deceptively simple question: how much probability mass has a model assigned to every possibility? Sometimes we can calculate it. Sometimes we can estimate it through carefully chosen sampling trajectories. Sometimes we can avoid it by working with ratios, local conditionals, or gradients of log densities. And sometimes the application only needs a ranking or an optimized prediction rather than a normalized probability at all.

These are different answers to different computational questions. A score is not automatically a probability; a plausible sample is not proof of an accurate density; a low-energy reasoning state is not automatically correct. The most important engineering decision is choosing which probabilistic quantities your application actually needs, and designing training and evaluation accordingly.

## References

1. Goodfellow, I., Bengio, Y., Courville, A. (2016). [Deep Learning, Chapter 18](https://www.deeplearningbook.org/contents/partition.html).
2. Besag, J. (1975). [Statistical analysis of non-lattice data](https://doi.org/10.2307/2344874).
3. Hinton, G. (2002). [Training products of experts by minimizing contrastive divergence](https://doi.org/10.1162/089976602760128018).
4. Hyvärinen, A. (2005). [Estimation of non-normalized statistical models by score matching](https://jmlr.org/papers/v6/hyvarinen05a.html).
5. Hyvärinen, A. (2007). [Some extensions of score matching](https://doi.org/10.1016/j.csda.2006.09.003).
6. Tieleman, T. (2008). [Training restricted Boltzmann machines using approximations to the likelihood gradient](https://doi.org/10.1145/1390156.1390290).
7. Sutskever, I., Tieleman, T. (2010). [On the convergence properties of contrastive divergence](https://proceedings.mlr.press/v9/sutskever10a.html).
8. Gutmann, M., Hyvärinen, A. (2010). [Noise-contrastive estimation](https://proceedings.mlr.press/v9/gutmann10a.html).
9. Vincent, P. (2011). [A connection between score matching and denoising autoencoders](https://pubmed.ncbi.nlm.nih.gov/21492012/).
10. Neal, R. (2001). [Annealed importance sampling](https://doi.org/10.1023/A:1008923215028).
11. Meng, X.-L., Wong, W. (1996). [Simulating ratios of normalizing constants via a simple identity](https://www3.stat.sinica.edu.tw/statistica/j6n4/j6n43/j6n43.htm).
12. Mnih, A., Teh, Y. W. (2012). [A fast and simple algorithm for training neural probabilistic language models](https://arxiv.org/abs/1206.6426).
13. Mikolov, T., et al. (2013). [Distributed representations of words and phrases](https://arxiv.org/abs/1310.4546).
14. Sohl-Dickstein, J., et al. (2015). [Deep unsupervised learning using nonequilibrium thermodynamics](https://proceedings.mlr.press/v37/sohl-dickstein15.html).
15. Song, Y., Ermon, S. (2019). [Generative modeling by estimating gradients of the data distribution](https://arxiv.org/abs/1907.05600).
16. Song, Y., et al. (2020). [Sliced score matching](https://proceedings.mlr.press/v115/song20a.html).
17. Ho, J., Jain, A., Abbeel, P. (2020). [Denoising diffusion probabilistic models](https://arxiv.org/abs/2006.11239).
18. Song, Y., et al. (2021). [Score-based generative modeling through stochastic differential equations](https://arxiv.org/abs/2011.13456).
19. Radford, A., et al. (2021). [Learning transferable visual models from natural language supervision](https://proceedings.mlr.press/v139/radford21a.html).
20. Rombach, R., et al. (2022). [High-resolution image synthesis with latent diffusion models](https://arxiv.org/abs/2112.10752).
21. Noé, F., et al. (2019). [Boltzmann generators](https://arxiv.org/abs/1812.01729).
22. Midgley, L., et al. (2023). [Flow annealed importance sampling bootstrap](https://arxiv.org/abs/2208.01893).
23. Lou, A., Meng, C., Ermon, S. (2024). [Discrete diffusion modeling by estimating the ratios of the data distribution](https://proceedings.mlr.press/v235/lou24a.html).
24. Abramson, J., et al. (2024). [Accurate structure prediction of biomolecular interactions with AlphaFold 3](https://doi.org/10.1038/s41586-024-07487-w).
25. (2025). [Energy Matching](https://arxiv.org/abs/2504.10612).
26. (2025). [Equilibrium Matching](https://arxiv.org/abs/2510.02300).
27. Kofler, A., et al. (2025). [Flow annealed importance sampling bootstrap meets differentiable particle physics](https://arxiv.org/abs/2411.16234).
28. Ouyang, R., Grenioux, L., Hernández-Lobato, J. M. (2026). [A diffusive classification loss for learning energy-based generative models](https://proceedings.mlr.press/v306/ouyang26b.html).
29. Yu, H., et al. (2026). [Learning energy-based models from stochastic interpolants using spatiotemporal differences](https://arxiv.org/abs/2605.26850).
30. Blondel, M., et al. (2026). [Autoregressive language models are secretly energy-based models](https://proceedings.mlr.press/v306/blondel26a.html).
31. Gladstone, A., et al. (2026). [Energy-based transformers are scalable learners and thinkers](https://arxiv.org/abs/2507.02092).
32. Chen, W. X., et al. (2026). [Energy-based reasoners](https://arxiv.org/abs/2611.08977).
33. (2026). [Minimax optimality of score-entropy discrete diffusion](https://arxiv.org/abs/2608.20635).
34. Martino, L. (2026). [A unifying view of contrastive learning, importance sampling, and bridge sampling](https://arxiv.org/abs/2604.08116).
35. Dai, B., Du, Y. (2026). [An energy-based perspective on machine learning](https://arxiv.org/abs/2611.14383).
36. [scikit-learn BernoulliRBM](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.BernoulliRBM.html).
37. [Hugging Face Diffusers schedulers](https://huggingface.co/docs/diffusers/en/using-diffusers/schedulers).
38. [TensorFlow Word2Vec tutorial](https://www.tensorflow.org/text/tutorials/word2vec).
39. [PyMBAR documentation](https://pymbar.readthedocs.io/en/stable/).
40. [OpenMM alchemical free energy tutorial](https://openmm.github.io/openmm-cookbook/latest/notebooks/tutorials/Alchemical_free_energy_calculations.html).
41. [R bridgesampling package](https://cran.r-project.org/package=bridgesampling).
