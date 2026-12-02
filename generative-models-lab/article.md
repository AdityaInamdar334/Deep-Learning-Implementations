# AI Learned to Create by Learning How to Destroy

*Why forty years of research led from Boltzmann machines to diffusion and one-step generation, and what five generative models trained from scratch reveal about the mathematics of creation.*

In 2015, Jascha Sohl-Dickstein and his colleagues proposed a rather counterintuitive experiment. Instead of directly teaching a neural network to create data, they would gradually destroy its structure. Then they would learn to reverse that process (Sohl-Dickstein et al., 2015).

Imagine watching a photograph dissolve into static. After enough corruption, identifying the original scene becomes almost impossible. Yet reversing many small corruptions is a different problem from guessing the entire scene in one jump. The researchers used this distinction to construct a generative model inspired by nonequilibrium thermodynamics.

At the time, the modern image-generation landscape was only beginning to take shape. Variational autoencoders had introduced learned probabilistic inference, and generative adversarial networks had turned distribution learning into a competitive game (Kingma and Welling, 2014; Goodfellow et al., 2014). Diffusion offered a third route. None of these inventions came from nowhere: decades of work on statistical mechanics, approximate inference and probability estimation had exposed the problems that each new method sought to solve.

To understand those problems, we trained five neural generators on exactly the same synthetic distribution: eight narrow Gaussian clusters arranged around a circle. A VAE, a GAN, a normalizing flow, a diffusion model and a flow-matching network. Fifteen training runs across three seeds, with independent reference samples.

The most revealing result came after training. Reducing the flow-matching sampler from forty Euler steps to one increased its sliced Wasserstein error from 0.1506 to 1.0831. More than sevenfold. The weights did not change. The learned field did not change. The only difference was the procedure used to extract samples from it.

A second surprise: a RealNVP normalizing flow achieved the lowest distance in this small experiment, while the VAE achieved the most balanced nearest-center occupancy. Neither metric tells the entire story.

This is the question that will guide our investigation: what exactly does a generative model learn, and why is extracting a useful sample from that knowledge sometimes so difficult?

![Five learned distributions and reference data](figures/samples.png)

*Figure 1. Original experiment: generated and reference samples for seed zero. All points, including those outside displayed limits, contribute to evaluation.*

## Abstract

We examine generative learning as a sequence of computational trade-offs among normalized density estimation, latent inference, optimization, probability transport and sampling. We derive the objectives of energy-based models, variational autoencoders, adversarial networks, autoregressive models, normalizing flows, diffusion and flow matching, and connect them to contemporary research on one-step transport, language generation, alignment and evaluation. A reproducible CPU laboratory compares five generators on a controlled multimodal target and investigates the effect of inference budgets. Results demonstrate metric-dependent rankings and a substantial discretization effect; they are educational observations rather than evidence of universal architectural superiority. We conclude with testable research questions and methodological recommendations.

## Contents

1. What does a generative model learn?
2. Boltzmann machines and the partition function
3. Restricted Boltzmann machines and exact learning
4. Deep belief networks and deep Boltzmann machines
5. Continuous, convolutional and conditional energy models
6. Differentiating through randomness
7. Directed models and variational autoencoders
8. Adversarial and moment-matching generators
9. Autoregressive models and NADE
10. Denoising autoencoders and generative stochastic networks
11. Normalizing flows
12. Diffusion and score-based generation
13. Flow matching and numerical integration
14. One-step generation, MeanFlow and distillation
   - 14A. Language, images, alignment and scientific applications
15. A reproducible laboratory
16. Evaluating generative models and open questions

## 1. What does a generative model learn?

A classifier learns a conditional relationship such as p(y|x). A generative model specifies a distribution over observations, or a sampling process that induces one. A conditional generator specifies p(x|c), where c could be text, an image, a desired action or a scientific constraint. Classification and generation are not mutually exclusive: a joint model p(x,y) supports both.

Imagine that our observations lie in eight small neighborhoods in a two-dimensional plane. Generating points near one neighborhood is easy. Generating them with the correct frequencies and dispersion, without inventing excessive probability between neighborhoods, is harder. This tiny problem lets us inspect failures that are nearly invisible when looking at a few attractive generated images.

There are several separate operations: evaluating log p(x), inferring latent variables p(z|x), drawing samples, conditioning on partial observations and learning parameters. A model may make one operation straightforward while leaving another expensive. Autoregressive likelihood is tractable but ordinary sampling is sequential. A GAN provides fast samples but generally no tractable density. A latent-variable model can have an explicitly specified joint distribution but an intractable marginal. Energy-based models often permit evaluating relative probability while normalization remains difficult.

Maximum likelihood chooses parameters that minimize the empirical negative log likelihood. At the population level, when the relevant densities exist and the entropy term is finite, minimizing E_data[-log pθ(x)] is equivalent to minimizing KL(p_data || pθ). The entropy of the data distribution does not depend on θ. This direction of KL penalizes missing data support, but does not guarantee sharp-looking individual samples under a restricted model family. Conversely, fitting only the most probable region can give visually convincing samples while failing to represent diversity.

The important distinction is between probability mass and density. A continuous density can exceed one, because the probability of a region is its integral. The probability of an individual point is zero for a continuous distribution. Comparing raw densities across preprocessing transformations is therefore meaningless unless the appropriate Jacobian is included.

### The five quantities we should never confuse

A model specifies a family of distributions. Training selects one member of that family. Inference estimates quantities that are not directly exposed by the model. Sampling constructs an observation. Evaluation measures how useful the resulting distribution or procedure is. These operations can fail independently.

Suppose the real data are a mixture of two equally probable narrow Gaussians centered at -3 and +3. A model that emits zero has learned the mean perfectly but generates something extremely unlikely under the data. A model that always emits +3 generates plausible samples but misses half the distribution. A model that emits both values equally has the right coarse occupancy but fails to reproduce within-mode variation. A model that reproduces training examples may match the empirical distribution without learning an appropriate population distribution.

The difference becomes precise through the cross-entropy decomposition. If the true density is p and the model is q, then the expected negative log likelihood is H(p)+KL(p||q). The first term is irreducible for a fixed data distribution. The second is the discrepancy the model can reduce. When q assigns zero probability to a region of positive p mass, the forward KL is infinite. Reversing the divergence changes the weighting: KL(q||p) emphasizes locations the model itself visits. This distinction helps explain mode-seeking behavior in some restricted approximations, but it is not a universal rule that every reverse-KL-trained model misses modes or that every likelihood model covers them.

In continuous spaces we additionally need a reference measure. A generator mapping a low-dimensional latent into a higher-dimensional ambient space can produce a singular distribution. A density with respect to ordinary Lebesgue measure may not exist. This explains why implicit generative models can have perfectly meaningful samples without an ordinary tractable pixel likelihood. Adding independent observation noise changes the distribution and can make it absolutely continuous, at the cost of a new modeling assumption.

## 2. Boltzmann machines: learning by assigning energy

Ackley, Hinton and Sejnowski (1985) proposed a learning algorithm for stochastic networks inspired by statistical mechanics. Consider binary states x. A convenient convention is E(x) = -Σ_{i<j} Wᵢⱼxᵢxⱼ - bᵀx. A quadratic-form convention may count symmetric interactions twice; the factor of two depends on the convention. Here each pair is counted once.

$$p_θ(x)=\frac{e^{-E_θ(x)}}{Z_θ},\qquad Z_θ=\sum_x e^{-E_θ(x)}.$$

The energy need not correspond to physical energy. It is a learned scalar score, where lower energy means greater relative probability. Adding a constant to every energy does not change the normalized distribution. For two states, their probability ratio is simply exp(E(b)-E(a)). The partition function cancels.

But training by likelihood needs more. Differentiating the negative log probability gives

$$\nabla_θ[-\log p_θ(x)]=\nabla_θ E_θ(x)-\mathbb E_{X\sim p_θ}[\nabla_θ E_θ(X)].$$

The first term is accessible on data. The second involves expectations under the current model. For pairwise weights, gradient descent strengthens data-supported correlations and weakens correlations overrepresented by the model. These are historically called positive and negative phases. The positive phase resembles a Hebbian update, but the biological interpretation of the complete learning algorithm is speculative.

For n binary variables, exact normalization can require 2ⁿ terms. Sparse connections can sometimes help, but sparsity by itself does not guarantee tractable inference. This is why approximate sampling and alternative objectives matter so much.

Gibbs sampling updates a variable conditioned on the others. For the convention above, the conditional activation probability is sigmoid(bᵢ+ΣⱼWᵢⱼxⱼ). Iterative Gibbs transitions can preserve the desired distribution; convergence from a particular initialization requires appropriate ergodicity conditions and can be painfully slow when modes are separated by high-energy barriers. The number of transitions and the diversity of starting states matter.

## 3. Restricted Boltzmann machines: remove edges, gain tractability

The RBM restricts the graph to visible variables v and hidden variables h, with no connections inside either layer. Its energy is

$$E(v,h)=-b^Tv-c^Th-v^TWh.$$

Given v, the hidden units become independent Bernoulli variables. Their activation probabilities are sigmoid(c+Wᵀv). Given h, the visible units similarly have probabilities sigmoid(b+Wh). This permits alternating block Gibbs updates rather than visiting each variable separately.

Why does the sigmoid emerge? For one hidden variable, the ratio of its unnormalized weight at one to its weight at zero is exp(cⱼ+vᵀW_:j). Normalizing two alternatives yields the logistic function. The factorial conditionals do not imply marginal independence of visible variables: integrating over the shared hidden variables creates dependencies.

Marginalizing h analytically yields the negative free energy, or unnormalized log score:

$$s(v)=b^Tv+\sum_j\log(1+e^{c_j+v^TW_{:j}}).$$

The softplus terms sum over the binary hidden states without explicit enumeration. For six visible units we can enumerate all 64 configurations and calculate log Z with logsumexp. For realistic images we cannot generally do so. Contrastive divergence (Hinton, 2002) starts short chains from data, approximating the negative phase. Persistent contrastive divergence maintains chains between updates (Tieleman, 2008). Neither automatically produces an unbiased finite-step maximum-likelihood gradient. Annealed importance sampling can estimate normalization but requires careful schedules and diagnostics.

In `foundations.py`, train six visible and four hidden units on two complementary patterns with independent 8% bit flips. There are 3,000 training and 1,000 held-out observations. The exact visible-space likelihood makes it possible to assess the learned model without an approximate normalization estimator.

```python
score = v @ b + F.softplus(v @ W + c).sum(1)
log_Z = torch.logsumexp(score, dim=0)
loss = log_Z - data_score.mean()
```

The executed experiment produced 2.24075 nats per held-out example versus 4.16081 for an independently fitted Bernoulli baseline. This is evidence that the RBM learned dependencies in this tiny synthetic problem, not a benchmark against modern generative architectures. Normalization was 1.00000012 in floating-point arithmetic.

Try replacing the complementary patterns with independent fair bits. Is there still a reason to pay for latent interactions? Also compare an exact gradient with a CD-1 estimate at the same weights, repeating the stochastic estimate many times. The gap teaches more than a reconstruction-loss curve.

## 4. Deep belief networks and deep Boltzmann machines

Hinton, Osindero and Teh (2006) demonstrated greedy layer-wise generative pretraining when deep optimization was widely considered difficult. A DBN is not a generic deep network: its top two layers form an undirected RBM, and lower layers have directed connections toward the data. To generate, sample the top pair, then sample downwards ancestrally. During learning, each RBM learns the distribution of hidden states produced by the previous RBM. The original analysis relates this procedure to a variational bound under specified conditions.

![boltzmann graphs](figures/boltzmann_graphs.png)

*Conceptual RBM, DBN and DBM graph comparison.*

A DBM, introduced by Salakhutdinov and Hinton (2009), instead uses undirected connections between every adjacent layer. For two hidden layers, E(v,h₁,h₂) = -vᵀW₁h₁-h₁ᵀW₂h₂, omitting biases for clarity. Even and odd layers form a bipartition, so block Gibbs can update all even layers given odd layers and vice versa. Hidden layers remain dependent given observations; exact inference is generally intractable.

Mean-field inference replaces the true posterior with independent Bernoulli distributions whose means m₁ and m₂ solve alternating fixed-point equations:

$$m_1=\sigma(W_1^Tv+W_2m_2),\qquad m_2=\sigma(W_2^Tm_1).$$

These are coordinate updates for a variational objective. They need not reach a global optimum. Top-down signals affect m₁, unlike a single bottom-up feature extractor. A deep model can be more expressive while being substantially harder to learn and sample.

Salakhutdinov and Hinton (2009) describe rescaling pretrained RBMs when combining them into a DBM. Centering can improve conditioning, and multi-prediction DBMs unroll approximate inference into a recurrent computation trained to predict masked variables. These techniques illustrate two principles still useful today: the choice of parameterization affects optimization, and optimizing the inference procedure used at deployment can be more useful for a task than optimizing an indirect density objective. It does not follow that a masked prediction objective defines a high-quality normalized generator.

## 5. Real-valued, convolutional and conditional energy models

Binary observations cannot directly represent arbitrary continuous measurements. A Gaussian-Bernoulli RBM uses a quadratic visible energy and a linear hidden interaction. With a fixed positive diagonal precision B, one convention is E(v,h)=½vᵀBv-vᵀBWh-cᵀh. Completing the square yields p(v|h)=N(Wh,B⁻¹). The hidden conditional remains Bernoulli. This model can learn marginal covariance through mixtures of means, but the covariance *conditioned on h* is fixed.

Natural-image variation often depends on correlations. Mean-and-covariance RBMs introduce covariance-related hidden units, with terms like hⱼ(rⱼᵀv)². These produce a hidden-dependent precision matrix. Mean-product-of-Student-t models use continuous scale variables; integrating them can generate heavy-tailed behavior. Spike-and-slab RBMs use a binary gate h and continuous magnitude s, allowing a component to be absent exactly or present at variable intensity. The effective visible precision must remain positive definite for normalizability. Richer covariance structure comes with extra constraints and computational cost. These distinctions reveal the compromises that arise when designing a normalized model with tractable conditional distributions.

Convolutional Boltzmann machines share local filters across locations, reducing parameters and encoding spatial structure. Probabilistic max pooling (Lee et al., 2009) restricts a pool of k detectors to k+1 configurations, all off or exactly one active, instead of considering 2ᵏ configurations. This changes the model's inductive bias and limits overlapping or arbitrary-size pooling. A transposed convolution in a modern generator is a different operation: it is the transpose of a linear convolution operator, not generally its inverse. Upsampling followed by convolution is another design choice.

Conditional RBMs can make visible and hidden biases depend on previous observations; recurrent models can emit time-varying conditional parameters. This is useful for structured outputs such as motion trajectories, where independent predictions of joint angles may be incoherent. Higher-order energy interactions multiply several variables, for example to gate a relationship on a class or a transformation. These historical architectures illustrate a recurring tension: express dependencies without making inference prohibitively expensive.

## 6. How can gradients pass through randomness?

Suppose y is sampled from N(μ,σ²). A random draw appears incompatible with differentiation. Write y=μ+σε, where ε is sampled from a standard normal independent of μ and σ. Holding ε fixed, dy/dμ=1 and dy/dσ=ε. Under suitable integrability conditions, Monte Carlo averages of pathwise derivatives estimate the derivative of the expected objective.

```python
eps = torch.randn_like(mu)
z = mu + torch.exp(0.5 * logvar) * eps
```

This is the reparameterization trick used in VAEs (Kingma and Welling, 2014; Rezende et al., 2014). For discrete samples a threshold map has derivative zero almost everywhere. REINFORCE (Williams, 1992) instead uses the score-function identity:

$$\nabla_θ\mathbb E[J(Y)]=\mathbb E[J(Y)\nabla_θ\log p_θ(Y)].$$

This assumes J has no separate direct dependence on θ; otherwise add that derivative. Subtracting a baseline independent of the sampled outcome preserves the expectation and can reduce variance. For a Bernoulli with probability p and reward Y, the logit score is Y-p. At p=.3 the exact expected gradient is .21. Our 100,000-draw demonstration gives raw mean .20892 and standard deviation .32031. A baseline of 1-p produces a constant .21 estimator in this special two-outcome example, up to roundoff. General rewards rarely admit such a perfect baseline. Gumbel-softmax (Jang et al., 2017) provides a differentiable relaxation, trading bias against optimization convenience; it is not an exact discrete pathwise gradient.

### A small stochastic-gradient experiment worth understanding

Consider a Bernoulli variable Y with probability p=σ(a), and the loss J(Y)=Y. The expected loss is p, so differentiating with respect to a gives p(1-p). The sampled loss itself is either zero or one. Differentiating that discrete outcome through an ordinary threshold gives zero almost everywhere, even though the derivative of its expectation is not zero.

The score-function estimator is Y(Y-p). At p=0.3, it equals 0.7 with probability 0.3 and zero otherwise. Its mean is 0.21 and its standard deviation is approximately 0.321. Subtracting the action-independent baseline 0.7 from Y yields (Y-0.7)(Y-0.3), which is 0.21 for either outcome. This unusually simple example has zero variance with the optimal baseline. In realistic reinforcement learning the reward depends on many decisions, so a single baseline rarely achieves that property (Williams, 1992).

For continuous Gaussian variables, the pathwise derivative avoids this particular problem. Let Y=μ+σε and J(Y)=Y². Then E[J]=μ²+σ², with derivatives 2μ and 2σ. The sampled pathwise derivatives are 2Y and 2Yε; taking expectations recovers the analytic derivatives. Both estimators are useful, but they rely on different assumptions. The reparameterized sample must be differentiable with respect to the parameters, while the score estimator requires a differentiable probability law and conditions permitting differentiation under the expectation. This is the mathematical bridge between stochastic neural networks and ordinary backpropagation.

## 7. Directed generators and variational autoencoders

A directed sigmoid belief net draws its top-level binary latents and then draws downstream variables from sigmoid-parameterized conditional distributions. Sampling is simple, but posterior inference can be difficult due to explaining away. The Helmholtz machine couples a generative network with a learned recognition network and uses wake-sleep learning (Dayan et al., 1995). A differentiable generator instead starts with simple noise and transforms it into observations or observation-distribution parameters. The elementary example x=μ+Lz with z standard Gaussian gives covariance LLᵀ. Nonlinear generators generalize this idea.

The VAE makes the latent-variable model explicit: pθ(x,z)=p(z)pθ(x|z). Its encoder qφ(z|x) approximates the posterior. Jensen's inequality gives

$$\log p_θ(x)\geq \mathbb E_{q_φ}[\log p_θ(x|z)]-D_{KL}(q_φ(z|x)\Vert p(z)).$$

The gap is KL(qφ(z|x)||pθ(z|x)). For a diagonal Gaussian encoder and standard normal prior the KL is ½Σ(μ²+exp(logvar)-1-logvar). For the lab, a Gaussian decoder with fixed standard deviation .15 yields a squared error divided by 2×.15² plus a constant. We omit only the constant in training. This makes the observation model explicit rather than using an unexplained MSE loss.

```python
mu, lv = encoder(x).chunk(2, dim=1)
lv = lv.clamp(-8, 4)
z = mu + torch.exp(lv / 2) * torch.randn_like(mu)
recon = (decoder(z)-x).square().sum(1)/(2*.15**2)
kl = .5*(mu.square()+lv.exp()-1-lv).sum(1)
loss = (recon+kl).mean()
```

During generation use z from the prior, not the encoder, and sample the observation from the decoder distribution. A decoder mean alone is not that observation sample. Our lab does both correctly by adding Gaussian noise to the mean during generation.

Posterior collapse occurs when the decoder ignores latents and q approaches the prior. Inspect per-dimension KL, reconstruction and prior samples separately. Blurry images can arise from decoder likelihood choice, insufficient capacity, imperfect inference or optimization; maximum likelihood is not inherently incapable of sharp outputs. IWAE (Burda et al., 2016) uses log-mean importance weights to tighten the bound in expectation as the number of samples grows, but a tighter bound does not guarantee every encoder gradient becomes easier to estimate. VQ-VAE (van den Oord et al., 2017) uses a discrete codebook and a learned prior, a bridge to image and audio tokenization. Latent diffusion uses a learned compression stage to reduce generation cost; the codec imposes its own information bottleneck.

### When better inference does not imply better learning

To understand the VAE more deeply, average its KL penalty over the data distribution. Define q(x,z)=p_data(x)qφ(z|x) and q(z)=∫q(x,z)dx. Adding and subtracting log q(z) inside the expected KL gives

$$\mathbb E_x D_{KL}(q_\phi(z|x)\Vert p(z))=I_q(X;Z)+D_{KL}(q(z)\Vert p(z)).$$

The first term measures information retained about observations; the second measures aggregated posterior mismatch. The same regularizer that encourages useful prior sampling therefore penalizes information transmitted through the latent code. This is the rate-distortion tension underlying latent learning. If a powerful decoder can model the data without z, ignoring the encoder can become attractive. A small KL is not automatically desirable; it may indicate that the latent variables are unused (Alemi et al., 2018).

The importance-weighted objective offers another perspective. Draw K independent latent samples from q and define w_k=pθ(x,z_k)/qφ(z_k|x). The sample average of weights estimates pθ(x), assuming adequate support. Jensen's inequality implies E log(mean(w)) ≤ log pθ(x). Increasing K tightens this bound in expectation under the usual conditions (Burda et al., 2016). Yet tighter likelihood bounds can reduce the signal-to-noise ratio of certain inference-network gradients (Rainforth et al., 2018). This is a useful warning against assuming that a mathematically tighter objective is automatically easier to optimize.

A practical diagnosis should report reconstruction error on held-out data, KL per coordinate, prior-sample quality, and posterior-sample quality. An encoder may reconstruct training examples well while generating poor samples from the prior because the two latent distributions differ. Conversely a strong decoder may generate useful outputs while learning a weak representation for downstream classification.

### Latent tokens and the cost of compression

Vector quantization replaces a continuous latent with a codebook entry, selected by nearest-neighbor distance. A learned prior over code indices can then generate new combinations. The quantization operation is nondifferentiable; straight-through gradients and codebook/commitment objectives are engineering approximations, not exact derivatives through the nearest-neighbor choice (van den Oord et al., 2017).

This distinction matters in modern latent generators. The encoder, latent prior and decoder each contribute error. If two different images are mapped to the same deterministic latent and the decoder is deterministic, the decoder cannot reconstruct both exactly. A stochastic decoder can generate plausible alternatives but cannot know which original was present without extra information. Thus a stronger diffusion model operating on fixed compressed latents cannot necessarily restore all information discarded by the encoder. Measure codec reconstruction separately before blaming the generator for missing fine details.

## 8. GANs and moment matching: learn without evaluating likelihood

A GAN (Goodfellow et al., 2014) maps z to G(z). Its discriminator distinguishes data from generated observations. The original minimax objective is E_data log D(x)+E_z log(1-D(G(z))). For an optimal unrestricted discriminator at fixed G, D*(x)=p_data(x)/(p_data(x)+p_g(x)) where defined. Substitution yields a constant plus twice the Jensen-Shannon divergence. This is a statement about the idealized game, not a convergence guarantee for simultaneous neural gradient updates.

Practical training commonly uses a non-saturating generator objective, -E_z log D(G(z)). The lab uses logits and softplus for numerical stability. Detach fake samples during the discriminator update; during the generator update, gradients must pass through D to G.

```python
d_loss = F.softplus(-D(real)).mean() + F.softplus(D(G(z).detach())).mean()
g_loss = F.softplus(-D(G(z2))).mean()
```

A simple bilinear game illustrates why optimization is difficult. For min_a max_b ab, simultaneous updates a'=a-ηb and b'=b+ηa increase a²+b² by a factor 1+η². Each player can follow its gradient correctly while the joint system moves away from equilibrium. WGAN (Arjovsky et al., 2017) uses a Wasserstein-inspired critic with a Lipschitz constraint; gradient penalties (Gulrajani et al., 2017) provide one practical approximation. StyleGAN (Karras et al., 2019) separates style controls and synthesis. GANs remain useful when fast generation matters, but mode dropping, training instability and lack of tractable likelihood remain significant concerns.

Generative moment matching networks (Li et al., 2015) instead minimize a discrepancy between sample statistics. For a positive definite kernel k, squared MMD is E k(X,X')+E k(Y,Y')-2E k(X,Y). Characteristic kernels such as Gaussian RBF distinguish distributions at the population level. Finite batches provide noisy estimates; a biased V-statistic includes diagonal self-pairs, while an unbiased U-statistic excludes them and can be negative on finite data. Kernel bandwidth determines which discrepancies are emphasized. This objective needs neither a discriminator nor an inference network, but naive pairwise computation is quadratic in batch size.

### Why adversarial optimization is not ordinary gradient descent

In supervised learning a fixed objective usually tells us whether a parameter update improves the fit. In a GAN, the discriminator is changing alongside the generator. The objective surface seen by the generator is therefore moving. The ideal discriminator theorem establishes what the optimum means, but says little about how finite neural networks reach it.

For the bilinear game min_a max_b ab, an extragradient update first predicts the next position, then evaluates the gradient at that predicted point. If the provisional point is (a-ηb,b+ηa), the corrected point is ((1-η²)a-ηb,(1-η²)b+ηa). The squared radius multiplier becomes 1-η²+η⁴, smaller than one for 0<η<1. This elementary calculation demonstrates how anticipating the opponent's movement can stabilize a game that ordinary simultaneous gradient updates destabilize. It is not a guarantee for arbitrary neural GANs.

Wasserstein learning motivates a different discrepancy. The 1-Wasserstein distance is the minimum expected transport cost over all couplings of two distributions. The Kantorovich-Rubinstein dual expresses it as a supremum of differences in expected critic values over 1-Lipschitz functions. For two point masses separated by δ, W1=|δ|, whereas their Jensen-Shannon divergence remains log 2 for any nonzero separation. This gives a geometric reason to seek a continuous training signal when distributions occupy nearly disjoint supports (Arjovsky et al., 2017). Gradient penalties are a practical way of encouraging the critic constraint, not an exact enforcement of global Lipschitzness (Gulrajani et al., 2017).

This geometry will reappear when we study transport-based generation. A GAN does not necessarily learn an optimal coupling, however. Its goal is to match the distribution of outputs; many distinct maps can achieve that. Identifying a meaningful latent correspondence requires additional assumptions or supervision.

## 9. Autoregressive models: probability through the chain rule

Every joint distribution can be factorized as p(x)=∏ᵢp(xᵢ|x₍<ᵢ₎). This is exact, with no conditional independence assumption beyond the selected representation. Logistic autoregression uses a separate linear predictor for each binary variable. Neural autoregression shares features and increases conditional expressiveness. NADE (Larochelle and Murray, 2011) accumulates a hidden preactivation as each variable is observed, enabling efficient feature reuse. RNADE extends the conditionals to mixture densities. Orderless NADE trains across variable orderings, making arbitrary-subset inference more flexible, though the order-conditioned models need not agree exactly.

```python
# Teacher-forced token likelihood, logits [B,T,V]
loss = F.cross_entropy(logits[:, :-1].reshape(-1, vocab_size),
                       tokens[:, 1:].reshape(-1))
```

The causal transformer (Vaswani et al., 2017) implements expressive shared conditionals using causal attention. Training can compute all positions in parallel because true prefixes are available. Ordinary generation is sequential because the next input depends on the previous sampled token. KV caching saves redundant attention work; speculative decoding can accelerate generation while preserving a target distribution if the acceptance algorithm is exact. Temperature and top-p change the sampling distribution and must be documented separately from model weights. Attention weights are not automatically causal relationships in the scientific sense.

### Why autoregression remains competitive

The chain rule has an important engineering property: a normalized conditional at each position ensures a normalized joint distribution without calculating a global partition function. If every conditional is normalized, summing over the last variable gives one, then summing over the penultimate variable gives one, and continuing proves normalization.

For a fixed tokenization, the negative log likelihood per token determines perplexity as exp(mean NLL). Perplexity is not directly comparable across arbitrary tokenizers because the units differ. Bits per byte or a shared tokenization can make comparisons more meaningful, though the evaluation corpus and treatment of boundaries still matter.

Sampling creates a sequential bottleneck, but sequential generation is not identical to inefficient generation. The transformer can cache prior key/value tensors rather than recomputing the complete prefix. Speculative decoding uses a cheaper proposal model and a target-model acceptance rule to verify several tokens together. Under exact correction, the samples follow the target autoregressive law, unlike heuristic truncation or temperature changes (Leviathan et al., 2023). Whether it saves time depends on acceptance rates, batching and hardware. These ideas complicate simplistic comparisons with parallel diffusion language generation: number of steps, number of token predictions and elapsed latency are different quantities.

## 10. Denoising autoencoders and generative stochastic networks

A classical denoising autoencoder learns a conditional reconstruction distribution from corrupted observations. Bengio et al. (2013) showed how alternately corrupting a state and sampling a reconstruction can define a Markov chain with the target distribution as a stationary distribution under suitable consistency and ergodicity conditions. A deterministic reconstruction alone can contract all states toward a few points, so stochasticity matters.

Walkback training exposes the denoiser to states reached by several transitions, rather than just corruptions of observed training examples. The objective can suppress spurious modes the learned chain visits. Conditional generation can sometimes be implemented by fixing observed variables and updating free variables, but an arbitrary learned transition need not yield the correct conditional distribution; check invariance assumptions for the clamped chain.

Generative stochastic networks (Bengio et al., 2014) expand the chain to include a latent state h. They learn transition dynamics rather than directly specifying a normalized joint density. This is a conceptual link to later iterative generators, not an assertion that GSNs and diffusion are identical. Diffusion usually learns time-indexed reverse transitions for a finite noise schedule; a GSN commonly relies on a stationary distribution of repeated transitions.

Approximate Bayesian computation takes a different route. It simulates observations from candidate parameters and accepts or weights them according to agreement with observed summaries. The tolerance and summary statistic define the approximation. ABC is useful when a simulator is available but likelihood is inaccessible. Modern simulation-based inference trains amortized posterior or likelihood estimators to reduce repeated simulation cost (Cranmer et al., 2020).

## 11. Normalizing flows: make density evaluation tractable

For an invertible differentiable map x=f(z) with equal-dimensional input and output,

$$\log p_X(x)=\log p_Z(f^{-1}(x))+\log|\det J_{f^{-1}}(x)|.$$

A general Jacobian determinant is expensive. NICE and RealNVP (Dinh et al., 2015, 2017) exploit coupling layers. Split z=(a,b). Leave a unchanged, transform b to b exp(s(a))+t(a). The Jacobian is triangular, its log absolute determinant is Σs(a), and inversion simply subtracts t and multiplies by exp(-s). Alternate which coordinates are changed. Glow (Kingma and Dhariwal, 2018) uses learned invertible mixing, and neural spline flows (Durkan et al., 2019) introduce flexible monotone transforms.

```python
a, b = x.chunk(2, dim=1)
s, t = conditioner(a).chunk(2, dim=1)
s = 1.5 * torch.tanh(s)
y = torch.cat([a, b * torch.exp(s) + t], dim=1)
logdet = s[:, 0]  # one transformed coordinate in this toy
```

Our six-layer affine flow trains by exact density likelihood. A unit test verifies inversion and cancellation of forward and inverse log determinants. Invertibility restricts architecture and preserves dimension; smooth bijections cannot turn a full-support continuous base into an exactly disconnected support distribution. Our Gaussian mixture has full support, though low-density bridges remain hard to model. This is one reason not to confuse visual clusters with mathematically disconnected support.

### Continuous normalizing flows and the instantaneous density equation

A continuous flow evolves x(t) by an ODE dx/dt=vθ(x,t). A small update x(t+dt)=x(t)+dt vθ(x,t) has local Jacobian I+dt J_v. Using log det(I+dt J_v)=dt tr(J_v)+O(dt²) and change of variables yields

$$\frac{d}{dt}\log p_t(x_t)=-\nabla\cdot v_\theta(x_t,t).$$

This turns density tracking into another differential equation. The network does not need to have a triangular Jacobian like RealNVP, but the numerical solver must integrate the state and divergence accurately. Computing a full Jacobian trace can be expensive in high dimensions. Hutchinson's estimator uses random vectors ε with E[εεᵀ]=I to estimate tr(J)=E[εᵀJε], often using automatic differentiation. FFJORD exploits this idea for scalable continuous density estimation (Grathwohl et al., 2019). A trace estimator introduces stochastic error and a solver introduces numerical error, so a theoretically tractable likelihood is not necessarily cheap or exact in floating-point practice.

This exposes an important distinction between continuous and discrete flows. RealNVP provides explicit inverses and log determinants for each finite layer. Continuous flows obtain flexibility through a differential equation and pay for it with integration. Flow matching changes the training procedure so it need not repeatedly solve that equation during training. It does not eliminate numerical integration at generation time.

## 12. Diffusion: turn destruction into a learning objective

Sohl-Dickstein et al. (2015) introduced an early diffusion inversion approach. Its intuition is that destroying structure is easy, while learning to undo destruction in small increments can make generation tractable. Ho et al. (2020) made denoising diffusion probabilistic models practical for high-quality image generation. Define a fixed forward chain with βₜ in (0,1), αₜ=1-βₜ and cumulative product ᾱₜ.

$$q(x_t|x_0)=\mathcal N(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I).$$

![forward noise](figures/forward_noise.png)

*Analytic forward corruption at four cumulative signal levels, not generated reverse samples.*

We can generate a corrupted observation at an arbitrary time without simulating all preceding transitions. A neural network predicts the added noise, minimizing E||ε-εθ(xₜ,t)||². The simplified objective corresponds to a reweighting of variational-bound terms, not the exact full likelihood objective. At the optimum, the predictor estimates E[ε|xₜ]. The marginal score is related by ∇ log pₜ(xₜ)=-E[ε|xₜ]/sqrt(1-ᾱₜ).

```python
idx = torch.randint(T, (len(x),))
a = abar[idx, None]
eps = torch.randn_like(x)
xt = a.sqrt()*x + (1-a).sqrt()*eps
loss = F.mse_loss(model(torch.cat([xt, idx[:,None]/(T-1)],1)), eps)
```

The reverse mean in the standard epsilon parameterization is (xₜ-βₜ εθ/sqrt(1-ᾱₜ))/sqrt(αₜ). Our sampler uses the posterior-variance schedule β̃ₜ=βₜ(1-ᾱₜ₋₁)/(1-ᾱₜ), with no added noise in the final step. Starting from standard normal is an approximation when the terminal forward distribution is not exactly Gaussian. Our 100-step schedule is chosen for this toy, not for images.

Song et al. (2021) unify score-based models through stochastic differential equations. For forward drift f and scalar diffusion coefficient g(t), the reverse-time SDE uses drift f-g²∇ log pₜ when time is integrated backward. The probability-flow ODE uses f-½g²∇ log pₜ and shares the time marginals under appropriate exact-score assumptions. Sharing marginal distributions does not mean the random trajectories coincide. DDIM (Song et al., 2021), improved noise schedules (Nichol and Dhariwal, 2021), and EDM (Karras et al., 2022) show that parameterization and numerical integration strongly influence results.

Latent diffusion (Rombach et al., 2022) reduces spatial computation by denoising compressed representations. DiT (Peebles and Xie, 2023) replaces the conventional U-Net backbone with a transformer over latent patches. Classifier-free guidance combines conditional and unconditional predictions to strengthen conditioning, usually changing the sampled distribution and trading diversity against prompt adherence. Guidance scale and solver steps are inference settings, not intrinsic model capabilities.

### Deriving the score from a denoising regression

Let Y=X+σε with independent standard Gaussian ε. Its smoothed density is pσ(y)=∫p(x)N(y;x,σ²I)dx. Differentiating the Gaussian kernel under the integral gives

$$\nabla_y\log p_\sigma(y)=\frac{\mathbb E[X|Y=y]-y}{\sigma^2}.$$

Equivalently, E[ε|Y=y]=-σ∇log pσ(y). A squared-error denoiser learns the conditional mean, so it implicitly learns the direction toward higher probability density. The relationship requires the specified Gaussian corruption; it is not a property of every arbitrary reconstruction network (Vincent, 2011; Alain and Bengio, 2014).

For DDPM, the analogous formula is sθ(x_t,t)=-εθ(x_t,t)/sqrt(1-ᾱ_t). At high noise the distribution is smooth, and at low noise it can have sharp local structure. Training at several noise levels teaches the model a family of vector fields rather than only one final density gradient. The original DDPM objective uses a simplified weighting of noise-prediction error; it is related to, but not identical to, the complete variational bound (Ho et al., 2020).

### Why reverse diffusion is not simply forward diffusion with a negative sign

Consider the forward stochastic differential equation dx=f(x,t)dt+g(t)dW. Under suitable regularity assumptions, its reverse-time SDE uses drift f-g²∇log p_t and Brownian increments defined in reverse time. When integrating from large t toward small t, dt is negative. The probability-flow ODE replaces the stochastic term with a deterministic drift f-(g²/2)∇log p_t. With exact scores and the appropriate terminal distribution, both processes have the same time marginals, despite different pathwise behavior (Song et al., 2021).

A useful implementation consequence is that a learned score can support several sampling algorithms. The stochastic sampler can correct certain errors through noise injection, while a deterministic solver may be convenient for repeatable trajectories and inversion. Neither is guaranteed to dominate when the learned field is inaccurate. A model trained with one noise schedule may also be evaluated under different time discretizations, but the parameterization must be converted consistently.

### Guidance is a distribution modification, not merely a better prompt

For exact conditional and unconditional scores, Bayes' rule gives ∇log p_t(x|c)=∇log p_t(x)+∇log p_t(c|x). A common classifier-free guidance convention uses

$$s_w=s_{uncond}+w(s_{cond}-s_{uncond}).$$

At a fixed time, this is the score of a density proportional to p_t(x|c)^w p_t(x)^{1-w}, if that expression normalizes. At w=1 it is the conditional score; w>1 sharpens the conditioning contribution. Crucially, the sequence of these modified densities need not correspond to the forward diffusion of a single endpoint distribution. Guidance may improve alignment while changing diversity and calibration (Ho and Salimans, 2022). Report the guidance setting along with the model, sampler and noise schedule.

## 13. Flow matching: learn the movement of probability

Flow matching (Lipman et al., 2023) trains a continuous normalizing flow without simulating the ODE during each training update. Consider independent pairs z~N(0,I), x~p_data, and define xₜ=(1-t)z+tx, with t uniform in [0,1]. The conditional path velocity is x-z. A network vθ(xₜ,t) regresses that velocity.

$$\mathcal L=\mathbb E_{z,x,t}\|v_θ((1-t)z+tx,t)-(x-z)\|^2.$$

The optimal regression function is the conditional mean velocity given position and time. Different paired paths can intersect, so individual straight-line training paths do not guarantee straight learned ODE trajectories. The marginal velocity satisfies a continuity equation, ∂ₜp+∇·(pv)=0, under suitable conditions. Generation solves dx/dt=vθ(x,t) from t=0 to 1.

```python
z = torch.randn_like(x)
t = torch.rand(len(x), 1)
xt = (1-t)*z + t*x
loss = F.mse_loss(velocity(torch.cat([xt,t],1)), x-z)
```

Euler sampling evaluates the vector field at the left endpoint and moves by Δt vθ. Higher-order methods such as Heun or Runge-Kutta can reduce discretization error at additional evaluations. Compare function evaluations rather than merely the number of solver steps. A better solver cannot remove error in a poorly learned field. Rectified flow (Liu et al., 2023) studies paths and couplings that can reduce curvature. Optimal-transport-based pairing is different from the independent pairing used in our lab. Consistency models (Song et al., 2023) and subsequent distillation methods train models specifically for fewer generation steps; reducing Euler steps in an ordinary flow does not implement such training.

![solver](figures/solver.png)

*Same trained flow, paired initial noise across solver budgets. Mean and population standard deviation across three runs.*

A subtle but important result: the one-step model output barely approached target centers, despite the 40-step sampler being much more successful. This is not evidence that one-step generation is impossible. It is evidence that this particular trained velocity field should not be evaluated by replacing its integrator with a single Euler step and expecting unchanged quality.

### The marginal-velocity theorem in plain language

Flow matching can be viewed as learning a conservation law. Let X_t=(1-t)Z+tX, where the endpoints are drawn under a chosen coupling. For any smooth compactly supported test function φ, differentiation gives

$$\frac{d}{dt}\mathbb E[\phi(X_t)]=\mathbb E[\nabla\phi(X_t)\cdot(X-Z)].$$

Condition on X_t and define v*(x,t)=E[X-Z|X_t=x]. The right side becomes E[∇φ(X_t)·v*(X_t,t)]. Integration by parts gives the weak form of the continuity equation. Thus the marginal field transports the intended time-dependent density when the ODE is well posed. This is the core reason a tractable conditional regression target can train a marginal flow (Lipman et al., 2023).

There is also a direct statistical decomposition. For U=X-Z and Y=(X_t,t),

$$\mathbb E\|v_\theta(Y)-U\|^2=\mathbb E\|v_\theta(Y)-\mathbb E[U|Y]\|^2+\mathbb E\|U-\mathbb E[U|Y]\|^2.$$

The second term is independent of θ. It represents irreducible ambiguity in the sampled conditional velocities. Two pairs can pass through the same intermediate location with different directions. The model must learn their conditional mean rather than reproduce each independent pair exactly. Coupling choice therefore affects the regression task even if source and target distributions remain fixed.

An instructive analytic example uses independent standard Gaussian Z and X. X_t has variance a(t)=(1-t)²+t². Gaussian conditioning gives v*(y,t)=(2t-1)y/a(t). The exact ODE solution is y_t=sqrt(a(t))y_0. The endpoints have the same distribution, but the field contracts and expands in between. A single Euler step from t=0 has v*(y,0)=-y, so it maps every point to zero! Even a perfect instantaneous field can fail dramatically under an inadequate integrator. This is a clean mathematical analogue of our measured solver experiment, without attributing its precise cause to any one source of error.

## 14. The current frontier: from iterative generation to learned transport maps

The cost of a generator depends not just on its parameter count but on the number of times those parameters must be evaluated. A 100-step sampler can invoke its neural network a hundred times per output. If the sampler requires two predictions per step for guidance, the count can double. Hardware utilization and batch sizes determine whether that arithmetic translates into elapsed latency.

### 14.1 Progressive distillation and consistency

Progressive distillation trains a student to approximate the effect of two teacher steps with one student step and repeats the procedure. Salimans and Ho (2022) demonstrate that a diffusion sampler can be progressively compressed while retaining useful image quality. The teacher's errors and distributional biases can transfer to the student. Repeated distillation also makes the overall training cost part of the comparison.

Consistency models take a different view. For a deterministic probability-flow trajectory, define a function that maps any point along that trajectory to its clean endpoint. Ideally, f(x_t,t)=f(x_s,s) when x_t and x_s belong to the same path, with a boundary condition near the clean endpoint. Training encourages this property and allows a direct endpoint prediction (Song et al., 2023). Such an objective cannot be replaced with ordinary noise prediction followed by arbitrarily large solver steps. The quantity being learned is different.

In a useful mental picture, a velocity model is a navigation instruction at a particular street corner; a consistency model predicts the destination. The former can be integrated to produce a complete route. The latter may reach the destination faster, but need not expose the same trajectory information. This distinction matters when generation is used for inverse problems or when intermediate states must obey constraints.

### 14.2 MeanFlow: learn displacement rather than local motion

Geng et al. (2025) introduce a time-averaged velocity field. Here we adopt their convention: time zero corresponds to data and time one to noise, opposite to our educational forward flow. Let z_t follow dz_t/dt=v(z_t,t), and let r<t. Define

$$u(z_t,r,t)=\frac{1}{t-r}\int_r^t v(z_\tau,\tau)d\tau.$$

By construction z_r=z_t-(t-r)u(z_t,r,t). The challenge is that the exact target integral is unavailable during training. Differentiating the displacement with respect to t while holding r fixed gives

$$v(z_t,t)=u(z_t,r,t)+(t-r)\left[J_z u\,v(z_t,t)+\partial_t u\right].$$

This identity suggests a learnable regression objective: predict uθ, and form a target from the sampled conditional instantaneous velocity and the directional derivative of the current network. The Jacobian-vector product (JVP) evaluates that derivative without materializing a full Jacobian. The original formulation stops gradients through the constructed target. At r=t the identity reduces to ordinary instantaneous-velocity regression. At sampling time a single prediction of uθ(ε,0,1) can approximate the complete displacement. Geng et al. report one-evaluation ImageNet-256 FID 3.43 in their specified setup; this is a paper-specific result, not a general guarantee.

An educational schematic of the objective, using a conditional path z_t=(1-t)x+tε, is:

```python
from torch.func import jvp

# u takes (position, earlier_time, later_time)
v_cond = eps - x
zt = (1 - t) * x + t * eps
pred, du_dt = jvp(
    u, (zt, r, t),
    (v_cond, torch.zeros_like(r), torch.ones_like(t))
)
target = (v_cond - (t - r) * du_dt).detach()
loss = (pred - target).square().mean()
```

This excerpt omits the paper's time sampling, adaptive weighting and guidance details; it is illustrative and not part of the executed benchmark. A reader implementing it should first verify the time convention and the boundary r=t. The JVP is a training cost paid to approximate a larger inference-time operation.

### 14.3 Why training direct noise-to-data regression fails

A tempting alternative is to train G(z) directly against independent data x using squared error. The optimum is E[X|Z=z]. Independence makes this E[X], a constant. On our symmetric target, that constant is zero, far from every component center. The failure is not a lack of model capacity. The pairing objective supplies no information linking an individual noise sample to an appropriate output.

Instead, consider a fixed teacher transport T(z), computed with many solver evaluations. Training G to minimize E||G(z)-T(z)||² has a coherent target for each z. With sufficient capacity and optimization, this can approximate the teacher map. It need not recover the true data distribution more accurately than the teacher. An optimal transport coupling is another way to construct informative endpoint relationships. These alternatives explain why direct regression can succeed only when the relationship being regressed is meaningful.

### 14.4 What newer research changes

Improved Mean Flows (Geng et al., 2025, revised May 2026) reformulates the MeanFlow residual around instantaneous velocity rather than treating the constructed average-velocity target as a standard fixed label. The work also explores more flexible guidance and conditioning. This matters because the original target depends on network derivatives: changing its parameterization or gradient treatment changes optimization even when the underlying mathematical identity is unchanged.

Zhao et al. (2026), in *Mean Flow Distillation* at ICML, study a teacher-student framework specific to flow models. Their analysis interprets averaging over time as a way to suppress optimization fluctuations, and their experiments include image generation and occupancy forecasting. The claims are tied to their assumptions and settings. The distinction from training MeanFlow from scratch is important: a distilled model consumes an existing trained teacher's knowledge and computation.

A complementary ICLR 2026 paper, *Joint Distillation for Fast Likelihood Evaluation and Sampling in Flow-based Models*, investigates distilling both the trajectory and accumulated divergence of a continuous flow. Fast generation alone does not make likelihood evaluation fast. If a research application needs calibrated density estimates as well as samples, the divergence integral remains an independent bottleneck. This approach is interesting precisely because it addresses both costs rather than just image quality.

### 14.5 How much data is needed to learn a flow?

Gaur et al. (2026) investigate flow-matching sample complexity without assuming a perfect empirical optimizer. Their November preprint explicitly separates approximation, statistical and optimization effects. Its theory depends on the stated regularity and model-class assumptions. The practical implication is that increasing a dataset size cannot automatically repair insufficient optimization or a restricted velocity architecture. Likewise, taking more integration steps cannot automatically repair a statistical estimation error.

One can see this separation directly in a controlled experiment. Let v be the true field, vθ a learned approximation, and let y and yθ be their exact trajectories started from the same point. If v is L-Lipschitz and the uniform field error is at most δ, the trajectory difference satisfies d||y-yθ||/dt≤L||y-yθ||+δ. Grönwall's inequality gives ||y(1)-yθ(1)||≤δ(e^L-1)/L for L>0, with limit δ at L=0. A numerical solver adds another source of error. This illustrative bound is not a statement of Gaur et al.'s theorem; it shows why regularity and field accuracy matter when translating regression error into transport error.

## 14A. How generative modeling is changing language, images and scientific computation

### 14A.1 From U-Nets to multimodal transformers

Latent diffusion (Rombach et al., 2022) moves the expensive generative process into a compressed space. Diffusion Transformers (Peebles and Xie, 2023) replace the conventional denoising backbone with transformer blocks processing latent patches. Esser et al. (2024) extend rectified-flow transformers with distinct image and text streams that exchange information, reporting improvements on conditional image synthesis. These are changes to different layers of the system: representation, probability path, and neural parameterization. They can be combined, so the labels diffusion, transformer and flow are not mutually exclusive.

A practical research ablation should keep the codec fixed when testing the denoiser, keep the denoiser fixed when comparing integration methods, and keep both fixed when assessing a guidance change. Otherwise a stronger codec or text encoder can be mistaken for a better generative objective. The same caution applies to model size and training-data differences.

### 14A.2 Can language be generated without left-to-right decoding?

A discrete diffusion process uses a categorical transition matrix Q_t with entries p(x_t=j|x_{t-1}=i). Its cumulative corruption is Q_1...Q_t. An absorbing mask state makes it possible to hide increasingly many tokens and learn to predict missing content. D3PM (Austin et al., 2021) provides a general discrete framework; LLaDA (Nie et al., 2025) investigates large-scale masked language modeling as generation. For an entire masked sequence, a model can potentially predict multiple positions at each refinement step. That does not guarantee lower latency than an autoregressive model with KV caching.

Continuous language generation takes another route. Rather than corrupting integer IDs, it corrupts vectors representing tokens. ELF (Hu et al., 2026; November revision) studies continuous flow matching in embedding space. LangFlow (Chen et al., 2026) investigates an ODE-based likelihood bound, noise scheduling and self-conditioning for continuous language diffusion. These works expose a decoder-interface problem: a good continuous density is not automatically a good distribution over discrete strings. The decoder partitions the latent space into token decisions, so small Euclidean errors may change the output token near decision boundaries. Evaluate token accuracy, sequence likelihood where meaningful, length handling, and wall-clock cost independently.

A useful experiment for readers is to generate a small vocabulary of synthetic sequences with long-range constraints, train an autoregressive baseline and a masked denoiser on the same split, then measure validity, diversity, and latency at multiple lengths. Compare full model evaluations and actual tokens processed. The present companion lab does not implement a language diffusion model; this is a proposed research extension.

### 14A.3 Conditional generation and the problem of alignment

A conditional model estimates p(x|c), but an aligned generator may target something different. For example, a reward-tilted distribution q(x|c)∝p(x|c)exp(βR(x,c)) favors higher-reward observations. When the normalizer exists, q solves the population optimization problem max_q E_q R - β^{-1}KL(q||p) for β>0. This follows by expressing the objective as a constant minus β^{-1}KL(q||q*). It formalizes the trade-off between reward and deviation from a base distribution. The result assumes an exact reward and unconstrained optimization over distributions; practical neural training is an approximation.

If the reward ignores rare but useful modes, increasing β can suppress them. A model that optimizes a learned preference score may exploit its imperfections. Measure condition satisfaction, diversity, and generalization together. The 2026 preprint *Alignment of Diffusion Model and Flow Matching for Text-to-Image Generation* investigates reward-weighted alignment for these families. Its existence does not establish that preference optimization is universally beneficial.

### 14A.4 Generation as scientific inference and control

Diffusion Policy (Chi et al., 2023) uses a conditional generative model for action sequences. Consider a robot approaching an obstacle that can be passed on either side. A deterministic squared-error controller trained on both demonstrations may predict their average and drive toward the obstacle. A multimodal conditional policy can instead sample coherent alternatives. Safety still requires closed-loop evaluation and constraints; sampling plausible actions is not proof that they are safe.

AlphaFold 3 (Abramson et al., 2024) uses diffusion in its biomolecular structure-prediction system. Here the generated object is constrained by the conditioning molecular information, and evaluation is structural rather than artistic. A useful model must satisfy domain-specific geometry and biological consistency, not merely produce visually realistic coordinates. A generated structure is a prediction requiring validation, not experimental confirmation of a molecular interaction.

Simulation-based inference similarly uses generative tools to infer parameters of a simulator when its likelihood is unavailable (Cranmer et al., 2020). An amortized conditional flow can learn an approximate posterior p(θ|x) across simulated observations. The benefit is reuse: once trained, many observations can be processed without restarting a costly inference algorithm. Its weakness is distribution shift between the simulator and reality. Simulation-based calibration, posterior predictive checks and coverage tests matter as much as the apparent precision of a single posterior.

### 14A.5 The privacy problem

Carlini et al. (2023) demonstrate that diffusion systems can reproduce particular training examples under some conditions. A visually novel-looking sample is not a certificate of privacy. Duplicates and rare examples can alter memorization behavior. A useful audit compares generated samples with both training and held-out examples using domain-appropriate distances, records the frequency of close matches, and considers the threat model. Nearest-neighbor analysis alone cannot prove that a model has not memorized sensitive information.

## 15. The implementation laboratory

All experiments run on CPU, without downloads of external datasets. The target is an equally weighted mixture of eight isotropic two-dimensional Gaussians with centers spaced around a radius-two circle and per-coordinate standard deviation .12. Each run generates 12,000 training samples and an independent 2,048-sample reference set. Five architectures train for 1,000 iterations with batches of 128 and Adam learning rate .001. The GAN performs one discriminator and one generator update per iteration. Seeds 0,1,2 govern initialization and stochastic training; data generation uses seed+1000, sampling seed+9000. Parameter counts and total compute differ, so this is not a compute-matched comparison.

Use the same target for all five methods in each seed. The VAE has a two-dimensional Gaussian latent and fixed decoder observation standard deviation .15; GAN uses a two-dimensional noise input; RealNVP has six alternating affine coupling blocks; DDPM uses 100 reverse transitions; flow matching uses 40 Euler steps in the principal comparison. All component networks use two hidden layers of width 64 and SiLU. These are simplified educational implementations, not reproductions of large published models.

We evaluate four complementary quantities: proximity, coverage, occupancy error and sliced Wasserstein distance. Proximity is the fraction of 2,048 generated observations within .36 of the nearest true center. Coverage counts centers with at least ten generated observations within that radius. Occupancy TV is half the sum of absolute differences between nearest-center frequencies and 1/8; points far from all centers still have an assignment, so occupancy alone is misleading. Sliced W1 averages one-dimensional sorted-sample absolute differences across 64 equally spaced projection directions. Lower is better, but finite reference sampling introduces variation.

![metrics](figures/metrics.png)

*Mean proximity, occupancy TV and sliced W1 with population standard deviation across three seeds.*

Recorded results:

- VAE: proximity 22.62%, coverage 8/8, occupancy TV .0352, sliced W1 .2638.
- GAN: proximity 37.29%, coverage 8/8, occupancy TV .0487, sliced W1 .1489.
- RealNVP: proximity 49.09%, coverage 8/8, occupancy TV .0719, sliced W1 .1379.
- DDPM: proximity 25.70%, coverage 8/8, occupancy TV .0675, sliced W1 .2068.
- Flow matching: proximity 36.41%, coverage 8/8, occupancy TV .0474, sliced W1 .1506.

Every model covered all eight modes in every run by this coarse threshold. None reproduced the narrow component distributions especially well. The flow with the best distance in this experiment is RealNVP, yet its occupancy error is worse than the VAE's. One metric cannot capture the entire distribution. The VAE's observation noise and chosen objective influence its dispersion; the DDPM's training budget and schedule influence denoising; the GAN's losses reflect a changing discriminator. These are plausible explanations, not isolated causal findings.

The Euler ablation uses identical initial samples within each seed. At 1,4,10,40 steps the sliced W1 means are 1.0831,.2435,.1607,.1506. One-step coverage is zero under the ten-near-sample rule, and proximity averages about .10%. Four steps already recover all eight modes. Additional computation improves the chosen error in this experiment, but there is no guarantee of monotonically improving quality in every model or solver.

![losses](figures/losses.png)

*Seed-zero training objectives. They are not directly comparable because they represent different quantities.*

Run:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python foundations.py
python lab.py --steps 1000 --seeds 0 1 2
python -m unittest -v
```

The raw JSON includes per-seed scores and occupancy frequencies. Four tests passed: inverse consistency, metric identity, output shape and diffusion schedule monotonicity. These tests establish narrow properties, not complete correctness. Try longer training, wider models, different component variances and a target with unequal mixture weights. Change the expected occupancy baseline when changing weights. Compare with the true generator sampled twice as a metric noise floor. For a stronger experiment, match wall-clock budgets, hold out a validation distribution for tuning, report intervals over more seeds, and test several target geometries. Do not choose hyperparameters using the final test metric.

### Follow the code rather than treating the repository as a black box

Open `lab.py` and begin with `data(n)`. Plot the target distribution and inspect its centers. Next read `net(a,b)`, the shared MLP constructor. It gives all five architectures a familiar building block, although they use different numbers of networks and parameters. Before training, inspect the shape of a batch and the shape of each model's output. Run the tests first so that an inversion or broadcasting mistake is not confused with a scientific result.

**Exercise 1: establish a reference noise floor.** Draw two independent batches from the true mixture and pass them to `metrics`. Even identical population distributions have nonzero empirical sliced distance at finite sample sizes. Repeat several times and report the spread. This is more informative than expecting an estimated distance of exactly zero.

**Exercise 2: inspect the VAE.** Change the fixed observation standard deviation from .15 to .05, and separately record decoder means and noisy decoder samples. The reconstruction loss rescales when the variance changes, so this is not a pure sampling ablation. Examine the KL term and held-out behavior before interpreting any change.

**Exercise 3: understand adversarial training.** Trace the gradient through the discriminator in both updates. The fake batch is detached for the discriminator update, while the generator needs the gradient through the discriminator. Print parameter-gradient norms for the generator and discriminator. Avoid interpreting a lower adversarial loss as a direct measurement of likelihood.

**Exercise 4: verify flow inverses.** Pass a batch through RealNVP's forward transformation and reverse transformation. Check the maximum absolute reconstruction error and the sum of forward and inverse log determinants. These tests are independent of whether the flow fits the data well.

**Exercise 5: distinguish training from inference.** Train a flow once and generate several outputs using identical initial noise and different solver budgets. Do not retrain between conditions. Add a midpoint or Heun sampler, accounting for its two field evaluations per step. Compare quality at equal network-evaluation counts.

**Exercise 6: design a stronger benchmark.** Introduce unequal mixture weights and a rare component. Update the expected occupancy probabilities and report per-mode recall rather than only total coverage. Repeat with more seeds, a fixed validation protocol and matched computational budgets. Ask whether the ranking changes as the modes become narrower or farther apart.

These exercises are research proposals; the recorded results describe only the original completed runs. The source code and logs are included so that any extension can be independently checked.

## 16. Evaluation is the research problem that never went away

Theis et al. (2016) warned that good samples, high likelihood and usefulness for downstream applications need not coincide. A generator trained on cats and dogs can emit convincing dogs while entirely missing cats. Visual inspection will not reliably detect missing rare modes. The original FID (Heusel et al., 2017) compares Gaussian approximations to feature distributions. Its feature encoder, finite-sample estimation, preprocessing and Gaussian approximation all influence rankings. Precision and recall (Sajjadi et al., 2018; Kynkäänniemi et al., 2019) attempt to separate quality and coverage, though definitions and estimators differ. Stein et al. (2023) document discrepancies between common metrics and human judgments. Jayasumana et al. (2024) propose CLIP-feature MMD as an alternative to FID, not a universal replacement for human or task-specific evaluation.

Likelihood comparisons also require care. If y=ax in d dimensions, log p_Y(y)=log p_X(x)-d log|a|. Rescaling changes density without improving a distributional model. Compare the same observed variable representation, including dequantization conventions and bits-per-dimension calculation. A variational lower bound and an estimated exact log likelihood are not the same quantity. An underestimated partition function inflates estimated likelihood. Report the estimator, computational budget and uncertainty.

Research opportunities:

- **Rare modes:** design benchmarks with known, strongly unequal component frequencies. Measure recall at fixed sample counts and quantify uncertainty in rare-mode estimates. Test whether guidance or distillation disproportionately removes rare modes.
- **Sampling budgets:** measure quality versus network evaluations, latency, memory and energy. Compare a trained few-step model with a many-step model under its intended solver, rather than conflating distillation with naive step reduction.
- **Latent codecs:** measure reconstruction, downstream semantic consistency and generative quality jointly. Ask which details become irrecoverable after compression.
- **Likelihood versus usefulness:** use controlled inverse problems or planning tasks. Compare calibrated posterior probabilities, sample diversity and decision loss; one ranking may not transfer across applications.
- **Scientific constraints:** measure conservation-law violations or geometric validity separately from visual fidelity. A plausible sample is not necessarily a physically feasible prediction.
- **Generalization:** design held-out combinations of factors and distinguish interpolation, extrapolation and copying. Audit the dataset and avoid treating nearest-neighbor novelty as a privacy guarantee.
- **Fair comparisons:** run fixed-data, matched-budget evaluations across architectures, with preregistered metrics and a validation protocol. Publish unsuccessful runs and seed sensitivity.

## Conclusion

The history of generative modeling is a history of changing computational compromises. Boltzmann machines learned relative energies but struggled with normalization. RBMs simplified conditionals. VAEs amortized inference. GANs avoided likelihood evaluation. Autoregressive models factorized probability into predictable conditionals. Normalizing flows made transformations invertible. Diffusion learned a sequence of reverse noise transitions. Flow matching learned the motion of probability itself.

None eliminated every difficulty. Each moved the difficulty somewhere else. That is the most useful lesson for an engineer or researcher deciding which model to implement: first decide which operations must be accurate and affordable, then choose an architecture and learning objective that make those operations possible.

## References and further reading

- Goodfellow, Bengio and Courville (2016). [Deep Learning](https://www.deeplearningbook.org/).
- Ackley, Hinton and Sejnowski (1985). [A learning algorithm for Boltzmann machines](https://doi.org/10.1016/S0364-0213(85)80012-4).
- Hinton (2002). [Training products of experts by minimizing contrastive divergence](https://doi.org/10.1162/089976602760128018).
- Hinton, Osindero and Teh (2006). [A fast learning algorithm for deep belief nets](https://doi.org/10.1162/neco.2006.18.7.1527).
- Salakhutdinov and Hinton (2009). [Deep Boltzmann machines](https://proceedings.mlr.press/v5/salakhutdinov09a.html).
- Tieleman (2008). [Training restricted Boltzmann machines using approximations to the likelihood gradient](https://doi.org/10.1145/1390156.1390290).
- Lee et al. (2009). [Convolutional deep belief networks](https://doi.org/10.1145/1553374.1553453).
- Williams (1992). [Simple statistical gradient-following algorithms](https://doi.org/10.1007/BF00992696).
- Dayan et al. (1995). [The Helmholtz machine](https://doi.org/10.1162/neco.1995.7.5.889).
- Kingma and Welling (2014). [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114).
- Rezende, Mohamed and Wierstra (2014). [Stochastic backpropagation](https://arxiv.org/abs/1401.4082).
- Burda, Grosse and Salakhutdinov (2016). [Importance Weighted Autoencoders](https://arxiv.org/abs/1509.00519).
- Jang et al. (2017). [Categorical Reparameterization with Gumbel-Softmax](https://arxiv.org/abs/1611.01144).
- van den Oord et al. (2017). [Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937).
- Goodfellow et al. (2014). [Generative Adversarial Nets](https://arxiv.org/abs/1406.2661).
- Arjovsky et al. (2017). [Wasserstein GAN](https://arxiv.org/abs/1701.07875).
- Gulrajani et al. (2017). [Improved Training of Wasserstein GANs](https://arxiv.org/abs/1704.00028).
- Karras et al. (2019). [A Style-Based Generator Architecture](https://arxiv.org/abs/1812.04948).
- Li et al. (2015). [Generative Moment Matching Networks](https://arxiv.org/abs/1502.02761).
- Gretton et al. (2012). [A Kernel Two-Sample Test](https://www.jmlr.org/papers/v13/gretton12a.html).
- Larochelle and Murray (2011). [The Neural Autoregressive Distribution Estimator](https://proceedings.mlr.press/v15/larochelle11a.html).
- Uria et al. (2013). [RNADE](https://arxiv.org/abs/1306.0186).
- Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Bengio et al. (2013). [Generalized Denoising Auto-Encoders as Generative Models](https://arxiv.org/abs/1305.6663).
- Bengio et al. (2014). [Deep Generative Stochastic Networks Trainable by Backprop](https://arxiv.org/abs/1306.1091).
- Cranmer et al. (2020). [The frontier of simulation-based inference](https://doi.org/10.1073/pnas.1912789117).
- Dinh et al. (2015). [NICE](https://arxiv.org/abs/1410.8516).
- Dinh et al. (2017). [Density Estimation Using Real NVP](https://arxiv.org/abs/1605.08803).
- Kingma and Dhariwal (2018). [Glow](https://arxiv.org/abs/1807.03039).
- Durkan et al. (2019). [Neural Spline Flows](https://arxiv.org/abs/1906.04032).
- Sohl-Dickstein et al. (2015). [Deep Unsupervised Learning using Nonequilibrium Thermodynamics](https://arxiv.org/abs/1503.03585).
- Ho et al. (2020). [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239).
- Song et al. (2021). [Score-Based Generative Modeling through SDEs](https://arxiv.org/abs/2011.13456).
- Song et al. (2021). [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502).
- Nichol and Dhariwal (2021). [Improved DDPM](https://arxiv.org/abs/2102.09672).
- Karras et al. (2022). [Elucidating the Design Space of Diffusion-Based Generative Models](https://arxiv.org/abs/2206.00364).
- Rombach et al. (2022). [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752).
- Peebles and Xie (2023). [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748).
- Ho and Salimans (2022). [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598).
- Lipman et al. (2023). [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747).
- Liu et al. (2023). [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/abs/2209.03003).
- Song et al. (2023). [Consistency Models](https://arxiv.org/abs/2303.01469).
- Geng et al. (2025). [Mean Flows for One-step Generative Modeling](https://arxiv.org/abs/2505.13447).
- Austin et al. (2021). [Structured Denoising Diffusion Models in Discrete State-Spaces](https://arxiv.org/abs/2107.03006).
- Nie et al. (2025). [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992).
- Chi et al. (2023). [Diffusion Policy](https://arxiv.org/abs/2303.04137).
- Abramson et al. (2024). [Accurate structure prediction of biomolecular interactions with AlphaFold 3](https://doi.org/10.1038/s41586-024-07487-w).
- Carlini et al. (2023). [Extracting Training Data from Diffusion Models](https://arxiv.org/abs/2301.13188).
- Theis et al. (2016). [A Note on the Evaluation of Generative Models](https://arxiv.org/abs/1511.01844).
- Heusel et al. (2017). [GANs Trained by a Two Time-Scale Update Rule](https://arxiv.org/abs/1706.08500).
- Sajjadi et al. (2018). [Assessing Generative Models via Precision and Recall](https://proceedings.neurips.cc/paper/2018/hash/f7696a9b362ac5a51c3dc8f098b73923-Abstract.html).
- Kynkäänniemi et al. (2019). [Improved Precision and Recall Metric](https://arxiv.org/abs/1904.06991).
- Stein et al. (2023). [Exposing flaws of generative model evaluation metrics](https://proceedings.neurips.cc/paper_files/paper/2023/hash/0bc795afae289ed465a65a3b4b1f4eb7-Abstract.html).
- Jayasumana et al. (2024). [Rethinking FID](https://research.google/pubs/rethinking-fid-towards-a-better-evaluation-metric-for-image-generation/).
- [Alignment of Diffusion Model and Flow Matching for Text-to-Image Generation (2026)](https://arxiv.org/abs/2602.00413).
- [A Unified Measure-Theoretic View of Diffusion, Score-Based, and Flow Matching Generative Models (2026)](https://arxiv.org/abs/2605.06829).

- Alemi et al. (2018). [Fixing a Broken ELBO](https://proceedings.mlr.press/v80/alemi18a.html).
- Rainforth et al. (2018). [Tighter Variational Bounds are Not Necessarily Better](https://proceedings.mlr.press/v80/rainforth18b.html).
- Grathwohl et al. (2019). [FFJORD: Free-form Continuous Dynamics for Scalable Reversible Generative Models](https://arxiv.org/abs/1810.01367).
- Vincent (2011). [A Connection Between Score Matching and Denoising Autoencoders](https://doi.org/10.1162/NECO_a_00142).
- Alain and Bengio (2014). [What Regularized Auto-Encoders Learn from the Data-Generating Distribution](https://jmlr.org/papers/v15/alain14a.html).
- Leviathan et al. (2023). [Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html).
- Salimans and Ho (2022). [Progressive Distillation for Fast Sampling of Diffusion Models](https://arxiv.org/abs/2202.00512).
- Esser et al. (2024). [Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](https://proceedings.mlr.press/v235/esser24a.html).
- Geng et al. (2025; revised May 2026). [Improved Mean Flows: On the Challenges of Fastforward Generative Models](https://arxiv.org/abs/2512.02012).
- Zhao et al. (2026). [Mean Flow Distillation: Robust and Stable Distillation for Flow Matching Models](https://proceedings.mlr.press/v306/zhao26bx.html).
- Gaur et al. (2026). [Generative Modeling with Continuous Flows: Sample Complexity of Flow Matching](https://arxiv.org/abs/2611.01559).
- ICLR (2026). [Joint Distillation for Fast Likelihood Evaluation and Sampling in Flow-based Models](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4a8244cd160c6862ff144e14322c32bb-Abstract-Conference.html).
- Hu et al. (2026). [ELF: Embedded Language Flows](https://arxiv.org/abs/2605.10938).
- Chen et al. (2026). [LangFlow: Continuous Diffusion Rivals Discrete in Language Modeling](https://arxiv.org/abs/2604.11748).

*Editorial note: Selected primary-paper methodology sections, abstracts and publication records were consulted for this edition. The foundational bibliography is a reading list, not a claim that every full paper was freshly read. All original experiments are small-scale and their logs are included. AI-assisted draft and code should be reviewed by the author before publication.*
