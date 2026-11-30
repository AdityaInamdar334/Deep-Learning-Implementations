# I Gave an AI 64 Pixels. Another Got Just 8 Numbers. Then I Added Noise.

*From a century-old mathematical technique to Stable Diffusion and LLM interpretability: the science of what neural networks should remember, forget, and reconstruct.*

What if giving a classifier less information made it more reliable? I trained several neural networks to reconstruct handwritten digits without using their class labels. Then I froze the networks and trained separate linear classifiers to recognize digits from their representations.

One classifier received all 64 original pixel values. Another received only eight numbers from a denoising autoencoder.

On clean images, the original pixels gave 97.78% classification accuracy. Then I added noise. At the highest tested noise level, accuracy collapsed to 20.89%, while the eight-dimensional denoising representation achieved 59.04%.

And there was another surprise: principal component analysis (PCA), whose origins date back more than a century, achieved 66.44% with eight coordinates.

Preserving every pixel was not the same as preserving useful information. But learning a representation with a neural network was not automatically better than a classical projection either.

This tension connects the classical autoencoder literature (Goodfellow et al., 2016; Vincent et al., 2008) to modern latent diffusion (Rombach et al., 2022), sparse dictionaries for interpretability (Gao et al., 2024), and representation autoencoders (Zheng et al., 2025). What should a neural network remember, and what should it forget?

**[Insert Figure 1: probe_accuracy.png here]**

*Figure 1. Original experiment B: frozen linear-probe accuracy across four Gaussian corruption strengths. Three initialization seeds for neural models, one fixed stratified split; PCA and raw pixels are deterministic baselines.*

## Abstract

This article reviews deterministic, regularized, stochastic and discrete autoencoders, connecting classical representation learning to contemporary generative modeling and interpretability. Two CPU experiments evaluate reconstruction, robustness and frozen-feature utility on the scikit-learn digits dataset. Experiment A compares four neural objectives and two baselines; experiment B compares four parameter-matched eight-dimensional neural encoders against PCA and raw pixels. The results demonstrate an objective-dependent trade-off in this dataset, not universal superiority of neural compression. Recent research further motivates separating reconstruction, semantic fidelity, latent geometry and causal utility. The companion repository includes code, per-seed results and figures. The literature coverage is selective through November 30, 2026.

## Table of contents

1. What is an autoencoder?
2. The connection to PCA
3. Capacity and the identity problem
4. Sparse autoencoders
5. Denoising and score matching
6. Manifolds and contractive autoencoders
7. Predictive sparse decomposition
8. Stochastic encoders and variational autoencoders
9. Discrete representations and learned compression
10. Masked autoencoders and self-supervised learning
11. Diffusion in latent space
12. Sparse autoencoders for language-model interpretability
13. Representation autoencoders and recent research
14. Reproducing the experiment
15. Engineering applications and limitations
16. New experiment: frozen representations and robustness
17. Conclusion and references

## Follow along: build your own autoencoder laboratory

The companion notebook `guided_lab.ipynb` turns this investigation into seven sequential lessons. Run each cell before moving to the next. Begin with the identity baseline and PCA, build an encoder and decoder, train four matched reconstruction objectives, inspect images, and evaluate frozen representations. The final lesson implements a small variational autoencoder with a two-dimensional latent space and generates samples from its prior.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install jupyterlab
jupyter lab guided_lab.ipynb
```

You can also run `python guided_lab.py` without Jupyter. The guided run uses one initialization seed for convenience; the full research scripts `lab.py` and `probe.py` retain the original three-seed protocols. The VAE is a separate teaching demonstration. Do not confuse its outputs with the original comparison. Each lesson includes an exercise; use a validation partition for tuning rather than selecting settings on the reported test data. In the executed guided run, the single-seed denoising model achieved 41.11% accuracy at noise σ=0.50 versus 44.89% for the clean autoencoder, illustrating initialization sensitivity rather than reproducing the ranking of the original three-seed means. The VAE posterior-mean reconstruction MSE was 0.04125 and its mean KL was 3.93 nats. These are separate educational measurements.

## 1. What is an autoencoder?

Let x be a vector of d observed values. An encoder f maps it to a representation h with k coordinates. A decoder g maps that representation back to the original input space.

```
x ∈ R^d → encoder f → h ∈ R^k → decoder g → r ∈ R^d
```

The reconstruction is r = g(f(x)). For continuous inputs, a common objective is:

```
L = E[ ||x − g(f(x))||² / d ]
```

The expectation is over examples from the training distribution. The division by d converts squared Euclidean error into mean squared error per input coordinate. The parameters of both networks are updated using gradients of this loss.

No human-assigned class labels are required. The target comes from the input itself, making this a form of self-supervised learning. However, the objective does not explicitly ask the latent representation to separate classes, identify objects, or preserve information useful for another task.

An encoder is not automatically a compressor in the information-theoretic sense. Eight floating-point coordinates can be stored in 32 bytes at FP32; 64 uint8 pixels occupy 64 bytes. The actual ratio depends on numerical representation, metadata, and whether decoder weights must also be transmitted. A latent dimension is not a bit rate.

Here is a small neural implementation:

```python
import torch
from torch import nn

encoder = nn.Sequential(
    nn.Linear(64, 64), nn.Tanh(),
    nn.Linear(64, 8), nn.ReLU(),
)
decoder = nn.Sequential(
    nn.Linear(8, 64), nn.ReLU(),
    nn.Linear(64, 64), nn.Sigmoid(),
)
x = torch.rand(16, 64)
h = encoder(x)       # [16, 8]
r = decoder(h)       # [16, 64]
loss = (r - x).square().mean()
loss.backward()
```

The sigmoid decoder constrains reconstructed pixels to the interval from zero to one. The choice is appropriate for our normalized digits, but is not a requirement for autoencoders in general. Standardized continuous features may instead benefit from linear output units.

## 2. Why a linear autoencoder resembles PCA

The classical result is formalized by Baldi and Hornik (1989): under linear mappings and squared-error reconstruction, an optimal projection spans the principal subspace. This is a statement about the optimum, not a guarantee for arbitrary nonlinear networks or finite training runs.

Long before deep networks became popular, principal component analysis provided a way to discover low-dimensional structure in high-dimensional observations.

Suppose our training matrix X contains n centered examples, each with d features. The empirical covariance is C = XᵀX/n. PCA finds k orthonormal directions capturing as much variance as possible. Write these directions as the columns of U, with shape d × k.

```
h = Uᵀx
r = Uh = UUᵀx
```

The expected squared reconstruction error is the sum of the covariance eigenvalues corresponding to discarded directions. If the eigenvalues are ordered from largest to smallest, keeping the first k minimizes linear projection error.

A linear autoencoder with encoder W and decoder V minimizes the same kind of squared error, with reconstruction VWx. The product has rank at most k. At a global optimum, it can represent the principal subspace. This does not imply that individual hidden coordinates are identical to PCA components: invertible changes of basis in the latent space can be canceled by the decoder.

The centering and linearity assumptions matter. A nonlinear autoencoder is not generally equivalent to PCA. Nor does gradient descent guarantee a global optimum for an arbitrary neural architecture.

In 2006, Hinton and Salakhutdinov demonstrated deep nonlinear dimensionality reduction using a narrow central representation and layerwise pretraining. The historical importance was showing that a neural reconstruction objective could learn useful nonlinear structure beyond a linear projection (Hinton & Salakhutdinov, 2006).

Modern optimization often makes direct end-to-end training practical. Layerwise pretraining remains historically important, rather than a universal requirement.

Our experiment uses PCA as a deliberately strong baseline:

```python
from sklearn.decomposition import PCA

pca = PCA(n_components=8).fit(train)
reconstructed = pca.inverse_transform(pca.transform(test))
```

PCA is fitted only on the training partition. Fitting on the entire dataset would leak information from the held-out examples into the learned projection.

### A useful geometric derivation: why PCA is hard to beat

Let X be a centered data matrix with n observations and d features. Its singular value decomposition is X = UΣVᵀ. The best rank-k approximation in Frobenius norm is obtained by retaining the first k singular directions. This is the Eckart–Young result. The corresponding reconstruction error is the sum of the squared discarded singular values, divided by n × d if we report per-coordinate MSE.

A linear autoencoder with a k-dimensional bottleneck can express a rank-k transformation. At a global optimum of the squared-error objective it can recover the principal subspace, under the usual centered-data assumptions. Its individual encoder coordinates need not be the orthonormal principal components: multiplying the latent representation by an invertible matrix and compensating in the decoder produces the same output. Reconstruction cannot identify a unique basis.

This ambiguity foreshadows a modern interpretability problem. Even when a reconstruction is excellent, the coordinates used to achieve it need not correspond to meaningful individual concepts. Nonlinearity increases expressiveness without removing this ambiguity. A nonlinear network also introduces optimization error, finite-sample estimation error and hyperparameter sensitivity. PCA avoids iterative neural training entirely. That is why the baseline in our experiment matters.

## 3. Why capacity alone cannot guarantee useful features

An undercomplete autoencoder has k smaller than d. An overcomplete autoencoder has k larger than d. Neither property alone establishes that its representation is meaningful.

With sufficient capacity, even a narrow nonlinear network can memorize finite training examples. A hypothetical encoder could assign each training example a unique scalar and the decoder could memorize the corresponding example. This is a conceptual counterexample, not a claim that normal training inevitably produces such a solution.

An unconstrained wide autoencoder has an even easier solution: identity. If f(x) = x and g(h) = h, reconstruction loss vanishes everywhere, without discovering any distinctive structure of the training distribution.

The useful question is not simply how small the code is. It is what constraints force the network to exploit statistical regularities.

Depth can make both encoder and decoder more expressive, but expressivity can help reconstruction or memorization. A well-designed validation protocol and objective are therefore essential. A large decoder may also reconstruct plausible details from a weak latent representation, which complicates interpreting reconstruction scores as measures of what the encoder knows.

Regularized autoencoders resolve this tension by imposing additional preferences on the representation or by changing the task itself.

## 4. Sparse autoencoders: more dimensions, fewer active features

Instead of requiring eight coordinates, imagine allowing 96 coordinates for a 64-dimensional input but discouraging the model from activating many at once.

A common objective is:

```
L = reconstruction_MSE + λ × mean(|h|)
```

The L1 term penalizes activation magnitude. With ReLU activations, some coordinates can be exactly zero. Sparsity is a property of activations on particular inputs, not necessarily a property of the weight matrices.

```python
h = encoder(x)
reconstruction = decoder(h)
loss = (reconstruction - x).square().mean()
loss = loss + 0.005 * h.abs().mean()
```

A useful probabilistic interpretation comes from a latent-variable model with a Laplace prior. For one latent coordinate, p(h) = (λ/2) exp(−λ|h|). Its negative log-density is λ|h| plus a constant. An L1 penalty can therefore arise from a preference for small latent values in a joint model p(x,h) = p(h)p(x|h).

This is distinct from putting a prior on model parameters. It is also not automatically exact marginal maximum likelihood: integrating over all possible latent values is different from selecting one inferred code. The deterministic encoder supplies an approximate inference mechanism.

There is an important scaling ambiguity. Multiplying latent values by a small constant and dividing decoder weights by that constant may preserve reconstruction while shrinking the activation penalty. Dictionary normalization, tied weights or other scale constraints can address this. Our educational sparse model does not enforce such constraints and should not be interpreted as a rigorous sparse dictionary-learning benchmark.

In our experiment, approximately 46.95% of its latent activations were zero on the test set. This is an observation about this specific model, not evidence that it recovered independent semantic concepts. Its 96-coordinate code also gives it substantially greater capacity than the eight-coordinate models.

## 5. Denoising: learn what the signal should have looked like

A conventional autoencoder receives a clean input x and tries to reproduce x. A denoising autoencoder receives a corrupted input y and predicts x.

```
y = corruption(x)
h = f(y)
r = g(h)
L = mean((r − x)²)
```

Vincent et al. (2008, 2010) established denoising as a practical approach to learning representations, rather than merely an image-restoration trick. The underlying challenge is recovering information from statistical dependencies among observed features.

For a squared-error objective, the optimal reconstruction at a given y is the conditional expectation E[X|Y=y]. This follows by expanding the conditional squared error around the conditional mean. The residual cross term vanishes, leaving a nonnegative penalty for deviating from the mean.

That result explains both the power and limitations of denoising. If several clean images could plausibly produce the same observation, averaging their possibilities minimizes expected squared error. It can also produce blurry predictions.

```python
noisy = (x + 0.3 * torch.randn_like(x)).clamp(0, 1)
reconstruction = decoder(encoder(noisy))
loss = (reconstruction - x).square().mean()
```

The noise is generated again each training batch. The target remains clean. The clamp models bounded image intensities; it also means this specific experiment is not an exact instance of the unbounded Gaussian theory below.

### The hidden connection to probability density

Suppose Y = X + ε, where ε is independent Gaussian noise with covariance σ²I. Let pσ(y) denote the density of corrupted observations. Differentiating the Gaussian convolution under suitable regularity conditions gives:

```
∇y log pσ(y) = (E[X|Y=y] − y) / σ²
```

Consequently, for an optimal squared-error denoiser r*(y):

```
r*(y) − y = σ² ∇y log pσ(y)
```

This exact identity applies to additive Gaussian corruption without clipping and the optimal conditional-mean estimator. The vector on the right is called the score of the noisy density. It describes the direction in which log probability increases locally. Under suitable smoothness conditions the noisy score approaches the clean score as noise tends to zero.

This is a more precise statement than saying any autoencoder's residual is a score. A finite, imperfectly trained model may not define a conservative vector field at all. Alain and Bengio (2014) and Vincent (2011) develop connections between regularized reconstruction, score estimation, and density learning.

Why is this useful? Computing a density's normalization constant can be hard, while learning its gradient can provide a route to sampling and generative modeling. This historical connection is particularly relevant to modern score-based diffusion models, even though a single fixed-noise denoiser is not a complete diffusion model.

## 6. Manifolds and contractive autoencoders

Consider an image of an object that rotates continuously. The observed pixel vector may contain thousands of dimensions, while the variation in this example is controlled by a single angle. As the angle changes, the pixel vectors trace a curved path through a high-dimensional space.

This motivates the manifold hypothesis: some important variations of real data can be described by fewer degrees of freedom than the ambient feature dimension. Real datasets may contain multiple intersecting or disconnected structures, noise, and changing intrinsic dimension, so this remains a modeling assumption rather than a universal theorem.

Locally, a smooth manifold resembles a tangent plane. Variations along tangent directions correspond to changes that remain near the data distribution. Variations perpendicular to it may be less meaningful.

Denoising encourages the reconstruction map to resist perturbations. Contractive autoencoders explicitly penalize sensitivity in the encoder (Rifai et al., 2011):

```
J(x)[i,j] = ∂h_i / ∂x_j
L = reconstruction_MSE + λ ||J(x)||²_F
```

The Jacobian has shape k × d. Its squared Frobenius norm is the sum of squared partial derivatives. Shrinking the norm encourages nearby inputs to have nearby representations.

But a completely constant encoder would also have zero Jacobian. Reconstruction prevents that solution from being useful when examples vary. These objectives compete, favoring sensitivity to variations needed for reconstruction and insensitivity to other perturbations.

The singular vectors of J can help characterize sensitive directions in input space. A small Frobenius penalty does not guarantee every singular value is below one, and the network need not be contractive everywhere.

For a single sigmoid layer with weights W, the Jacobian is diag(h × (1−h))W. For a deep network, explicitly constructing the entire Jacobian can be costly. We instead use a stochastic estimator in our lab. For a random vector v with independent entries of −1 or +1:

```
E[ ||Jᵀv||² ] = ||J||²_F
```

```python
x = x.detach().requires_grad_(True)
h = encoder(x)
v = torch.randint(0, 2, h.shape).float() * 2 - 1
jtv = torch.autograd.grad(
    (h * v).sum(), x, create_graph=True
)[0]
penalty = jtv.square().sum(dim=1).mean()
loss = (decoder(h) - x).square().mean() + 0.001 * penalty
```

The estimator avoids materializing the full Jacobian. It introduces sampling variance and requires differentiating through a gradient computation. Our model uses no batch-coupled layers, so the per-example interpretation is valid. Decoder rescaling remains a limitation, as in sparse autoencoders.

A local geometric method such as nearest-neighbor graph embedding can also estimate tangent directions, but it may require many samples to cover a complicated manifold. Parametric networks can reuse learned structure across distant input regions. They do not automatically solve the problem of generalization to unseen transformations.

### A practical Jacobian estimator for deep encoders

An encoder mapping d inputs to k features has a k × d Jacobian J. Materializing that matrix for every example can become expensive. A random vector v with independent Rademacher entries (each equal to +1 or −1 with equal probability) satisfies E[vvᵀ] = I. Consequently E[||Jᵀv||²] = ||J||²_F. We can estimate the contractive penalty using a vector-Jacobian product instead of computing each derivative separately.

```python
import torch

def jacobian_penalty(encoder, x):
    x = x.detach().requires_grad_(True)
    h = encoder(x)
    v = torch.empty_like(h).bernoulli_(0.5).mul_(2).sub_(1)
    jtv, = torch.autograd.grad((h * v).sum(), x, create_graph=True)
    return jtv.square().sum(dim=1).mean()
```

The example assumes an encoder that processes examples independently and returns a matrix of features. Batch-dependent layers can invalidate the simple per-example interpretation. The random estimator is unbiased for the squared Frobenius norm under these assumptions, but a single draw has variance. The regularizer also requires differentiating through a gradient, which increases training memory and cost. Our companion lab uses a stochastic Jacobian penalty; this explanatory snippet is not an additional benchmark.

A subtle failure mode is scale degeneracy: multiplying encoder outputs by a small constant and increasing decoder gain can reduce the penalty without producing invariance in the reconstruction. Decoder normalization, tied weights or suitable weight constraints are therefore important when comparing contractive objectives.

## 7. Predictive sparse decomposition: learning to infer a representation

Sparse coding traditionally solves a separate optimization problem for each input. With a dictionary D, a typical objective is:

```
h* = argmin_h ||x − Dh||² + λ ||h||₁
```

This can be expensive at inference time. Predictive sparse decomposition combines iterative sparse inference with a learned predictor f(x). Its training objective includes three terms:

```
||x − g(h)||² + λ ||h||₁ + γ ||h − f(x)||²
```

During training, the latent code h is optimized along with model parameters. The encoder predicts a good starting point and the final term encourages the inferred code to remain close to the encoder prediction. At deployment, the encoder can supply a fast approximation without repeating the complete iterative procedure.

The idea connects to amortized inference: learn a reusable function that approximates solutions to many related inference problems. It is another route from classical sparse modeling toward learned latent-variable systems. Our lab does not implement PSD, but its distinction between optimizing a code and learning a code-producing function is important for understanding later generative models.

## 8. Stochastic encoders and variational autoencoders

A deterministic autoencoder maps every input to one latent vector. A stochastic encoder instead defines a conditional distribution q(z|x). A decoder may similarly define p(x|z).

Choosing a decoder likelihood determines the reconstruction objective. A Gaussian with fixed variance produces squared error up to a constant and scale factor. A Bernoulli likelihood gives binary cross-entropy for binary observations. Categorical outputs can use a softmax likelihood. These assumptions matter: a decoder that emits independent pixel distributions given z does not explicitly model all residual pixel correlations.

Ordinary autoencoders do not necessarily organize their latent space so that random samples decode into realistic observations. The encoder and decoder also need not be conditionals of one coherent joint probability distribution.

Kingma and Welling (2014) introduced a practical variational framework for learning continuous latent-variable models. Define a prior p(z), a decoder pθ(x|z), and an approximate posterior qφ(z|x). The evidence lower bound is:

```
ELBO = E_q[log pθ(x|z)] − KL(qφ(z|x) || p(z))
```

This follows from writing the log marginal likelihood as the ELBO plus the nonnegative KL divergence between the approximate and true posterior. The first term rewards reconstruction likelihood. The second discourages approximate posterior distributions that diverge excessively from the prior.

For a diagonal Gaussian posterior and standard normal prior, the KL divergence is available in closed form:

```
KL = 0.5 × sum(μ² + exp(logvar) − 1 − logvar)
```

The encoder predicts μ and log variance, then a differentiable reparameterization samples z:

```python
def sample_latent(mu, logvar):
    return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(dim=-1)
```

Randomness is moved into the noise variable so gradients can flow through the Gaussian parameters. The complete objective must combine consistently scaled likelihood and KL terms; mixing pixel-mean reconstruction with latent-sum KL without considering scale can drastically change training behavior.

A β-VAE (Higgins et al., 2017) adjusts the relative weight of KL regularization. Stronger regularization can favor more factorized representations under some conditions but may harm reconstruction. Unsupervised disentanglement is not guaranteed. Powerful decoders may ignore z entirely, a phenomenon known as posterior collapse.

### Why the ELBO can hide a bad representation

Define the aggregated posterior q(z) = ∫ q(z|x)p_data(x) dx. Adding and subtracting log q(z) inside the average KL term yields

```
E_x KL(q(z|x) || p(z)) = I_q(X;Z) + KL(q(z) || p(z))
```

The first term measures mutual information under the joint distribution induced by the encoder and data. The second measures mismatch between aggregated latent codes and the sampling prior. Thus the KL penalty charges the model for transmitting information as well as for prior mismatch. A decoder that predicts observations well without z can reduce its objective by discarding the code. Alemi et al. (2018) analyze this issue using rate-distortion curves; equal ELBO values can conceal substantially different representations.

For implementation, log reconstruction and KL separately, report active latent dimensions, and compare reconstructions with unconditional samples. A useful diagnostic is to replace z with independent prior samples or permute codes across inputs. If reconstruction barely changes, the decoder may be ignoring the encoded information. These are diagnostic suggestions, not a validated universal test of collapse.

The key innovation is not merely adding noise to a bottleneck. It is defining an explicit probabilistic model and training an inference network together with a generator.

## 9. Discrete representations and actual compression

A continuous latent vector is useful for many tasks, but digital storage and autoregressive token models often require discrete symbols.

VQ-VAE (van den Oord et al., 2017) replaces the continuous encoder output with the nearest vector from a learned codebook. If the codebook contains K entries, the index can be represented using ceil(log₂ K) bits under fixed-length coding.

```python
# z: [batch, latent_dim], codebook: [K, latent_dim]
dist = torch.cdist(z, codebook)
index = dist.argmin(dim=-1)
zq = codebook[index]
z_st = z + (zq - z).detach()
```

The last line uses a straight-through gradient estimator. A full implementation also needs codebook updates and a commitment objective. Without those mechanisms, this snippet is not a trainable VQ-VAE.

Codebook utilization matters. If a few entries receive almost every assignment, the nominal vocabulary may be large while effective capacity is small. Later visual tokenizers explore residual quantization, scalar quantization, and alternative codebook geometries to improve this trade-off.

Learned image compression adds a further requirement: the encoded representation must actually be transmitted. Rate-distortion learning balances reconstruction quality against the estimated coding rate:

```
L = distortion + λ × expected_bits
```

An entropy model predicts symbol probabilities so common symbols can be encoded efficiently. This differs from simply shrinking the hidden dimension. A codec should report actual bitstreams or clearly labeled rate estimates, decoding latency, and distortion on held-out data.

### Rate, distortion and the difference between a latent and a file

For a learned codec, the central objective is often written as R + λD, where R is expected code length and D is reconstruction distortion. Ballé et al. (2017) demonstrated end-to-end learned image compression using a learned transform, quantization and entropy modeling. Unlike a bottleneck dimension alone, this formulation accounts for the number of bits used by the representation.

Suppose a tokenizer emits 256 indices into a dictionary of 1,024 entries. A fixed-length representation needs 10 bits per index, or 2,560 bits before metadata. Entropy coding may reduce that cost if indices are nonuniform or predictable from context. A decoder must still have access to the same codebook and model parameters.

The distortion metric changes what the codec preserves. Pixel MSE penalizes coordinate-level errors; perceptual features emphasize similarities in a learned representation. Adversarial objectives can encourage realistic textures but may synthesize details absent from the original. Blau and Michaeli (2018) formalized a perception–distortion trade-off, explaining why perceptually realistic reconstructions need not minimize pixel distortion.

For archival, scientific or medical imaging, plausible-looking reconstructions cannot substitute for faithful measurements. For creative generation, realism can be more important than recovering an exact source. These applications should not share an evaluation protocol merely because both use an encoder and decoder.

Finite scalar quantization (Mentzer et al., 2024) offers another alternative to learned vector codebooks. It quantizes a small number of scalar coordinates into predefined levels, whose Cartesian product forms the implicit codebook. This reduces the need to maintain and update a large learned dictionary. It does not remove the need to evaluate code utilization, reconstruction fidelity and the predictability of tokens under a downstream generative prior.

## 10. Masked autoencoders and self-supervised learning

Denoising also suggests a different corruption process: remove parts of the input rather than adding noise everywhere.

Masked Autoencoders (He et al., 2022) apply this principle to images using a vision transformer. An image is divided into patches; a large fraction is masked. The encoder processes visible patches and a lightweight decoder attempts to reconstruct missing pixel information.

Processing only visible patches reduces encoder computation relative to encoding all patches, though total runtime depends on implementation and decoder overhead. A high masking ratio makes direct copying impossible and encourages the model to exploit image structure.

For example, a 224 × 224 image divided into 16 × 16 patches has 196 patches. Masking 75% leaves 49 visible patches. The encoder must learn contextual relationships that help recover the rest.

Not all masked modeling methods reconstruct raw pixels. Some predict discrete tokens or latent representations. BERT's masked token prediction is related in spirit but uses a different architecture and prediction target. Joint-embedding predictive systems go further by predicting representations rather than directly reconstructing the input. These differences are substantive: what a network predicts determines which variations it is encouraged to represent.

## 11. Why diffusion models operate in autoencoder latent space

A high-resolution image contains many pixel values. Repeatedly evaluating a large generative network over this space can be expensive. Latent diffusion (Rombach et al., 2022) separates image representation from generative modeling.

```
Image → encoder → latent z
Noise ↔ diffusion process in latent space
Generated latent → decoder → generated image
```

For example, a 512 × 512 RGB image contains 786,432 scalar values. A hypothetical latent grid of 64 × 64 × 4 contains 16,384, a 48-fold reduction in scalar count. That ratio does not directly establish a 48-fold reduction in compute or memory; architecture, channel widths, attention, numerical precision and intermediate activations also matter.

A diffusion model learns to reverse progressive corruption, often by predicting injected noise or a related target at many noise levels. In a standard formulation:

```
z_t = sqrt(ᾱ_t) z_0 + sqrt(1 − ᾱ_t) ε
```

where ε is standard Gaussian noise and ᾱ_t controls how much signal remains. Unlike the single-level denoising autoencoder, the model conditions on time or noise level and is used with a sampling procedure that traverses noise levels.

Diffusion Transformers (Peebles & Xie, 2023) apply transformer blocks to latent patches. The autoencoder determines which image information is retained before the generative model learns its distribution. If the first stage systematically loses tiny text or fine details, the second stage cannot be expected to recover them faithfully from the latent alone.

This explains why improving the tokenizer can be as important as scaling the generative network. Reconstruction fidelity, semantic structure, ease of modeling the latent distribution, and computational cost can pull in different directions.

## 12. Sparse autoencoders inside large language models

Classical sparse autoencoders learn features from raw inputs. Modern mechanistic interpretability often applies them to activations of a frozen neural network instead.

Suppose a transformer residual-stream vector has d dimensions. A sparse autoencoder maps it into m feature activations, often with m far greater than d, then reconstructs the original residual stream through a learned dictionary.

```
a = ReLU(W_enc (x − b_dec) + b_enc)
x_hat = W_dec a + b_dec
```

The motivation is that a model may represent many more useful features than it has individual neurons. Several features can share directions in activation space, a phenomenon investigated under the name superposition. Sparse dictionary learning attempts to separate some of these features by exploiting the fact that relatively few may be active at a time.

OpenAI's Gao et al. (2024) explored TopK sparse autoencoders, which retain the k largest activations, and reported training a 16-million-latent autoencoder on GPT-4 activations using 40 billion tokens. This is a reported research scale, not a claim that every learned latent corresponds to a clean concept.

```python
def topk_relu(h, k):
    values, indices = h.relu().topk(k, dim=-1)
    return torch.zeros_like(h).scatter(-1, indices, values)
```

This imposes at most k positive activations per example. BatchTopK instead allocates an activation budget across examples in a batch, allowing varying sparsity per example (Bussmann et al., 2024). Other designs adjust activation thresholds, separate magnitude estimation from feature selection, or train nested dictionaries at several widths.

What makes an SAE useful? Low reconstruction error is only one criterion. Researchers also inspect feature activation examples, test whether intervention changes model behavior, measure dead features, and compare downstream performance with simpler baselines. Feature splitting, correlated latents, and unstable interpretations are open issues.

### Feature recovery is not proof of reasoning

Chanin et al. (2024) describe feature absorption: a dictionary can fail to represent a general concept consistently when related specific concepts absorb some of its activations. Rajamanoharan et al. (2024) study thresholded JumpReLU activations to improve reconstruction at a given sparsity. Neither intervention establishes that a dictionary recovers a uniquely correct set of causal features.

Ma et al. (2026, ICML) tested reasoning-related SAE features across 22 configurations. Depending on the setting, 45–90% of selected candidates responded to insertion of a few associated tokens into non-reasoning text. The result motivates counterfactual controls: hold the reasoning operation fixed while changing vocabulary, then hold vocabulary fixed while changing the operation. A feature that responds to the word “therefore” need not represent logical inference.

Yin et al. (2026, November 19 revision) propose Rational Sparse Autoencoders, replacing a fixed activation rule with a trainable rational nonlinearity. They report improved reconstruction at matched sparsity across three language models. This is evidence for improving the reconstruction-sparsity trade-off, not proof of improved causal interpretation. A direct next experiment would evaluate the upgraded dictionaries with SAEBench (Karvonen et al., 2025) and the token controls of Ma et al. (2026).

A sparse autoencoder is an instrument for studying representations, not a guaranteed explanation of everything the language model computes. Recent work on low-rank SAE encoders (2026) also investigates reducing the computational cost of very wide dictionaries, highlighting an engineering constraint that does not disappear merely because activations are sparse.

### Why modern sparse autoencoders need more than an L1 penalty

A standard ReLU sparse autoencoder penalizes activation magnitude. For a fixed reconstruction contribution, L1 regularization tends to shrink nonzero coefficients. This can create a tension between identifying whether a feature is present and estimating its strength. Gated SAEs separate these roles; JumpReLU models use learned activation thresholds; TopK keeps a specified number of the largest activations. BatchTopK allows a shared activation budget across examples instead of forcing each example to use exactly the same count.

Consider a sentence containing several independent concepts and a second sentence containing only one. A fixed per-token feature budget might be insufficient for the first and wasteful for the second. AdaptiveK (ACL Findings 2026) investigates allocating the number of active features according to input complexity. The important experimental question is not whether a flexible budget sounds reasonable, but whether it improves downstream evaluation at a comparable average sparsity and compute budget.

### Why the dictionary itself is becoming a research problem

An ordinary sparse decoder treats each feature as a single direction. But a concept can be represented by several related degrees of freedom. Subspace-Aware Sparse Autoencoders (SASA, June 2026 preprint) investigate this mismatch using groups of decoder directions, selecting groups sparsely and regularizing their effective dimensionality. A feature group can then represent a subspace rather than a single vector. That creates another evaluation challenge: a useful group may have multiple equivalent internal bases, so individual coordinates should not automatically be interpreted in isolation.

Expander Sparse Autoencoders (July 2026 preprint) investigate sparse connectivity in the dictionary itself. If a conventional decoder maps m latent features to d activation coordinates, it needs d × m weights. A dictionary that permits only q connections per feature requires q × m stored trainable entries, ignoring indexing overhead. This can reduce parameter cost, but realized speed depends on sparse kernel support, memory access and hardware. A reduction in weight count is not an observed latency improvement.

Low-rank SAE research published in November 2026 attacks encoder cost from a different direction. Factorizing a dense m × d encoder as A × B with rank r changes the idealized weight count from md to r(m+d). For d=4096, m=65536 and r=256, that is approximately 268 million versus 17.8 million encoder weights. These are analytical illustrative counts, not reported benchmark results. The decoder and activations still consume resources, and the factorization restricts representational capacity.

### When two SAEs disagree, which one should we trust?

A dictionary can achieve low reconstruction error while recovering different features from another independently trained dictionary. Work on feature consistency published at ACL 2026 proposes matching dictionary directions across runs and measuring their correlations. This matters because a feature that appears only under one initialization may be a less reliable scientific object than a feature recovered repeatedly. Consistency alone is still not proof of semantic validity or causal importance.

SAEBench (Karvonen et al., 2025) broadens evaluation beyond reconstruction through multiple downstream tasks. The October 2026 survey *Sparse Autoencoders for Mechanistic Interpretability in NLP* similarly distinguishes recovering features, interpreting them and using them to explain or influence model behavior. A useful engineering evaluation should therefore compare reconstruction and language-model loss recovery, feature consistency, intervention specificity and simple baselines. An intervention that changes a model's output does not by itself demonstrate that the original model naturally used that feature in the same way.

## 13. Representation autoencoders: the frontier in 2025 and 2026

Traditional image-generation autoencoders generally learn representations primarily through reconstruction and associated regularization. But the vision community has developed powerful pretrained encoders using self-supervised or image-text objectives. Why discard their representations and train a different latent space from scratch for generation?

Zheng et al. (2025, ICLR 2026) investigated this question in Diffusion Transformers with Representation Autoencoders. Their RAE pairs a frozen pretrained visual encoder, such as DINO or SigLIP, with a trained image decoder. The diffusion model learns to generate those representations.

The advantage is that the first-stage latent space can contain rich visual semantics already learned during pretraining. The difficulty is that such representations can have high channel dimensionality and may discard details considered unimportant by the original encoder objective. A denoising model operating in that space must also be configured for its dimensionality and noise behavior.

The authors explore width, dimension-dependent noise schedules and decoder noise augmentation. These are empirical engineering choices supported by their experiments, not universal requirements for every representation encoder.

Research in 2026 extends this direction:

- **Scaling Text-to-Image Diffusion Transformers with Representation Autoencoders** investigates larger data and model scales, comparing representation-based latents against a FLUX VAE across diffusion transformer sizes from 0.5B to 9.8B parameters. It reports that data composition matters for specific reconstruction domains and that some earlier architectural additions become less important at scale.
- **RPiAE** investigates semantic alignment alongside trainable representation-based tokenization for generation and editing. Its authors report improved results in their evaluated settings; these are preprint claims rather than universal rankings.
- **DecQ** investigates adding detail-oriented queries to improve reconstruction and generation when frozen representation encoders omit fine visual information.
- **VQRAE**, published at CVPR 2026, explores continuous representations for understanding and discrete tokens for visual generation within a shared tokenizer.
- **Semantic Auto-encoder**, also presented at CVPR 2026, investigates a latent representation that serves understanding and generation by retaining semantic and geometric information.

These projects are not simply making the original autoencoder larger. They revisit the definition of a useful representation. A representation suitable for classification may discard texture; one suitable for exact reconstruction may devote substantial capacity to details that do not help recognition. Unified visual models need to negotiate both demands.

The research landscape described here is a selected literature review, not an exhaustive survey of every 2026 preprint. The central open question is whether a single representation can simultaneously provide efficient compression, accurate generation, semantic understanding and easy probabilistic modeling.

### The hidden cost of a diffusion tokenizer: spatial compression versus channel width

Consider a 512 × 512 RGB image. It contains 786,432 scalar pixel values. An illustrative tokenizer with spatial compression factor f=8 and four latent channels produces a 64 × 64 × 4 tensor containing 16,384 values. A tokenizer with f=32 and 32 channels produces a 16 × 16 × 32 tensor containing 8,192 values.

The token count for a transformer depends on its patchification strategy. With one token per spatial position, the two grids produce 4,096 and 256 tokens respectively. Dense attention has a quadratic dependence on token count, so its attention-pair count falls by 256× in this example. This is not an end-to-end speedup: channel projections, feedforward blocks, decoder cost, memory layout and attention kernels all matter. Nor is the number of latent values an actual compressed bit rate.

Chen et al. (2025, ICLR) investigated deep compression autoencoders (DC-AE) to make high-resolution diffusion more efficient. Their reported comparison on 512 × 512 ImageNet with UViT-H and H100 hardware showed 19.1× inference and 17.9× training speedups against an SD-VAE-f8 configuration. Those numbers belong to that published setup, not every diffusion model. The conceptual lesson is that the tokenizer determines the amount and organization of computation demanded from the generator.

DC-SAE (September 2026 preprint) explores combining strong compression with semantically structured representations. It reports 29.79 dB PSNR and generation FID of 3.37 on its 512 × 512 ImageNet setup at 32× spatial compression. The result is promising, but a fair comparison must hold resolution, model scale, training data, evaluation protocol and sampling budget in view. PSNR describes reconstruction distortion, whereas generation FID evaluates distributions of generated images; they cannot be substituted for one another.

### Should the autoencoder be frozen or trained with the generator?

The conventional latent diffusion pipeline trains a tokenizer first, then freezes it during diffusion training. This stabilizes the target distribution. If the encoder changes continuously, the diffusion model must chase a moving latent distribution. Optimizing the encoder solely to simplify the diffusion objective can even encourage collapsed representations.

Leng et al. (2025) studied this question in REPA-E. Their approach uses alignment to pretrained representations to enable joint adaptation of the VAE and diffusion transformer. Rather than assuming that reconstruction alone yields the ideal latent, joint optimization can incorporate the needs of the generator while maintaining a representation anchor. The challenge is to balance reconstruction, alignment, and generative modeling without sacrificing information that the decoder needs.

A schematic training objective is:

```
L_total = L_reconstruction + λ_align L_alignment + λ_gen L_generation
```

This is a conceptual decomposition, not a reproduction of the paper's exact implementation. The terms may operate at different layers and require different update rules. An engineer must monitor latent variance and covariance, reconstruction quality, downstream generation quality, and the gradient flow between components. Training the components together is useful only if it improves the complete system under comparable budgets.

### When the decoder becomes a generative model itself

A deterministic decoder trained with MSE estimates a conditional mean. When many plausible images share a latent representation, averaging those possibilities can blur high-frequency detail. A probabilistic decoder can instead sample from p(x | z), representing the uncertainty rather than collapsing it into one mean.

DiTo (2025) investigates diffusion autoencoders as scalable image tokenizers. The decoder is trained as a conditional generative process, rather than only a deterministic mapping from a code to pixels. This connects modern tokenizers back to the stochastic encoders and decoders described in Chapter 14. The trade-off is that generating an image from its latent can require more decoder computation, and the reconstructed fine details need not exactly match the source.

The distinction becomes critical when benchmarking. A strong generative decoder might produce beautiful samples from a lossy latent while being unsuitable for an application that must preserve exact text, small objects or individual measurements. VTBench (AACL 2026) explicitly investigates visual tokenizers across reconstruction, detail retention and text retention. This is a useful direction because aggregate image metrics can obscure failures in small but important regions.

### Video tokenizers add another dimension to the problem

A video is not just a collection of independent images. Adjacent frames contain redundant background information, but motion, occlusion and scene changes require temporal representations. An image tokenizer applied independently to every frame misses an opportunity to model temporal redundancy.

VideoMAETok (Tong & Tuytelaars, 2026, ICML) explores masked-autoencoder training for video tokenization, using visible spatiotemporal tokens and latent corruption to support downstream diffusion modeling. Masking can make the representation learner exploit temporal context instead of memorizing every pixel. It also creates failure modes for rapid motion and temporally fine details, which should be evaluated separately from framewise quality.

SweetTok (Tan et al., 2025, ICCV) investigates discrete video tokenization with separate spatial and temporal queries. Both approaches emphasize that token allocation should reflect the structure of the signal. Compressing all frames equally is not necessarily the most efficient use of a finite token budget.

For a video generation system, measure temporal consistency, motion fidelity, reconstruction of scene cuts, decoder latency and generated video quality. A good image reconstruction score does not establish good video generation performance.

### November 2026: the geometry of reconstruction versus generation

Du et al. (2026, November 18 revision) investigate why incorporating shallower encoder features can improve RAE reconstruction while hurting generation. Their hypothesis concerns the metric imposed by the encoder and the sensitivity of the decoder, rather than simply the amount of detail in the latent. Their preprint reports guided FID of 0.984 on ImageNet-256 after aligning diffusion coordinates in the studied configuration (80 epochs). This is a paper-specific result, not a comparable score against every generator.

A simple derivation makes the issue concrete. For a differentiable decoder g, a small perturbation δ in a latent vector z gives

```
g(z + δ) ≈ g(z) + J_g(z) δ
||g(z + δ) − g(z)||² ≈ δᵀ J_g(z)ᵀ J_g(z) δ
```

Here J_g has shape [output dimensions, latent dimensions]. The matrix G = J_gᵀ J_g induces a local metric on latent perturbations. Two errors with the same Euclidean norm may cause very different pixel distortions if their directions correspond to different singular values of J_g. For example, along singular directions with values 10 and 0.1, the same latent perturbation magnitude produces squared output errors differing by a factor of 10,000, in the local linear approximation.

If δ has zero mean and covariance Σ, the expected local squared output error is tr(GΣ). Isotropic noise in latent space therefore need not be isotropic in decoded image space. This is a mathematical illustration of why aligning coordinates or regularizing decoder sensitivity can be valuable. It does not reproduce the paper's training procedure. Importantly, G can be singular, and whitening or inversion must be regularized; there is no guarantee of a globally flat metric for a nonlinear decoder.

Tong et al. (2026) also show that conclusions from small-scale RAE training do not necessarily persist at larger scales: their text-to-image comparison finds dimension-aware noise scheduling remains important while some additional architectural components offer little benefit at scale. Together these works suggest evaluating representation geometry and generator optimization jointly instead of choosing a tokenizer solely from clean reconstruction quality.

### A research agenda for the next generation of autoencoders

The studies above converge on four competing goals: preserve the observations, encode semantic structure, make the latent distribution easy to model, and reduce computation. A single reconstruction loss cannot tell us whether all four goals have been met. The next experiment for a researcher should vary one property of the latent space while holding the generator and budget fixed. Compare equal token counts, equal latent scalar counts and equal compute in separate experiments, because those constraints are not equivalent.

A useful ablation would compare a reconstruction-trained tokenizer, a frozen semantic encoder with a trained decoder, and an aligned jointly trained tokenizer. Report reconstruction PSNR and perceptual error, frozen-feature linear-probe accuracy, generation FID, small-text accuracy, training throughput and decoder latency. Use a held-out evaluation set and multiple seeds. Such a study would directly investigate the question posed by our opening experiment: which information is worth keeping, given the downstream purpose?

This agenda is proposed work, not an experiment performed for this article.

## 14. Experiment A: Reproducing our reconstruction investigation

**[Insert Figure 2: errors.png here]**

*Figure 2. Original experiment A: held-out clean and corrupted pixel MSE; three seeds for neural models, differing capacity for the wide sparse model.*

The companion lab uses the scikit-learn digits dataset, which contains 1,797 grayscale images of size 8 × 8. Each pixel is divided by 16 to normalize intensity to [0,1]. We hold out 25% of examples using a fixed split seed of 42. The 450 held-out examples are never used for parameter updates.

Four neural configurations are trained for 65 epochs with Adam, learning rate 0.003, batch size 128, and seeds 0, 1 and 2. The bottleneck, denoising and contractive networks have identical architectures. The sparse model uses 96 latent coordinates rather than eight. The noise test uses the same independently generated Gaussian perturbations with standard deviation 0.3, followed by clipping, for every model.

The training loop is deliberately ordinary:

```python
for epoch in range(65):
    for idx in torch.randperm(len(train_tensor)).split(128):
        x = train_tensor[idx]
        optimizer.zero_grad()
        h = encoder(x)
        r = decoder(h)
        loss = (r - x).square().mean()
        loss.backward()
        optimizer.step()
```

The full script adds the corruption, sparsity and Jacobian penalties discussed above. It writes raw per-seed results, mean metrics and PNG figures. It runs on CPU without downloading a pretrained model.

### Results on clean inputs

The identity baseline obtains zero loss because it returns its input unchanged. Among learned models, PCA achieves 0.02403, the bottleneck autoencoder 0.02471, the denoising model 0.02750, the sparse model 0.00492 and the contractive model 0.03313.

The fact that PCA beats our bottleneck network is worth keeping. Nonlinear architectures can represent more complex functions, but this does not guarantee better solutions under a particular training budget, latent activation or architecture. Our network uses ReLU in its bottleneck and sigmoid outputs; these design choices constrain its representation differently from PCA.

### Results on corrupted inputs

The identity baseline has MSE 0.05221. PCA achieves 0.03273; the bottleneck network 0.04253; denoising 0.03250; sparse 0.03761; contractive 0.03869.

Denoising reduces error relative to the same bottleneck architecture by approximately 23.6%. It also improves on the identity baseline by about 37.7%. But its advantage over PCA is small, and our experiment does not establish a statistically robust superiority over PCA. Denoising training slightly worsens clean reconstruction relative to the ordinary bottleneck model, revealing the trade-off rather than hiding it.

**[Insert Figure 3: reconstructions.png here]**

*Figure 3. Eight held-out images, their corrupted observations, and reconstructions from the four neural models trained with seed 0. These examples illustrate behavior; the full held-out MSE is the quantitative measure.*

### What to investigate next

A more extensive study should tune hyperparameters on a separate validation split, compare matched parameter counts, measure performance across several corruption strengths and distributions, constrain decoder scale, and assess feature usefulness through downstream linear probes. Experiment A uses one split, three initialization seeds, one noise level and fixed configurations. Experiment B below extends it with frozen classification probes and a noise sweep. Neither measures LLM feature interpretability or generative sampling quality.

To reproduce the experiment, extract the companion archive and run:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python lab.py
```

## 15. What should engineers actually use autoencoders for?

For dimensionality reduction, start with PCA. It is inexpensive, offers a strong baseline and provides an interpretable variance decomposition. Try nonlinear autoencoders when there is evidence that the data structure or downstream task needs them.

For denoising and missing-data recovery, match the training corruption to the failures encountered in deployment. A model trained with independent Gaussian noise may not be robust to structured occlusion, sensor drift or adversarial perturbations. Measure performance on separately collected corrupted examples when possible.

For anomaly detection, reconstruction error can be a useful score if the model reconstructs typical examples better than unusual ones. But an expressive autoencoder may also reconstruct anomalies accurately. Choose thresholds on validation data, report false-positive and false-negative rates, and compare with simple statistical and distance-based methods.

For retrieval, low-dimensional or binary codes can make nearest-neighbor search cheaper. Semantic hashing (Salakhutdinov & Hinton, 2009) uses binary representations to index related examples. A reconstruction objective alone does not guarantee that Hamming distances match semantic relevance; evaluate retrieval using appropriate labeled or behavioral relevance judgments.

For generative modeling, a plain deterministic autoencoder is insufficient unless you also have a credible way to sample plausible latents. VAEs, learned discrete priors, and latent diffusion provide different approaches to that problem. Their evaluation should distinguish reconstruction fidelity from quality and diversity of unconditional or conditional samples.

For interpretability, use sparse dictionaries as hypotheses about features. Validate them through activation examples, counterexamples and causal interventions. Avoid assuming that a single feature name captures all its behavior.

## 16. Experiment B: Does a better reconstruction create a better representation?

The first experiment measures pixel recovery. It cannot establish whether the learned codes preserve information useful for recognizing a digit. To test this separately, we train a second suite of models and freeze every encoder before fitting a supervised linear probe. This follows the general logic of evaluating frozen features rather than fine-tuning the whole encoder (He et al., 2022).

### Research questions and protocol

We ask whether denoising improves robustness relative to a clean reconstruction objective, and whether pixel error and classification accuracy rank representations identically. We use 1,797 digits, a stratified 75/25 split (seed 42), 1,347 training examples and 450 held-out examples. This is a different split from experiment A and the results must not be pooled. No labels enter autoencoder training; labels enter the downstream probe and stratified split only.

All four neural models share the architecture 64 → 64 → 8 → 64 → 64, with Tanh, ReLU and sigmoid activations as in the script. They have 9,416 trainable parameters each (including biases). They train for 65 epochs using Adam, learning rate 0.003 and batches of up to 128, with seeds 0, 1 and 2. We compare clean reconstruction, Gaussian denoising (σ=0.3), L1-regularized sparse reconstruction (coefficient 0.005), and random masking (30% of input coordinates independently removed). The masked model is a small dense denoising-style model inspired by masked reconstruction, not a reproduction of the vision-transformer MAE.

PCA uses eight components fitted on the training data; the original pixel baseline retains 64 dimensions. All probes use StandardScaler and logistic regression with C=1, fitted on clean training representations. All models receive the same fixed held-out Gaussian noise tensor scaled by σ in {0, 0.15, 0.30, 0.50}, then clipped to [0,1]. The evaluator measures reconstruction MSE against clean targets and classifier accuracy against held-out labels. We report means across three seeds, not confidence intervals across independent datasets.

### Implementation: frozen probes

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

with torch.no_grad():
    z_train = encoder(train_tensor).numpy()
    z_test = encoder(noisy_test_tensor).numpy()

probe = make_pipeline(
    StandardScaler(),
    LogisticRegression(C=1, max_iter=2000),
)
probe.fit(z_train, train_labels)
accuracy = probe.score(z_test, test_labels)
```

The full executable `probe.py` includes data preparation, training, evaluation and plots. The scaler must be fitted only on the training representations; fitting it on test codes would contaminate the evaluation. A linear probe measures accessible class information under a particular classifier, not the total mutual information between code and label.

### Results

- **PCA:** clean accuracy 89.78%; accuracy at σ=0.50 66.44%; clean MSE 0.02455; MSE at σ=0.50 0.04444.
- **Pixels:** clean accuracy 97.78%; accuracy at σ=0.50 20.89%; clean MSE 0.00000; MSE at σ=0.50 0.11821.
- **Clean AE:** clean accuracy 88.30%; accuracy at σ=0.50 47.93%; clean MSE 0.02009; MSE at σ=0.50 0.06210.
- **Denoising AE:** clean accuracy 81.19%; accuracy at σ=0.50 59.04%; clean MSE 0.03102; MSE at σ=0.50 0.04576.
- **Sparse AE (8):** clean accuracy 59.41%; accuracy at σ=0.50 32.30%; clean MSE 0.04372; MSE at σ=0.50 0.06970.
- **Masked AE:** clean accuracy 84.37%; accuracy at σ=0.50 35.93%; clean MSE 0.02814; MSE at σ=0.50 0.06850.

**[Insert Figure 4: probe_mse.png here]**

*Figure 4. Experiment B: pixel MSE versus Gaussian noise strength for matched neural bottlenecks and two baselines.*

The denoising model trades clean classification accuracy for greater robustness than the ordinary neural encoder at high noise. PCA performs better than both on the high-noise classification task. The raw pixels perform best on clean images but worst on the highest tested corruption. The narrow sparse encoder underperforms the other learned encoders under these fixed settings; this is not evidence that sparsity is intrinsically harmful. In experiment A, the sparse model had 96 latent coordinates, whereas here it has eight. Comparing those two results cannot isolate the effect of width because the data splits also differ.

The original pixels contain all information in the observed image, so a deterministic encoder cannot create new information about its label. Formally, for a fixed encoder and the Markov chain Y → X → Z, the data-processing inequality gives I(Y;Z) ≤ I(Y;X). Why then can the probe improve? Because its finite-data decision rule is not the Bayes-optimal classifier over pixels. A representation can suppress nuisance directions, change the geometry seen by the classifier, and induce a more useful bias. This is not a contradiction of information theory.

### Limitations and follow-up tests

The training and test data share the same dataset, not independent acquisition sources. Gaussian noise is synthetic; clipped intensities change the noise distribution. We did not tune hyperparameters on a separate validation split. The regularization coefficient and training schedule are fixed for this educational comparison, and different choices may change the ranking. Three seeds capture some initialization variation but do not establish statistical significance. A rigorous follow-up would use nested validation, multiple splits, additional corruption types, a matched-width overcomplete comparison, and paired bootstrap intervals over held-out examples. Do not tune models on the reported test results.

Run `python probe.py` from the companion directory to reproduce this experiment. The results file records each seed and noise level, enabling readers to inspect the variation hidden by the means.

## Conclusion

Autoencoders began with an apparently trivial task: reproduce an input. Their value came from making the trivial solution unavailable or undesirable.

A narrow bottleneck favors compact representations. Sparsity favors selective activation. Denoising favors predictable structure under corruption. Contraction favors local stability. Variational inference connects reconstruction to a generative probability model. Discrete codes make symbolic modeling and actual compression possible. Representation autoencoders connect learned semantics to modern image generation.

Each objective defines a different answer to the question of what information matters. Our own experiment illustrates why reconstruction scores alone cannot answer that question: perfect copying is useless for denoising, and a more complicated neural architecture does not automatically beat PCA.

The important thing to remember when designing an autoencoder is not merely how to build an encoder and decoder. It is deciding what the network should be allowed to forget, and designing an evaluation that tells us whether it forgot the right things.

## References and further reading

Additional references verified or used in this revision:

- Baldi, P., & Hornik, K. (1989). Neural networks and principal component analysis: Learning from examples without local minima. *Neural Networks*, 2(1), 53–58. https://doi.org/10.1016/0893-6080(89)90014-2
- Higgins, I., et al. (2017). beta-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework. ICLR. https://openreview.net/forum?id=Sy2fzU9gl
- Alemi, A. A., et al. (2018). Fixing a Broken ELBO. ICML. https://arxiv.org/abs/1711.00464
- Chanin, D., et al. (2024). A is for Absorption: Studying Feature Splitting and Absorption in Sparse Autoencoders. https://arxiv.org/abs/2409.14507
- Rajamanoharan, S., et al. (2024). Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders. https://arxiv.org/abs/2407.14435
- Ma, G., Liang, Z., Chen, I. Y., & Sojoudi, S. (2026). Do Sparse Autoencoders Identify Reasoning Features in Language Models? ICML. https://proceedings.mlr.press/v306/ma26v.html
- Yin, N., Tang, M., Townsend, A., & Yu, Y. (2026). Rational Sparse Autoencoder. Preprint, v4. https://arxiv.org/abs/2606.14990v4
- Du, H., et al. (2026). Rethinking the Reconstruction-Generation Gap in Representation Autoencoders. Preprint, v4. https://arxiv.org/abs/2609.31620v4

Foundational and previously included references:

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 14. MIT Press. https://www.deeplearningbook.org/contents/autoencoders.html
- Hinton, G. E., & Salakhutdinov, R. R. (2006). Reducing the dimensionality of data with neural networks. *Science*. https://doi.org/10.1126/science.1127647
- Vincent, P., Larochelle, H., Bengio, Y., & Manzagol, P.-A. (2008). Extracting and composing robust features with denoising autoencoders. ICML. https://doi.org/10.1145/1390156.1390294
- Vincent, P., et al. (2010). Stacked denoising autoencoders. JMLR. https://www.jmlr.org/papers/v11/vincent10a.html
- Rifai, S., Vincent, P., Muller, X., Glorot, X., & Bengio, Y. (2011). Contractive auto-encoders: Explicit invariance during feature extraction. ICML. https://icml.cc/2011/papers/455_icmlpaper.pdf
- Vincent, P. (2011). A connection between score matching and denoising autoencoders. Neural Computation. https://doi.org/10.1162/NECO_a_00142
- Alain, G., & Bengio, Y. (2014). What regularized auto-encoders learn from the data-generating distribution. JMLR. https://jmlr.org/papers/v15/alain14a.html
- Kavukcuoglu, K., Ranzato, M., & LeCun, Y. (2008). Fast inference in sparse coding algorithms with applications to object recognition. https://arxiv.org/abs/1010.3467
- Salakhutdinov, R., & Hinton, G. (2009). Semantic hashing. International Journal of Approximate Reasoning. https://doi.org/10.1016/j.ijar.2008.11.006
- Kingma, D. P., & Welling, M. (2014). Auto-encoding variational Bayes. ICLR. https://arxiv.org/abs/1312.6114
- van den Oord, A., Vinyals, O., & Kavukcuoglu, K. (2017). Neural discrete representation learning. NeurIPS. https://arxiv.org/abs/1711.00937
- He, K., et al. (2022). Masked autoencoders are scalable vision learners. CVPR. https://arxiv.org/abs/2111.06377
- Rombach, R., et al. (2022). High-resolution image synthesis with latent diffusion models. CVPR. https://arxiv.org/abs/2112.10752
- Peebles, W., & Xie, S. (2023). Scalable diffusion models with transformers. ICCV. https://arxiv.org/abs/2212.09748
- Gao, L., et al. (2024). Scaling and evaluating sparse autoencoders. https://arxiv.org/abs/2406.04093
- Bussmann, B., Leask, P., & Nanda, N. (2024). BatchTopK sparse autoencoders. https://arxiv.org/abs/2412.06410
- Zheng, B., Ma, N., Tong, S., & Xie, S. (2025). Diffusion transformers with representation autoencoders. ICLR 2026. https://arxiv.org/abs/2510.11690
- Tong, S., et al. (2026). Scaling text-to-image diffusion transformers with representation autoencoders. Preprint. https://arxiv.org/abs/2601.16208
- RPiAE: A representation-pivoted autoencoder enhancing both image generation and editing (2026). Preprint. https://arxiv.org/abs/2603.19206
- Wang, T., et al. (2026). DecQ: Detail-condensing queries for enhanced reconstruction and generation in representation autoencoders. Preprint. https://arxiv.org/abs/2605.22777
- Du, S., et al. (2026). VQRAE: Representation quantization autoencoders for multimodal understanding, generation and reconstruction. CVPR. https://openaccess.thecvf.com/content/CVPR2026/html/Du_VQRAE_Representation_Quantization_Autoencoders_for_Multimodal_Understanding_Generation_and_Reconstruction_CVPR_2026_paper.html
- Li, X., et al. (2026). Unified latent space for understanding and generation via semantic auto-encoder. CVPR. https://openaccess.thecvf.com/content/CVPR2026/html/Li_Unified_Latent_Space_for_Understanding_and_Generation_via_Semantic_Auto-encoder_CVPR_2026_paper.html
- Low-rank sparse autoencoders: Unifying efficiency and geometric regularization for large language model interpretability (2026). Information Sciences. https://www.sciencedirect.com/science/article/pii/S0020025526006997

- Ballé, J., Laparra, V., & Simoncelli, E. P. (2017). End-to-end optimized image compression. ICLR. https://arxiv.org/abs/1611.01704
- Blau, Y., & Michaeli, T. (2018). The perception-distortion tradeoff. CVPR. https://arxiv.org/abs/1711.06077
- Mentzer, F., et al. (2024). Finite scalar quantization: VQ-VAE made simple. ICLR. https://arxiv.org/abs/2309.15505
- Chen, J., et al. (2025). Deep compression autoencoder for efficient high-resolution diffusion models. ICLR. https://arxiv.org/abs/2410.10733
- Leng, X., et al. (2025). REPA-E: Unlocking VAE for end-to-end tuning of latent diffusion transformers. ICCV. https://openaccess.thecvf.com/content/ICCV2025/html/Leng_REPA-E_Unlocking_VAE_for_End-to-End_Tuning_of_Latent_Diffusion_Transformers_ICCV_2025_paper.html
- Diffusion autoencoders are scalable image tokenizers (2025). Project and paper. https://yinboc.github.io/dito/
- Karvonen, A., et al. (2025). SAEBench: A comprehensive benchmark for sparse autoencoders in language model interpretability. ICML. https://proceedings.mlr.press/v267/karvonen25a.html
- AdaptiveK: Complexity-driven sparse autoencoders for interpretable language model representations (2026). Findings of ACL. https://aclanthology.org/2026.findings-acl.1187/
- Mechanistic interpretability should prioritize feature consistency in sparse autoencoders (2026). ACL. https://aclanthology.org/2026.acl-long.99/
- Subspace-aware sparse autoencoders for effective mechanistic interpretability (2026). Preprint. https://arxiv.org/abs/2606.06333
- Expander sparse autoencoders: Parameter-efficient dictionaries for mechanistic interpretability (2026). Preprint. https://arxiv.org/abs/2607.01799
- Sparse autoencoders for mechanistic interpretability in NLP: A critical survey of recoverability, interpretability, and utility (2026). Preprint. https://arxiv.org/abs/2610.20139
- Huang, X., et al. (2026). DC-SAE: Deep compression semantic autoencoder for faster diffusion convergence. Preprint. https://arxiv.org/abs/2609.39222
- Tong, Z., & Tuytelaars, T. (2026). VideoMAETok: Boosting video diffusion models via masked autoencoders as tokenizers. ICML. https://proceedings.mlr.press/v306/tong26i.html
- Tan et al. (2025). SweetTok: Semantic-aware spatial-temporal tokenizer for compact video discretization. ICCV. https://openaccess.thecvf.com/content/ICCV2025/html/Tan_SweetTok_Semantic-Aware_Spatial-Temporal_Tokenizer_for_Compact_Video_Discretization_ICCV_2025_paper.html
- VTBench: Evaluating visual tokenizers for autoregressive image generation (2026). AACL. https://aclanthology.org/2026.aacl-long.229/
