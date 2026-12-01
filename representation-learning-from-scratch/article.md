# My Model Scored 98%. I Changed One Shortcut. It Scored 9%.

*Why a neural network's most important job is not predicting the answer, but learning what to pay attention to. From the origins of deep learning to CLIP, DINO, JEPA and causal representations, with reproducible PyTorch experiments.*

Imagine walking into a coffee shop in a city you have never visited. You recognize the cups, the counter and the coffee machine. You know where to order without having seen that particular arrangement of people and objects before.

You are reusing knowledge about the structure of the world, not remembering every coffee shop you have visited.

Now imagine a machine learning system that recognizes a product because it is usually photographed against a red background. Change the background, and the system might stop recognizing the product entirely.

I tested this mechanism in a controlled synthetic classification experiment. A classifier using a highly predictive color-related shortcut achieved 98.19% accuracy in its original environment. When I reversed the correlation between color and the label, its accuracy fell to 9.30%. A classifier trained to ignore that changing feature achieved 81.72% in the new environment.

The problem was not that the original model couldn't learn. It had learned something that worked exceptionally well in the wrong environment.

This is the central challenge of representation learning: how do we teach machines to preserve useful structure without encouraging them to rely on accidental patterns?

This article follows all six major sections of Chapter 15 of Goodfellow, Bengio and Courville's *Deep Learning* (2016), and connects them to research through 2026. The experiments are original educational studies, not reproductions of foundation-model benchmarks.

**Abstract.** Representation learning discovers transformations of observations that make downstream learning easier. We examine supervised representations, greedy unsupervised pretraining, transfer and adaptation, causal factors, distributed codes, depth and inductive biases. We connect these ideas to self-supervision, contrastive learning, masked modeling, multimodal alignment and latent prediction. Finally, we evaluate small learned representations against raw-pixel and random-feature baselines and investigate reconstruction salience and distribution shift.

## Contents

1. What representation learning means
2. The geometry of useful features
3. Greedy layer-wise pretraining
4. Why pretraining works or fails
5. Autoencoders and denoising
6. Contrastive learning
7. Collapse and redundancy reduction
8. Masked prediction and DINO
9. Transfer learning and domain adaptation
10. Few-shot, zero-shot and multimodal learning
11. Semi-supervised learning and latent causes
12. Reconstruction versus task relevance
13. Distributed representations
14. Exponential gains from depth
15. Eleven inductive biases
16. Causal representations and identifiability
17. JEPA and predictive world models
18. Applications in AI engineering
19. Reproducible experiments
20. Limitations and conclusion
21. References

## 1. What representation learning means

Divide 210 by 6. Now try CCX divided by VI. The information has not changed, but the notation has changed the difficulty of the calculation. The book begins with this distinction. A software engineer encounters the same idea when using a balanced search tree rather than an unsorted list. A tree supports logarithmic search, whereas a linear scan takes linear time. A hash table is convenient for exact lookup but not naturally for ordered range queries. Representation is task-relative (Goodfellow et al., 2016).

In machine learning we write h = fθ(x) and ŷ = gφ(h). The encoder f transforms the input into a representation h; the head g uses that representation to solve the task. An RGB photograph is a collection of pixel values, not an explicit description of objects. A supervised network learns intermediate features because gradients from the classifier encourage transformations that make the final prediction easier. The last layer can be a linear classifier, a distance-based predictor or a richer function. Which head we choose changes which features are useful.

**Insert figure: `encoder.png`**

*Figure 1. A learned representation acts as an interface between observations and downstream tasks.*

The encoder may be useful beyond the objective used to train it. That is the premise of the foundational survey by Bengio, Courville and Vincent (2013). The learning objective might encourage independence, sparsity, predictable dynamics or geometric similarity. These properties compete with preserving every detail. An embedding intended for identifying a cup may ignore its color; an embedding for sorting cups by color cannot afford to do that.

A deterministic representation cannot create information about the target that was absent in the input: under Y → X → H, the data-processing inequality gives I(Y;H) ≤ I(Y;X). Its advantage is that a restricted decoder can access relevant information more easily. Pretraining can also introduce knowledge through parameters learned from other observations. That is a different source of information from the individual input.

## 2. The geometry of useful features

Consider XOR: (0,0) and (1,1) have label zero; (0,1) and (1,0) have label one. No straight line separates these classes in the original plane. Yet h = |x₁ − x₂| makes the answer directly accessible. A two-ReLU computation implements this transformation:

```python
import torch
import torch.nn.functional as F
x = torch.tensor([[0.,0.],[0.,1.],[1.,0.],[1.,1.]])
h = F.relu(x[:,0]-x[:,1]) + F.relu(x[:,1]-x[:,0])
print(h)  # [0, 1, 1, 0]
```

**Insert figure: `xor.png`**

*Figure 2. A nonlinear feature turns the XOR problem into a linearly separable one.*

This is a handcrafted representation, not a trained neural network. It explains why a nonlinear encoder followed by a simple classifier can be powerful. The encoder does not need to memorize a separate answer for every input; it can transform the geometry of the problem.

Distances also acquire meaning through representation. Distinct one-hot tokens are all the same Euclidean distance, √2. Distributed word embeddings can instead encode similarities learned from context (Mikolov et al., 2013). A contextual transformer representation goes further: the word bank can have different representations in sentences about rivers and finance (Devlin et al., 2019). Neither distance nor an individual coordinate guarantees human-readable semantic meaning.

## 3. Greedy layer-wise unsupervised pretraining

In 2006 training very deep fully connected networks was much harder than it is today. Hinton, Osindero and Teh (2006) introduced a greedy training procedure for deep belief networks. Hinton and Salakhutdinov (2006) used layer-wise initialization to train deep autoencoders. The historical lineage includes the Neocognitron and later stacked autoencoders and sparse coding (Goodfellow et al., 2016, §15.1).

Train the first encoder on unlabeled inputs. Freeze it, transform the inputs, and train the next encoder on the first encoder's outputs. Repeat. Attach a supervised head and optionally fine-tune everything. The composed encoder is f = fₘ ∘ ... ∘ f₁. Greedy means optimizing one part at a time; unsupervised means no downstream labels are needed at that stage; pretraining means it precedes another objective.

**Insert figure: `pretraining.png`**

*Figure 3. Layer-wise unsupervised initialization followed by optional joint fine-tuning.*

The following pseudocode reproduces the algorithmic idea from §15.1, independently of the representation-learning primitive:

```python
features = X_train
encoders = []
for width in [128, 64, 32]:
    encoder = train_unsupervised_encoder(features, width)
    encoders.append(encoder)
    features = encoder(features).detach()
# Attach a head to the composed encoder, then freeze or fine-tune.
```

Modern residual connections, nonlinearities, initialization and normalization made greedy pretraining unnecessary for most end-to-end networks. Modern large-scale pretraining is not generally greedy, even though it inherits the idea of reusing knowledge learned before a downstream task. Greedy supervised pretraining also exists; the original method can initialize deep probabilistic models such as deep belief networks and deep Boltzmann machines.

## 4. Why pretraining works or fails

Erhan et al. (2010) found that pretrained and randomly initialized networks occupied different regions of function space after supervised training. Their experiments support a regularization interpretation and, in some cases, an optimization benefit. Function space matters: different parameter vectors can implement the same input-output function. Their visualization used Isomap on outputs evaluated at common inputs, not a naive plot of weight coordinates. The result does not establish that modern deep networks always converge to local minima or that greedy initialization is universally superior.

Pretraining can help when the initial representation is poor, labels are scarce, relevant unlabeled data are plentiful and the tasks share underlying regularities. The 2016 book notes successes in transfer competitions and failures in chemical activity prediction. A feature extractor trained to explain background texture may not help recognize tiny defects. A model that learns a task-specific shortcut may transfer negatively.

Frozen feature extraction trains only a new head. Fine-tuning updates some or all encoder weights. Parameter-efficient fine-tuning such as LoRA (Hu et al., 2022) adapts a constrained set of parameters. Joint learning instead combines supervised and unsupervised losses: L = Lsup + λ Lunsup. Ladder networks (Rasmus et al., 2015), discriminative RBMs and virtual adversarial training provide related historical approaches. Joint training has an explicit coefficient controlling the auxiliary loss, whereas two-stage greedy pretraining has many interacting hyperparameters and delayed feedback. Choose those parameters using validation, not final test performance.

## 5. Autoencoders and denoising

An autoencoder learns to compress or otherwise structure its input through h = encoder(x), x̂ = decoder(h). A simple objective minimizes mean squared reconstruction error. The bottleneck, architecture or regularizer determines what prevents trivial copying. In denoising autoencoders, the input is corrupted but the target remains clean (Vincent et al., 2008).

```python
import torch
from torch import nn
import torch.nn.functional as F
encoder = nn.Sequential(nn.Linear(64,128), nn.ReLU(), nn.Linear(128,32))
decoder = nn.Sequential(nn.Linear(32,128), nn.ReLU(), nn.Linear(128,64), nn.Sigmoid())
optimizer = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=.002)
# x is a batch of 8x8 grayscale images flattened and scaled to [0,1].
def step(x):
    noisy = (x + .12*torch.randn_like(x)).clamp(0,1)
    loss = F.mse_loss(decoder(encoder(noisy)), x)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
```

A variational autoencoder instead learns a probabilistic encoder and decoder, with a reconstruction likelihood and KL regularization against a prior (Kingma and Welling, 2014). A β-VAE strengthens the KL term to encourage factorized latent representations, often sacrificing reconstruction (Higgins et al., 2017). A vector-quantized autoencoder uses learned discrete codebook entries (van den Oord et al., 2017). All are ways to shape information, not guarantees that every latent variable has a human semantic label.

## 6. Contrastive learning

If two photos depict the same bicycle from different lighting conditions, we want an identity representation that remains similar. SimCLR creates two transformed views of each training observation, passes both through a shared encoder and projection head, and uses other observations as negative examples (Chen et al., 2020). The projection head is used for the loss; the earlier encoder representation can be retained for transfer.

**Insert figure: `contrastive.png`**

*Figure 4. Self-supervision constructs positive pairs from the same observation.*

Normalize embeddings to unit length. Their dot product is cosine similarity. The NT-Xent loss for anchor i and its positive j is minus the log of exp(sim(i,j)/τ) divided by the sum of exp(sim(i,k)/τ) over k other than i. Temperature controls the sharpness of the distribution. Here is the actual CPU implementation used in the lab:

```python
def contrastive(a, b, tau=.2):
    z = F.normalize(torch.cat([a,b]), dim=1)
    n = len(a)
    logits = z @ z.T / tau
    mask = torch.eye(2*n, dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(mask, float('-inf'))
    targets = (torch.arange(2*n, device=z.device)+n)%(2*n)
    return F.cross_entropy(logits, targets)
```

MoCo (He et al., 2020) uses a momentum encoder and a queue of keys to maintain a large dictionary of examples. Contrastive predictive coding (van den Oord et al., 2018) learns representations predictive of future latent observations. Contrastive objectives are sensitive to false negatives, such as separate photos of the same semantic class. Their augmentation assumptions matter: flipping a digit or removing color in a traffic-light classifier can change the target. Self-supervision is not assumption-free.

## 7. Collapse and redundancy reduction

Minimizing squared distance between two views alone has a trivial solution: map every input to the same vector. The agreement loss becomes zero, while the representation loses information. Different algorithms introduce different mechanisms to avoid this collapse.

BYOL (Grill et al., 2020) learns from a slowly updated target network, an online encoder and an asymmetric predictor. SimSiam (Chen and He, 2021) uses stop-gradient without a momentum target. Barlow Twins (Zbontar et al., 2021) encourages cross-correlation matrices to approach the identity. VICReg (Bardes et al., 2022) combines invariance, variance and covariance penalties. The variance term penalizes dimensions whose batch standard deviation falls below a target; covariance penalties reduce linear redundancy. Neither decorrelation nor variance alone proves causal disentanglement.

```python
def variance_loss(z):
    std = torch.sqrt(z.var(0, unbiased=False) + 1e-4)
    return F.relu(1-std).mean()

def covariance_loss(z):
    z = z-z.mean(0)
    c = z.T@z/(len(z)-1)  # batch size > 1
    off = c-torch.diag(torch.diagonal(c))
    return off.square().sum()/z.shape[1]
```

Monitor feature variance and effective rank, but also evaluate the downstream objective. A random representation can have nonzero variance and still be unhelpful. Collapse prevention is a necessary design concern, not sufficient evidence of semantics.

## 8. Masked prediction and DINO

Read the sentence: I poured coffee into the ___. The context makes cup or mug plausible. BERT uses selected masked-token prediction to learn contextual language features (Devlin et al., 2019). GPT-style models use next-token prediction and causal context; these also learn representations, but the prediction objective and available context differ.

Masked autoencoders for vision (He et al., 2022) hide image patches and encode only the visible subset, with a lightweight decoder reconstructing missing information. The paper demonstrates the effectiveness of high masking ratios in its architecture. The choice of masking distribution determines which information must be inferred rather than copied.

DINO (Caron et al., 2021) applies self-distillation without labels: a student predicts a teacher's output across differently augmented views, with centering, sharpening and a momentum teacher. DINOv2 (Oquab et al., 2024) scales visual self-supervision into general-purpose features. DINOv3 (Siméoni et al., 2025) introduces Gram anchoring to address degradation in dense feature maps during extended training. A Gram matrix records pairwise relationships among patch embeddings; stabilizing those relationships is useful for retaining spatially detailed features.

The 2026 DINOcular preprint investigates RGB-D representations that incorporate explicit depth information (arXiv:2608.27226). Its reported geometric advantages illustrate a key principle: an extra modality can supply information unavailable in a single observation. This is a research result under its own protocol, not proof of universal superiority.

## 9. Transfer learning and domain adaptation

A Java developer learning Kotlin transfers knowledge about control flow, data structures and software design. A neural encoder can reuse analogous structures from source distribution Ps to target distribution Pt. Yosinski et al. (2014) found that higher layers can specialize to the original task and that splitting co-adapted layers introduces optimization difficulties.

Shared lower layers support different output heads when tasks share input semantics. Shared upper layers support different input-specific encoders when tasks share output semantics, such as speaker-specific acoustic frontends with a common language decoder. Chapter 15 explicitly covers both architectures.

**Insert figure: `transfer.png`**

*Figure 5. Representation sharing can occur near the input or near the output.*

Multi-task learning jointly optimizes several task losses. Domain adaptation retains the task while adapting to a shifted input domain, as when sentiment analysis moves from books to electronics. Glorot et al. (2011) demonstrated denoising-based transfer for reviews. Ganin et al. (2016) proposed domain-adversarial learning, with a domain classifier and gradient reversal encouraging domain-indistinguishable features. Removing domain information can also remove label information, so alignment alone is insufficient.

Covariate shift assumes stable p(y|x) despite changing p(x). Label shift assumes stable p(x|y) despite changing class proportions. Concept drift can change the prediction mechanism itself. These conditions are not interchangeable. A representation invariant to one change may fail under another.

**Insert figure: `shortcut.png`**

*Figure 6. Original three-seed synthetic experiment: 98.19% source-environment accuracy falls to 9.30% after shortcut reversal. Shape-only and label-preserving augmentation recover 81.72%.*

The classifier uses two supplied features, not a trained visual encoder. The shape signal is Gaussian-noisy and stable; color agrees with the class 98% of the time in the source and 2% in the target. Each seed uses 3000 training, 3000 same-environment test and 3000 shifted test points. The augmentation flips color while retaining the label. We know the generator, so the intervention is valid. In deployment that knowledge must be justified, not assumed. This illustrates shortcut learning (Geirhos et al., 2020).

## 10. Few-shot, zero-shot and multimodal learning

Recognizing an unfamiliar species after seeing one example is possible if prior knowledge already provides a useful similarity space. One-shot learning supplies one labeled example per class; few-shot learning supplies a small support set. Prototypical networks (Snell et al., 2017) classify by distances to class-mean embeddings. A fixed encoder with a prototype head is not automatically a meta-learning system: meta-learning explicitly optimizes adaptation across tasks.

```python
def prototypes(h, y, q):
    classes = torch.unique(y)
    p = torch.stack([h[y==c].mean(0) for c in classes])
    return classes[torch.cdist(q,p).argmin(1)]
```

Zero-shot learning supplies task information rather than labeled examples of the target task. The textbook formulates this as p(y|x,T), with T a meaningful representation of the task. A description of a striped horse-like animal can help identify a zebra. Zero-shot does not mean no prior knowledge, no training or proof that the concept was absent from pretraining. Earlier work by Palatucci et al. (2009) and Socher et al. (2013) explored semantic output representations.

Cross-lingual learning can learn separate word representations from monolingual corpora and use translation pairs to align the spaces. This is the textbook's multimodal anchoring principle. CLIP extends the idea to images and natural language (Radford et al., 2021). Image and text encoders map observations to compatible unit-normalized embeddings; the pairwise similarity matrix is U Vᵀ / τ. The diagonal identifies matched pairs, and cross-entropy in both directions aligns the spaces.

**Insert figure: `clip.png`**

*Figure 7. Align two representation spaces through paired observations.*

```python
def clip_loss(images, texts, tau=.07):
    u = F.normalize(images,dim=-1)
    v = F.normalize(texts,dim=-1)
    scores = u@v.T/tau
    targets = torch.arange(len(u),device=u.device)
    return (F.cross_entropy(scores,targets)+F.cross_entropy(scores.T,targets))/2
```

For an optional real checkpoint experiment, install `transformers` and `pillow` and download `openai/clip-vit-base-patch32`. Encode an image and candidate captions, compare normalized similarities, and inspect how the ranking changes when the captions change. The candidate-set softmax is not automatically a calibrated probability. The optional model is not run in this lab. Language-supervised visual features may be biased toward what captions mention and miss attributes important for exact localization.

## 11. Semi-supervised learning and latent causes

Suppose x is uniform on [0,1]. The label could be an indicator of x > 0.5, an indicator of x lying in the middle half, or independent random noise. The input distribution is identical in every case. Knowing p(x) cannot identify p(y|x). Contrast this with a mixture of well-separated components, each corresponding to a class. Unlabeled data can locate the clusters; one or a few labels can associate them with class names. With overlapping components, perfect prediction is not guaranteed.

**Insert figure: `mixture.png`**

*Figure 8. A well-separated mixture provides clues to class structure when the components correspond to classes.*

The chapter motivates an ideal latent-variable model p(h,x) = p(x|h)p(h), with p(x) = ∫ p(x|h)p(h) dh. If a label is closely related to a prominent generative factor, modeling the marginal can expose structure useful for the conditional. Bayes' rule, p(y|x) = p(x|y)p(y)/p(x), clarifies the relationship without guaranteeing that the latent factors are identifiable.

**Insert figure: `causal.png`**

*Figure 9. Multiple explanatory variables generate an observation. Recovering useful factors is a learning goal rather than a guaranteed consequence of reconstruction.*

Think of a photo of a car: its appearance depends on identity, orientation, lighting, background and camera. Some variables should be preserved and others ignored depending on the task. Invariance means f(Tx)=f(x); equivariance means f(Tx)=ρ(T)f(x). A classifier can ignore translations while a robot needs the location to change predictably. Capturing every possible factor is infeasible; objectives and bottlenecks select the information that survives.

## 12. Reconstruction versus task relevance

The book's robotics example is especially memorable: an autoencoder reconstructs the surroundings but omits a ping-pong ball essential to the robot's task. Pixel-level squared error gives the small object little influence. The chapter also discusses learned adversarial loss helping preserve ears in generated head images (Lotter et al., 2015; Goodfellow et al., 2014). Perceptual losses use learned features rather than only pixel distances (Johnson et al., 2016). These can improve salience but introduce new biases.

In our controlled experiment, 63 coordinates share one nuisance intensity and one coordinate contains a low-amplitude class marker. We generate 6000 examples per seed, with 4000 training and 2000 test points. Fit rank-one PCA to the training observations, then fit logistic regression on that one-dimensional feature. Ordinary PCA retains 99.81% of training variance and achieves 50.48% test accuracy. The mean squared reconstruction error is just 0.0001563.

Multiply the marker coordinate by 30 before PCA, equivalent to a squared-error weight of 900 for that coordinate. Inverse-transform back to original units to measure reconstruction. Accuracy becomes 100%, while the unweighted reconstruction MSE increases to 0.08134. We provided the marker weighting; the method did not discover it without task knowledge.

**Insert figure: `salience.png`**

*Figure 10. Original experiment: a better reconstruction metric is not necessarily a better representation for the task.*

This is a rank-one linear reconstruction experiment, not a reproduction of the textbook's robotic autoencoder. The principle is shared: the loss defines which errors matter. In a medical image or a robotics camera, a tiny region can be more useful than the large background. Evaluate what you intend to preserve, not merely what is easy to measure.

## 13. Distributed representations

An online store can represent each product with a unique identifier, or it can reuse attributes such as color, size, material and style. Four independent binary attributes support up to 16 configurations. Twenty support 1,048,576. A one-hot representation of every complete configuration would need that many coordinates. The advantage is statistical sharing, not merely compression (Hinton et al., 1986; Goodfellow et al., 2016).

The chapter contrasts distributed features with local models, including hard clustering, nearest-neighbor prototypes, trees, Gaussian mixtures, local kernels and n-gram context partitions. Their precise capacities differ; the common contrast is the reuse of independently meaningful attributes rather than separately fitting every local region. Local search over a learned embedding can combine both approaches successfully.

For n hyperplanes in general position in d dimensions, the maximum number of regions is Σ(j=0..d) C(n,j). Three lines in 2D yield seven regions, not eight. For fixed d the count grows as O(n^d); when d ≥ n all 2^n codes can be feasible. A threshold network cannot necessarily realize every binary pattern or assign arbitrary outputs to every region. The chapter emphasizes capacity restrictions, including VC-dimension arguments for threshold networks. Generalization comes from assumptions about shared structure, not from the combinatorial count alone.

**Insert figure: `hyperplanes.png`**

*Figure 11. Three linear thresholds in general position distinguish seven regions. The labels show actual threshold codes.*

Our compositional test uses all 16 four-bit vectors, with target 2a+3b+5c+7d. Hold out all four cases where a=b=1. Linear regression on supplied attributes reaches zero held-out MAE up to rounding. Linear regression on independent one-hot configuration IDs reaches MAE 4.67. This deliberately additive task favors attribute reuse; the encoder is handcrafted. A task requiring XOR might require nonlinear processing even after the attributes are available.

Distributed features are not necessarily individually meaningful. Radford et al. (2015) demonstrated latent arithmetic in DCGANs; such examples do not establish perfect semantic factorization. Superposition and sparse autoencoder research investigates how many concepts can be encoded across shared neural directions (Elhage et al., 2022; Gao et al., 2024).

## 14. Exponential gains from depth

Universal approximation says sufficiently wide shallow models can approximate broad function classes; it does not say they do so efficiently. Depth allows composition and reuse. For certain function families, shallow approximations require exponentially more units (Telgarsky, 2016; Montúfar et al., 2014; Cohen et al., 2016). These are specific theoretical results with assumptions, not a guarantee that increasing depth improves all practical tasks.

```python
import numpy as np
def tent(x):
    return 2*np.maximum(x,0)-4*np.maximum(x-.5,0)+2*np.maximum(x-1,0)
x = np.linspace(0,1,1000)
for i in range(4):
    x = tent(x)
```

**Insert figure: `depth.png`**

*Figure 12. Repeated tent-map composition creates increasingly many piecewise-linear regions. Curves are offset vertically for readability; this is analytical, not a learned model.*

The book also discusses universal approximation by latent-variable probabilistic models and depth separation in sum-product networks (Poon and Domingos, 2011; Delalleau and Bengio, 2011). Sum and product circuits represent probability distributions through compositional computations. Tractability restrictions matter: expressivity and inference efficiency can trade off. Compact representation can support statistical efficiency, but actual sample requirements depend on the learner, task and distribution.

## 15. Eleven inductive biases

Section 15.6 of the book identifies the following useful clues. They are assumptions that guide learning, not universal properties of reality.

1. **Smoothness.** Nearby observations often have nearby outputs. Useful for consistency regularization; insufficient alone against the curse of dimensionality.
2. **Linearity.** Some relationships become approximately linear in a good feature space. A linear head tests accessible information, not every possible information channel.
3. **Multiple explanatory factors.** Several variables generate an observation. Their joint representation can support different tasks.
4. **Causal factors.** Mechanisms generating observations may remain stable when class proportions change. Causal direction is not guaranteed by a latent variable model.
5. **Depth.** Complex functions can be organized as a hierarchy of reused computations.
6. **Shared factors across tasks.** Jointly learning related tasks can improve statistical efficiency; unrelated tasks may conflict.
7. **Manifolds.** Real observations can concentrate near low-dimensional structured subsets of ambient space. Intrinsic dimension is not necessarily fixed or known.

**Insert figure: `manifold.png`**

*Figure 13. Observations near a one-dimensional curve in an illustrative two-dimensional ambient space.*

8. **Natural clustering.** Nearby points on a class-consistent manifold may share a label. Clusters can instead reflect confounders.
9. **Temporal and spatial coherence.** Underlying factors may change slowly or be more predictable than observations. Slow is not always important; fast events can matter.
10. **Sparsity.** Only some features need to be active for a given example. Sparse coding and sparse autoencoders use this principle.
11. **Simple factor dependencies.** Independent, linear or sparse relationships make models easier to fit. Uncorrelated variables need not be independent, and causal variables may genuinely depend on each other.

No-free-lunch reasoning explains why inductive assumptions are essential. A system cannot generalize arbitrarily without making some assumptions about unseen data. The goal is to choose assumptions that work for the intended environment.

## 16. Causal representations and identifiability

Schölkopf et al. (2012) distinguish causal and anticausal learning. If Y generates X and p(x|y) is stable, a change to p(y) may alter p(y|x) while leaving the generative mechanism unchanged. Learning that mechanism can support adaptation. It does not imply that every real domain shift preserves mechanisms.

Even perfect reconstruction does not uniquely identify latent factors. Suppose x = g(h). For an invertible transformation A, define h' = Ah and g'(h') = g(A⁻¹h'). Both models generate the same observations. A rotation can mix factors while preserving a spherical Gaussian prior. Locatello et al. (2019) established limitations of unsupervised disentanglement without inductive biases. Increasing a disentanglement score did not automatically lower downstream sample complexity in their experiments.

Auxiliary variables, temporal structure, multiple views and interventions can provide additional information. Khemakhem et al. (2020) establish identifiability for specific nonlinear latent-variable models with auxiliary conditioning. Gresele et al. (2020) examine multiview nonlinear ICA. Lachapelle et al. (2022) use mechanism sparsity under specified connectivity assumptions. Liang Wendong et al. (2023) investigate causal component analysis with interventions. These results are conditional on assumptions, not universal solutions to recovering causality from pixels.

Recent research advances the distinction between exact and approximate recovery. Nelson et al. (2026, arXiv:2603.11970) introduce statistical and structural near-identifiability, allowing tolerance rather than demanding pointwise equality. Simon, Frossard and De Vleeschouwer (2026) prove identifiability under functional orthogonality and a latent domain admitting combinations of factor values. The point is not that disentanglement has been solved; the question has become more precise about which assumptions make recovery possible.

For evaluation, measure known factors in synthetic datasets, use controlled interventions, test out-of-distribution combinations and report uncertainty. Linear decodability does not establish that the model uses a feature causally. Interventions can help test that claim, but intervention validity must itself be established.

## 17. JEPA and predictive world models

Watch a video of a cup sliding across a table. Predicting every future pixel requires predicting illumination, reflections, camera noise and background details. A robot may need primarily the cup's position, motion and the consequences of its actions.

Joint-Embedding Predictive Architectures predict representations rather than raw observations. I-JEPA (Assran et al., 2023) predicts target-region embeddings from visible context. V-JEPA extends latent prediction to video; V-JEPA 2 (2025) reports action-conditioned post-training and robotic planning using robot videos. A predictive encoder can discard unpredictable details if they are irrelevant to the latent target. The danger is discarding action-relevant details.

**Insert figure: `jepa.png`**

*Figure 14. Latent prediction: context representations predict target representations instead of reconstructing raw pixels.*

A simplified formulation uses zt = encoder(xt), ẑt+1 = predictor(zt, at), and Lpred = distance(ẑt+1, target_encoder(xt+1)). A constant encoder is again a possible trivial solution unless the architecture or objective prevents collapse. Unlike pixel reconstruction, latent prediction requires special care in defining what information should survive.

DreamerV3 (Hafner et al., 2025) offers another world-model approach using a recurrent stochastic state model and observation, reward and continuation modeling. It is not the same as a JEPA. Both ask how latent state can support prediction and planning.

In 2026, V-JEPA 2.1 (arXiv:2603.14482) investigates dense predictive loss, supervision across intermediate layers and image/video tokenizers for detailed features. LeWorldModel (arXiv:2603.19312) reports an end-to-end predictive architecture combining next-embedding prediction and latent Gaussian regularization. LRC-JEPA (arXiv:2609.34375) investigates separating action-conditioned dynamics from residual context. Liu et al. (2026) study combining I-JEPA with language supervision. These studies illustrate ongoing attempts to improve predictive usefulness, spatial detail, multimodal transfer and collapse prevention; their reported results are not reproduced here.

## 18. Applications in AI engineering

**Semantic retrieval and RAG.** Encode documents and queries, index normalized vectors, retrieve candidates, optionally rerank them and provide evidence to a generator. Choose an embedding model using retrieval recall@k, MRR or nDCG on representative queries. Chunk boundaries, domain language and embedding version changes matter. An embedding can retrieve topically similar text that does not answer the question. Use lexical or hybrid retrieval for exact IDs and rare terms.

**Computer vision.** Freeze a pretrained encoder for classification, or retain dense patch features for localization and segmentation. A single pooled embedding can be inappropriate for small-object detection. DINO and MAE illustrate different training objectives for general visual features.

**Speech and audio.** wav2vec 2.0 learns representations from unlabeled speech (Baevski et al., 2020). Speaker identity, accent, phonetic content and background noise have different relevance to speech recognition and speaker verification.

**Recommendations.** User and item representations encode interaction history and attributes. Similarity can enable candidate retrieval, but popularity, exposure bias and changing preferences require evaluation. A good offline ranking score does not guarantee user benefit.

**Robotics and reinforcement learning.** Learn latent state useful for predicting outcomes and choosing actions. Preserve controllable state and uncertainty, not every pixel. Test whether action-conditioned predictions remain useful across changes in environment.

**LLM research.** Token embeddings and contextual residual-stream activations are representations. Probes test whether information is accessible; sparse autoencoders attempt to decompose activations into features. Neither a readable feature nor a successful probe establishes a causal explanation. Test interventions, feature effects and reconstruction fidelity.

**Scientific ML.** Structure representations around known symmetries, conservation laws or molecular geometry when appropriate. Equivariance can preserve physical transformations rather than erase them. Domain constraints and external validation remain essential.

## 19. Reproducible experiments: when learned features beat random ones but not pixels

The companion lab uses the scikit-learn digits dataset, 1797 images of size 8×8. Normalize intensities by 16, and split into 1257 train and 540 test images using stratified sampling with fixed seed 42. All representation training uses training observations only. Train the 64→128→32 encoder with a reconstruction decoder or a contrastive projection head for 35 epochs, batch size up to 128, Adam learning rate .002. Three seeds (11,22,33) and identical nested labeled subsets per seed enable paired comparisons. Freeze the encoder and fit a logistic regression probe with fixed C=10.

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
X,y = load_digits(return_X_y=True)
X = X.astype('float32')/16
train,test,y_train,y_test = train_test_split(X,y,test_size=.3,stratify=y,random_state=42)
# After training encoder on train only:
with torch.no_grad():
    h_train = encoder(torch.from_numpy(train)).numpy()
    h_test = encoder(torch.from_numpy(test)).numpy()
# Select one or more labeled points per class from train.
indices = [next(i for i,v in enumerate(y_train) if v==c) for c in range(10)]
probe = LogisticRegression(C=10,max_iter=1000).fit(h_train[indices],y_train[indices])
print(probe.score(h_test,y_test))
```

The snippet assumes a trained encoder; `lab.py` supplies the complete end-to-end implementation. The test set is never used to fit PCA or neural encoder weights. Labels select the balanced probe subsets and evaluate the final test predictions.

**Insert figure: `label_efficiency.png`**

*Figure 15. Original frozen linear-probe results averaged across three seeds.*

At one labeled example per class, raw pixels achieve 62.04%, PCA 62.78%, random encoder 49.14%, ordinary autoencoder 62.47%, denoising 64.01%, and contrastive 59.32%. At five labels per class the corresponding values are 87.72%, 87.78%, 72.47%, 85.99%, 85.49%, and 85.12%. At twenty they are 93.21%, 93.09%, 82.78%, 91.42%, 91.36%, and 90.68%. At eighty they are 96.05%, 95.56%, 88.33%, 94.57%, 94.20%, and 94.14%.

The learned encoders consistently beat the random encoder, but not raw pixels or PCA across label budgets. This is a useful negative result. Aligned small digit images are a strong raw representation. Our MLP, mild augmentations, small batches and short training schedule are not full SimCLR. There is no evidence here that self-supervision is universally better or worse. The probe's fixed regularization may interact with feature scale. A stronger study would tune on a separate validation set and compare feature normalization, supervised training and fine-tuning with matched budgets.

**Insert figure: `embedding_geometry.png`**

*Figure 16. Train-fitted two-dimensional PCA projections of held-out digit features for seed 33. Colors are test labels for visualization only.*

A 2D plot is not sufficient evidence of high-dimensional class separability. Projection can lose structure, and visual separation does not necessarily correspond to robust generalization. Quantitative probes, retrieval metrics, robustness tests and comparisons against simple baselines are needed.

To reproduce the lab:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python lab.py
python -m unittest -v
```

Four unit tests passed for positive-pair contrastive loss, finite gradients, augmentation bounds and the probe. The archive includes the per-seed JSON, execution logs, static plots and figure source. CPU execution was tested. GPU execution and foundation-model downloads are not required.

## 20. Limitations and conclusion

The original experiments are deliberately small. The salience and shortcut generators expose mechanisms by construction. The compositional test uses known attributes, not discovered features. Nine trained neural encoders, three random-feature baselines, and 72 logistic-regression digit probes do not establish a general ranking of modern methods. Seeds share a test split and should not be treated as independent test datasets. The depth plot is analytical. Recent research is cited selectively, not exhaustively or independently replicated.

Representation learning is not one algorithm. It is the common problem underneath autoencoders, language models, contrastive encoders, multimodal systems and world models. It is the process of learning what should remain distinguishable, what should become similar, and what information downstream tasks require.

A successful model need not preserve every detail, disentangle every cause or make every dimension interpretable. It must preserve the information necessary for its intended tasks, and generalize under the changes that matter. The most important question to ask before designing an encoder is not how many dimensions it has. It is what should change, what should stay the same, and what evidence will establish that the model learned the distinction.

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep Learning, Chapter 15: Representation Learning](https://www.deeplearningbook.org/contents/representation.html). MIT Press.
- Bengio, Y., Courville, A., & Vincent, P. (2013). [Representation Learning: A Review and New Perspectives](https://arxiv.org/abs/1206.5538).
- Hinton, G. E., McClelland, J. L., & Rumelhart, D. E. (1986). Distributed representations. In *Parallel Distributed Processing*, Vol. 1. [Book](https://mitpress.mit.edu/9780262680530/parallel-distributed-processing/).
- Hinton, G. E., Osindero, S., & Teh, Y. W. (2006). [A Fast Learning Algorithm for Deep Belief Nets](https://doi.org/10.1162/neco.2006.18.7.1527).
- Hinton, G. E., & Salakhutdinov, R. R. (2006). [Reducing the Dimensionality of Data with Neural Networks](https://doi.org/10.1126/science.1127647).
- Erhan, D., et al. (2010). [Why Does Unsupervised Pre-training Help Deep Learning?](https://jmlr.org/papers/v11/erhan10a.html).
- Vincent, P., et al. (2008). [Extracting and Composing Robust Features with Denoising Autoencoders](https://doi.org/10.1145/1390156.1390294).
- Rasmus, A., et al. (2015). [Semi-Supervised Learning with Ladder Networks](https://arxiv.org/abs/1507.02672).
- Kingma, D. P., & Welling, M. (2014). [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114).
- Higgins, I., et al. (2017). [beta-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework](https://openreview.net/forum?id=Sy2fzU9gl).
- van den Oord, A., Vinyals, O., & Kavukcuoglu, K. (2017). [Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937).
- Mikolov, T., et al. (2013). [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781).
- Devlin, J., et al. (2019). [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805).
- Chen, T., et al. (2020). [A Simple Framework for Contrastive Learning of Visual Representations](https://proceedings.mlr.press/v119/chen20j.html).
- He, K., et al. (2020). [Momentum Contrast for Unsupervised Visual Representation Learning](https://arxiv.org/abs/1911.05722).
- van den Oord, A., Li, Y., & Vinyals, O. (2018). [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748).
- Grill, J.-B., et al. (2020). [Bootstrap Your Own Latent](https://arxiv.org/abs/2006.07733).
- Chen, X., & He, K. (2021). [Exploring Simple Siamese Representation Learning](https://arxiv.org/abs/2011.10566).
- Zbontar, J., et al. (2021). [Barlow Twins: Self-Supervised Learning via Redundancy Reduction](https://arxiv.org/abs/2103.03230).
- Bardes, A., Ponce, J., & LeCun, Y. (2022). [VICReg: Variance-Invariance-Covariance Regularization](https://arxiv.org/abs/2105.04906).
- He, K., et al. (2022). [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377).
- Caron, M., et al. (2021). [Emerging Properties in Self-Supervised Vision Transformers](https://arxiv.org/abs/2104.14294).
- Oquab, M., et al. (2024). [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193).
- Siméoni, O., et al. (2025). [DINOv3](https://arxiv.org/abs/2508.10104).
- [DINOcular: Self-Supervised Visuospatial Representations](https://arxiv.org/abs/2608.27226) (2026 preprint).
- Yosinski, J., et al. (2014). [How Transferable Are Features in Deep Neural Networks?](https://arxiv.org/abs/1411.1792).
- Hu, E. J., et al. (2022). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
- Glorot, X., Bordes, A., & Bengio, Y. (2011). [Domain Adaptation for Large-Scale Sentiment Classification: A Deep Learning Approach](https://proceedings.mlr.press/v15/glorot11a.html).
- Ganin, Y., et al. (2016). [Domain-Adversarial Training of Neural Networks](https://jmlr.org/papers/v17/15-239.html).
- Geirhos, R., et al. (2020). [Shortcut Learning in Deep Neural Networks](https://arxiv.org/abs/2004.07780).
- Snell, J., Swersky, K., & Zemel, R. (2017). [Prototypical Networks for Few-shot Learning](https://arxiv.org/abs/1703.05175).
- Palatucci, M., et al. (2009). [Zero-shot Learning with Semantic Output Codes](https://papers.nips.cc/paper/2009/hash/1543843a4723ed2ab08e18053ae6dc5b-Abstract.html).
- Socher, R., et al. (2013). [Zero-Shot Learning Through Cross-Modal Transfer](https://arxiv.org/abs/1301.3666).
- Radford, A., et al. (2021). [Learning Transferable Visual Models from Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html).
- Goodfellow, I., et al. (2014). [Generative Adversarial Nets](https://arxiv.org/abs/1406.2661).
- Lotter, W., Kreiman, G., & Cox, D. (2015). [Unsupervised Learning of Visual Structure Using Predictive Generative Networks](https://arxiv.org/abs/1511.06380).
- Johnson, J., Alahi, A., & Fei-Fei, L. (2016). [Perceptual Losses for Real-Time Style Transfer and Super-Resolution](https://arxiv.org/abs/1603.08155).
- Radford, A., Metz, L., & Chintala, S. (2015 preprint). [Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks](https://arxiv.org/abs/1511.06434).
- Elhage, N., et al. (2022). [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html).
- Gao, L., et al. (2024). [Scaling and Evaluating Sparse Autoencoders](https://arxiv.org/abs/2406.04093).
- Montúfar, G., et al. (2014). [On the Number of Linear Regions of Deep Neural Networks](https://arxiv.org/abs/1402.1869).
- Telgarsky, M. (2016). [Benefits of Depth in Neural Networks](https://proceedings.mlr.press/v49/telgarsky16.html).
- Cohen, N., Sharir, O., & Shashua, A. (2016). [On the Expressive Power of Deep Learning: A Tensor Analysis](https://proceedings.mlr.press/v49/cohen16.html).
- Poon, H., & Domingos, P. (2011). [Sum-Product Networks: A New Deep Architecture](https://arxiv.org/abs/1202.3732).
- Delalleau, O., & Bengio, Y. (2011). [Shallow vs. Deep Sum-Product Networks](https://papers.nips.cc/paper/4350-shallow-vs-deep-sum-product-networks).
- Schölkopf, B., et al. (2012). [On Causal and Anticausal Learning](https://arxiv.org/abs/1206.6471).
- Schölkopf, B., et al. (2021). [Toward Causal Representation Learning](https://arxiv.org/abs/2102.11107).
- Locatello, F., et al. (2019). [Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations](https://proceedings.mlr.press/v97/locatello19a.html).
- Khemakhem, I., et al. (2020). [Variational Autoencoders and Nonlinear ICA](https://proceedings.mlr.press/v108/khemakhem20a.html).
- Gresele, L., et al. (2020). [The Incomplete Rosetta Stone Problem](https://proceedings.mlr.press/v115/gresele20a.html).
- Lachapelle, S., et al. (2022). [Disentanglement via Mechanism Sparsity Regularization](https://proceedings.mlr.press/v177/lachapelle22a.html).
- Liang Wendong, et al. (2023). [Causal Component Analysis](https://arxiv.org/abs/2305.17225).
- Nelson, W., et al. (2026). [Statistical and Structural Identifiability in Representation Learning](https://arxiv.org/abs/2603.11970).
- Simon, M. C., Frossard, P., & De Vleeschouwer, C. (2026). [Unsupervised Disentanglement Without Compromises: How Functional Orthogonality Enforces Identifiability](https://proceedings.mlr.press/v306/simon26b.html).
- Assran, M., et al. (2023). [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243).
- [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985) (2025).
- [V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning](https://arxiv.org/abs/2603.14482) (2026 preprint).
- [LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels](https://arxiv.org/abs/2603.19312) (2026 preprint).
- [LRC-JEPA: Disentangling Dynamics and Residual Context for Efficient World Models](https://arxiv.org/abs/2609.34375) (2026 preprint).
- Liu, S., et al. (2026). [An Empirical Study on Unifying JEPA and Language Supervision for Visual Representation Learning](https://proceedings.mlr.press/v322/liu26a.html).
- Hafner, D., et al. (2025). [Mastering Diverse Domains through World Models](https://arxiv.org/abs/2301.04104).
- Baevski, A., et al. (2020). [wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations](https://arxiv.org/abs/2006.11477).
- Scikit-learn. [Optical recognition of handwritten digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html).
