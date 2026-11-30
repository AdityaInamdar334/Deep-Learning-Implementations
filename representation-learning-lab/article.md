# I Gave a Classifier Just 10 Labeled Images. Teaching It How to See Changed Everything.

*Representation learning from first principles: how machines learn from unlabeled data, why embeddings collapse, and what CLIP, DINO, JEPA and causal learning are trying to solve.*

What if the hardest part of classification isn't learning the classifier, but deciding what it gets to see?

I trained a classifier to recognize handwritten digits using only ten labeled images, one per digit. Using raw pixels, its average accuracy was 56.37%. After replacing pixels with 16-dimensional features learned without class labels using VICReg, accuracy reached 71.33%. On noisy images, the two scores were 34.30% and 62.22% respectively.

The classifier did not receive any additional labels. The encoder, however, had access to 1,347 training images without their labels. This distinction matters: we are measuring the value of unlabeled data, not claiming to learn from ten observations alone.

The result is not a universal victory for self-supervision. A conventional autoencoder beat our contrastive method on clean one-shot classification. With 100 labels per class, raw pixels were the best clean-input baseline. The objective, the downstream task and the distribution all mattered.

[Insert Figure 1: outputs/noise.png]

*Figure 1. Original experiment: held-out accuracy under clipped Gaussian noise (standard deviation 0.35 before clipping), across four label budgets. Means and standard deviations across three runs on one fixed split.*

This is the central question of representation learning: can we transform an observation into a form that makes a future task easier, even before knowing exactly what that task will be?

## Abstract

We develop representation learning from the classical account in Goodfellow, Bengio and Courville (2016, Chapter 15), connecting greedy unsupervised pretraining, transfer, distributed codes and causal factors to modern self-supervised learning. A CPU experiment compares raw pixels, PCA, random features, reconstruction, view matching, contrastive learning and variance-covariance regularization under matched neural encoder architectures and label budgets. We distinguish information preservation, accessibility, invariance, identifiability and prediction. Selected research through November 2026 is discussed alongside open problems. The accompanying executable lab is educational, not a replication of large-scale published models.

## Contents

1. Representation as a computational choice
2. Geometry and linear probes
3. Why distributed representations generalize
4. Depth and compositionality
5. From greedy pretraining to foundation models
6. Transfer, domain adaptation and few-shot learning
7. When unlabeled data cannot help
8. Contrastive learning from scratch
9. Collapse and VICReg
10. Distillation, masked learning and JEPA
11. Multimodal representations and zero-shot learning
12. Causality, disentanglement and shortcuts
13. Current research and unresolved questions
14. Follow-along experimental laboratory
15. Results, limitations and extensions
16. References

## 1. Representation is a computational choice

A representation is not merely a convenient format for data. It changes the operations that become easy to perform. Finding an item in an unsorted array generally requires a linear scan, whereas a sorted array permits binary search. Sorting does not invent information about the items; it organizes existing information for a particular operation.

The same principle applies to learning. Let X be an observation, Y a target, and Z = fθ(X) an encoded representation. A predictor gψ receives Z rather than X. The complete model is gψ(fθ(X)). In supervised learning, gradients of a task loss train both mappings. In self-supervised learning, the encoder instead receives a training signal derived from observations themselves (Bengio et al., 2013; Goodfellow et al., 2016).

An embedding usually refers to a vector representation. A latent variable is a variable not directly observed in a probabilistic model. The terms overlap but are not interchangeable. A learned embedding need not have a probabilistic generative interpretation, and a latent variable need not be a continuous vector.

A good representation is task-dependent. An image representation invariant to color could help recognize shapes but harm a task that detects traffic-light states. A text embedding insensitive to word order might support topic retrieval while failing to distinguish who acted on whom. The goal is not maximum invariance. It is invariance to changes that should not alter the answer.

## 2. Geometry and linear probes

Suppose four examples occupy the corners of a square, with labels given by XOR. No straight line separates the positive examples from the negative examples. Introduce a nonlinear feature z = x₁x₂ for inputs encoded as −1 and +1. The label is now linearly accessible: a threshold on z solves the problem.

```python
import numpy as np
x = np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
y = (x[:,0] != x[:,1]).astype(int)
z = x[:,0] * x[:,1]
assert np.array_equal((z < 0).astype(int), y)
```

The nonlinear feature did the difficult work. The classifier only needed a threshold. This is why researchers often freeze an encoder and train a linear probe. It tests whether a chosen property is accessible to a simple decision rule. It does not establish that the original network uses that property causally.

For a fixed deterministic encoder, the data processing inequality states I(Y;Z) ≤ I(Y;X). Encoding cannot create new label information from the observation. But finite-sample learning can improve because the representation changes the effective geometry, reduces nuisance variation, and imposes useful inductive bias. The encoder's parameters can also contain knowledge learned from other training observations. There is no contradiction between the inequality and better downstream accuracy.

A probe with too much capacity may learn the task independently of the encoder. A weak probe may miss information that remains present in a nonlinear form. Use raw inputs, random features, simple projections and multiple probe capacities as controls.

## 3. Distributed representations and combinatorial generalization

Chapter 15 contrasts symbolic codes with distributed codes (Goodfellow et al., 2016). Imagine describing an object using three independent binary attributes: round, red and metallic. Eight combinations are possible with only three switches. A one-hot representation of those combinations would need eight mutually exclusive entries.

With n binary features, there are at most 2ⁿ codes; with k possible values per feature, at most kⁿ. This is a counting argument, not a claim that a neural network can realize every combination or label each arbitrarily. For n hyperplanes in general position in d-dimensional space, the maximum number of regions is the sum of binomial coefficients C(n,j) for j from 0 to d. For fixed d this grows polynomially with n; when d ≥ n it reaches 2ⁿ.

The statistical advantage appears when the task can reuse attributes across combinations. A learner that has seen red circles and blue squares may recognize a red square by recombining shape and color features. A lookup table trained only on complete combinations lacks that structural bias.

```python
from itertools import product
codes = list(product([0, 1], repeat=3))
assert len(codes) == 8
```

A learned vector is not automatically a disentangled code. Neural embeddings often distribute information across many directions, and rotations can preserve distances while changing individual coordinates. A meaningful axis must be established through evidence beyond inspecting its magnitude.

## 4. Depth: computation through reusable intermediate concepts

A deep network composes transformations: f = fL ∘ ... ∘ f1. Each layer can reuse the output of preceding layers. For vision, local patterns can contribute to shapes, which contribute to objects; this is an intuition, not a rule that every layer follows a neat hierarchy.

Universal approximation results show that sufficiently wide shallow networks can approximate broad classes of functions. They do not show that such approximation is efficient. Depth-separation results demonstrate families of functions that deep architectures represent much more compactly than specified shallow architectures (Telgarsky, 2016). This is an existence result under assumptions, not proof that deeper models always generalize better.

A useful practical distinction is between representational capacity, optimization and generalization. A deeper network may express a function but fail to discover it; a smaller model may generalize better because its restrictions match the task. Compare architectures at equal compute and parameter budgets rather than assuming depth is free.

## 5. The historical path: greedy layer-wise pretraining

In the mid-2000s, training deep fully connected networks was difficult. Hinton et al. (2006) trained deep belief networks using layerwise learning; Bengio et al. (2007) investigated greedy training of deep networks. The key procedure was to train a shallow representation learner, freeze it, transform the training data, and train the next representation learner on those features.

```text
X → train encoder 1 → H1
H1 → train encoder 2 → H2
H2 → train encoder 3 → H3
Compose encoders → attach task head → optionally fine-tune
```

Erhan et al. (2010) studied how unsupervised pretraining changed optimization trajectories and generalization. Pretraining can influence which solutions supervised optimization reaches, and can transfer knowledge of the input distribution. Its effect is not guaranteed positive. The historical discussion in Chapter 15 concerns greedy layerwise pretraining specifically, not today's entire pretraining paradigm.

Modern residual connections, initialization, normalization and optimizers made joint training practical. Yet the idea of learning reusable features before solving a target task survived. BERT (Devlin et al., 2019) learns contextual representations through masked language modeling; autoregressive language models learn to predict future tokens. Both can transfer knowledge to downstream tasks, although the objectives differ. A pretrained language model is not simply a stack of separately trained autoencoders.

Frozen feature extraction keeps encoder parameters fixed. Fine-tuning updates some or all of them. Parameter-efficient adaptation modifies a small fraction of trainable parameters or introduces additional parameters, as in LoRA (Hu et al., 2022). Freezing is economical and reduces overfitting risk in some settings; fine-tuning may better adapt to a task but can lose useful existing behavior.

## 6. Transfer learning, domain adaptation and few-shot learning

Transfer learning uses knowledge from a source task or distribution to help a target task. Domain adaptation typically retains a prediction task while changing the input distribution. For instance, a detector trained on daylight images may need to operate at night. The label definition stays fixed, but observations change. Domain generalization seeks to handle unseen domains without using target-domain samples during training. These protocols should not be conflated.

Let P_s(X,Y) and P_t(X,Y) describe source and target distributions. Covariate shift assumes P_s(Y|X) = P_t(Y|X) while P(X) changes. Label shift assumes P(X|Y) remains stable while P(Y) changes. Concept shift changes the conditional itself. Aligning marginal features cannot fix arbitrary concept shift. Under some shifts it can even remove useful information (Ben-David et al., 2010).

Few-shot learning uses a small labeled support set to classify a separate query set. One-shot means one example per class in the usual classification convention. Zero-shot requires a description or another source of knowledge connecting the new task to the learned space; no labeled examples of the target task are supplied. Prototypical networks (Snell et al., 2017) classify by distance to a support-class mean.

```python
import torch
# support: [classes, shots, dimension]; query: [batch, dimension]
def classify(support, query):
    prototypes = support.mean(dim=1)
    return torch.cdist(query, prototypes).argmin(dim=1)
```

Our lab instead uses logistic regression probes, fitting one on a fixed label budget per class. The encoder receives the unlabeled training images, including the examples later selected for the probe, but never the held-out test images. This is label-efficient within-domain learning, not a cross-dataset transfer benchmark. The noisy held-out images test a controlled input shift.

## 7. Why unlabeled data sometimes tells us nothing about labels

Suppose X is uniformly distributed over [0,1]. In one world Y is 1 when X exceeds 0.5; in another Y is an independent fair coin. Both worlds have exactly the same input density. No amount of unlabeled X can tell us which labeling rule is correct.

By contrast, suppose X comes from three well-separated Gaussian components and Y indicates the component. Observing unlabeled data reveals cluster structure; a few labels may establish the correspondence between clusters and classes. This is the cluster assumption described in Chapter 15. It can fail when class boundaries cut through high-density regions or when clusters reflect nuisance factors rather than categories.

This explains why a self-supervised objective embeds assumptions. Cropping, augmentation, masking and temporal pairing specify which differences should be ignored and which should remain. They provide information beyond the marginal distribution alone.

## 8. Contrastive learning: make matching views agree

SimCLR (Chen et al., 2020) uses two independently augmented views of each image. An encoder and projection head produce embeddings. The two views of the same image form a positive pair; other views in the batch provide negatives. Our implementation simplifies the design by directly optimizing a small encoder without a separate projection head.

For normalized embeddings u and v, cosine similarity is uᵀv. Given anchor i and its positive j, the NT-Xent loss is the negative log of exp(s(i,j)/τ) divided by the sum of exp(s(i,k)/τ) over k ≠ i. Temperature τ controls how strongly the softmax focuses on highly similar candidates. Very low temperatures can amplify difficult negatives, including false negatives from the same semantic class.

```python
import torch
from torch.nn import functional as F

def contrastive(a, b, t=0.2):
    z = F.normalize(torch.cat([a, b]), dim=1)
    n = len(a)
    logits = z @ z.T / t
    mask = torch.eye(2*n, dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(mask, float('-inf'))
    target = (torch.arange(2*n, device=z.device) + n) % (2*n)
    return F.cross_entropy(logits, target)
```

For N=128, concatenation produces 256 embeddings and a 256×256 similarity matrix. The diagonal is removed because self-similarity is not a useful positive target. Each row has one positive index. Cross-entropy uses log-sum-exp for numerical stability. This requires quadratic pairwise memory in batch size; MoCo (He et al., 2020) uses a momentum encoder and a queue to expand the set of negatives without requiring the entire set in one batch.

The assumptions matter: two corrupted views of the same digit should retain digit identity, but augmentations that transform a six into a nine could teach harmful invariance. Distinct images of the same digit are treated as negatives in our instance-discrimination objective. This partly explains why high-dimensional instance discrimination need not optimize class separation.

## 9. The collapse problem and VICReg

Why not simply minimize squared distance between representations of two views? If f(x) = c for every x, then every pair matches exactly. The objective is minimized, but the representation has no discriminative information. This is representational collapse.

VICReg (Bardes et al., 2022) introduces three terms. Invariance minimizes MSE between paired embeddings. Variance penalizes per-coordinate standard deviations below a target γ, usually one in the projected space. Covariance penalizes off-diagonal entries of the sample covariance. With centered embedding matrix Z of shape N×d, C = ZᵀZ/(N−1). Penalizing off-diagonal squares reduces linear redundancy; zero covariance does not imply statistical independence except under additional assumptions.

```python
def regularize(z):
    z = z - z.mean(0)
    std = (z.var(0, unbiased=True) + 1e-4).sqrt()
    cov = z.T @ z / (len(z)-1)
    off = cov - torch.diag(torch.diag(cov))
    return F.relu(1-std).mean(), off.square().sum()/z.shape[1]

def vicreg(a, b):
    va, ca = regularize(a)
    vb, cb = regularize(b)
    return 25*F.mse_loss(a,b) + 25*(va+vb)/2 + ca+cb
```

The variance and covariance terms operate on both views. Our code applies the original-style weights directly to the encoder outputs, without a large projector. Barlow Twins (Zbontar et al., 2021) instead normalizes representations and encourages their cross-correlation matrix to resemble identity. Both aim to retain information while matching views, but their optimization and scale properties differ.

A useful diagnostic is effective rank. Let λᵢ be eigenvalues of the centered embedding covariance, normalized into probabilities pᵢ. Effective rank is exp(−sum pᵢ log pᵢ). It measures how evenly variance occupies available dimensions. It is insensitive to global rescaling, so also measure feature standard deviation. A nearly constant vector may retain tiny differences that a standardizing probe amplifies. Collapse is therefore not established by one diagnostic alone.

## 10. Distillation, masked modeling and predictive representations

BYOL (Grill et al., 2020) trains an online network to predict the target network's representation of another view. The target parameters track an exponential moving average of the online network. SimSiam (Chen & He, 2021) uses a predictor and stop-gradient without a momentum teacher. Neither requires explicit negatives. Their success depends on architecture, optimization and asymmetry; stop-gradient by itself is not a universal guarantee against collapse.

DINO (Caron et al., 2021) uses self-distillation between teacher and student vision transformers, with centering and sharpening of teacher outputs. DINOv2 (Oquab et al., 2023) and DINOv3 (Siméoni et al., 2025) extend the strategy toward general-purpose visual features. DINO-style feature learning differs from reconstructing pixel intensities: the model learns to match distributions over teacher outputs. Dense patch features can support segmentation and correspondence, while pooled features support recognition.

MAE (He et al., 2022) masks image patches and reconstructs missing pixels with a lightweight decoder. Only visible patches enter its encoder. The reconstruction signal still concerns observations. I-JEPA (Assran et al., 2023) instead predicts embeddings of target regions from context embeddings. A target encoder provides feature targets, and a predictor receives information about target locations. The motivation is to avoid spending all capacity on unpredictable pixel details. This is not equivalent to simply deleting an autoencoder's decoder: target selection, teacher updates and architecture matter.

Consider a video of a ball moving across a table. Pixel prediction must account for texture, illumination and occlusion. A representation predictor might focus on position and velocity. But if it ignores the ball because it occupies few pixels, it becomes useless for control. This is the modern form of the small-object salience problem in Chapter 15. Prediction in latent space is useful only when the latent retains the information relevant to the desired task.

V-JEPA 2 (Assran et al., 2025) investigates video-based predictive representations and action-conditioned prediction for planning. A world model generally predicts a future state given current state and possibly action; latent prediction without actions does not automatically enable intervention or planning. Real planning additionally needs suitable actions, a goal criterion and validation of predicted outcomes.

## 11. Multimodal learning and zero-shot classification

CLIP (Radford et al., 2021) learns image and text encoders jointly from paired observations. For N aligned pairs, let U and V be normalized image and text embedding matrices. The similarity matrix S = UVᵀ/τ has aligned pairs on its diagonal. A symmetric cross-entropy loss trains image-to-text and text-to-image retrieval.

```python
def clip_loss(images, texts, temperature=.07):
    images = F.normalize(images, dim=-1)
    texts = F.normalize(texts, dim=-1)
    scores = images @ texts.T / temperature
    labels = torch.arange(len(images), device=images.device)
    return (F.cross_entropy(scores, labels) +
            F.cross_entropy(scores.T, labels))/2
```

At inference, embed a set of text prompts describing classes and compare each image with the corresponding text vectors. This creates a classifier without fitting labeled target images. It is zero-shot with respect to that evaluation dataset; the pretraining corpus may already contain relevant concepts. Prompt wording and data contamination affect the interpretation.

SigLIP (Zhai et al., 2023) uses a pairwise sigmoid objective instead of softmax normalization over all pairs. Localized CLIP-style approaches such as CLOC (Chen et al., 2025) learn regional embeddings to support grounding and retrieval. Global similarity may be insufficient for determining which object has which attribute or where it appears.

A useful retrieval system evaluates Recall@K, mean reciprocal rank and hard negatives. Evaluate captions with swapped attributes, negation and spatial relations. An embedding that retrieves the correct topic but reverses a relationship is not necessarily fit for reasoning.

## 12. Causal factors, disentanglement and the shortcut problem

The source chapter proposes that a useful representation could recover factors that generate observations. Let H contain underlying factors such as shape, illumination and position, and X = g(H,ε). If Y is one factor or a function of several, discovering those factors could simplify prediction. However, observational data alone may not identify the true factors.

If H has a distribution p and T is an invertible transformation, the same observed distribution can be generated using H′ = T(H) and g′ = g ∘ T⁻¹. Without further restrictions, infinitely many alternative latent coordinate systems can describe identical observations. Locatello et al. (2019) show limitations of unsupervised disentanglement without inductive biases. Their later work (2020) demonstrates how paired observations with shared factors can provide additional identification information.

Independence, sparsity and interpretability are different properties. Two independent coordinates need not be the true causes; causal variables can themselves be dependent. Schölkopf et al. (2021) frame causal representation learning as discovering high-level variables and their mechanisms from observations. Interventions, temporal structure, multiple environments and known symmetries can constrain the problem, but the guarantees depend on assumptions (Yao et al., 2024).

A shortcut occurs when the predictor uses an easy correlate rather than the feature that remains reliable across environments (Geirhos et al., 2020). Imagine training a shape classifier where circles are usually red and squares blue. Color predicts the training labels but fails when the colors are swapped. An objective that ignores color may help shape recognition and harm color recognition. This is why a general-purpose encoder may need to preserve information that a task-specific encoder discards.

The generic clues in Chapter 15 remain useful: smoothness, linearity, multiple explanatory factors, causal structure, hierarchy, shared factors across tasks, manifold structure, clustering, temporal coherence, sparsity and simple dependencies. Each is a hypothesis about the data. None is a universal truth. For example, smoothness alone cannot solve arbitrary high-dimensional problems, and temporal coherence fails when relevant events change abruptly.

## 13. Selected research advances through November 2026

### Dense predictive features: V-JEPA 2.1

V-JEPA 2.1 (2026) explores dense video representations and hierarchical self-supervision at intermediate layers. The authors report improvements on action anticipation and robotic grasping in their evaluated configurations. The broader question is whether representations designed for global prediction preserve sufficiently precise spatial features for downstream control. Read the [paper](https://arxiv.org/abs/2603.14482).

### Frozen teachers versus moving teachers

Rethinking JEPA (ICLR 2026) studies compute-efficient video self-supervision using frozen teachers. A fixed target can simplify training and permit a student architecture different from the teacher. The trade-off is that the student may inherit the teacher's blind spots. A controlled comparison should include teacher pretraining cost rather than counting only the student run. [Paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e6d1d6195f6f3e32a930643e0ef46332-Abstract-Conference.html).

### Var-JEPA: prediction meets probabilistic generation

Gögl and Yau (2026) explore a variational formulation connecting representation prediction with generative self-supervision. This is useful for asking how uncertainty should be represented when multiple plausible future states exist. A deterministic latent prediction can average distinct possibilities, just as pixel MSE can blur images. [ICML paper](https://proceedings.mlr.press/v306/gogl26a.html).

### PhiJEPA: November 2026

The November 20 preprint PhiJEPA investigates denoising latent predictions for visual representation learning. It is a recent example of the convergence between denoising and predictive objectives. The research question for an independent replication is whether denoising helps under matched compute, teacher and downstream evaluation. [Preprint](https://arxiv.org/abs/2611.27516).

### Predictive representations for depth and action

JEPADepth (2026) investigates masked predictive representation learning for monocular depth estimation. V-JEPA Policy (September 2026 preprint) builds a world-action model using a frozen V-JEPA 2.1 encoder. These studies illustrate the distinction between visual recognition and representations adequate for physical reasoning or control. Neither establishes universal physical understanding. [JEPADepth](https://arxiv.org/abs/2607.26600); [V-JEPA Policy](https://arxiv.org/abs/2609.37250).

### Causal representation learning for dynamics

Baumgartner et al. (2026) investigate identifiability of dynamical system parameters using local state-dependent causal structure. The work makes explicit how recovery depends on information supplied by system dynamics and assumptions about the model. This is a different scientific goal from maximizing linear probe accuracy. [CLeaR paper](https://proceedings.mlr.press/v323/baumgartner26a.html).

### What remains unresolved?

First, we lack a universal evaluation for representation quality. Retrieval, classification, control, reconstruction and causal intervention all measure different things. Second, invariance can erase rare but crucial information. Third, avoiding collapse does not guarantee semantic structure. Fourth, latent variables are often non-identifiable from observation alone. Fifth, scaling can obscure whether improvements arise from the objective, data composition, architecture or compute. Sixth, the relationship between predictive representations and reliable long-horizon planning remains an empirical question.

A promising research program would compare objectives under equal encoder architectures, data and compute, then evaluate multiple downstream tasks, counterfactual shifts and uncertainty. This is proposed research, not a claim that our small lab solves these problems.

## 14. Follow-along laboratory: build representations from scratch

The companion repository contains a notebook and a complete executable experiment. The dataset is bundled with scikit-learn; no external checkpoint or GPU is needed. Create a Python environment, install requirements, and run the notebook or `python lab.py`.

### Lesson 1: establish the data boundary

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
X, y = load_digits(return_X_y=True)
X = X.astype('float32') / 16
X, T, y, t = train_test_split(X, y, test_size=.25,
                              random_state=42, stratify=y)
```

There are 1,347 training examples and 450 held-out examples. The encoder only sees X; labels y are used for downstream probe fitting and stratification. T is never used for fitting encoders or scalers. One split cannot establish generalization across independent populations.

### Lesson 2: build simple baselines

Use raw pixels and PCA, then an untrained network with the same architecture as the trained models. PCA fits only the training observations. It preserves high-variance directions, not necessarily semantic factors. Random features test whether learned weights add value beyond a nonlinear architecture.

```python
from sklearn.decomposition import PCA
pca = PCA(16).fit(X)
z_train = pca.transform(X)
z_test = pca.transform(T)
```

### Lesson 3: build the shared encoder

```python
from torch import nn
encoder = nn.Sequential(nn.Linear(64,128), nn.ReLU(),
                        nn.Linear(128,16))
```

A batch of 128 images becomes a matrix of shape 128×16. The encoder contains 10,384 trainable parameters: 64×128+128, then 128×16+16. The reconstruction baseline adds a decoder; its training budget is therefore not exactly compute-matched to the other objectives. The main control is the identical encoder architecture.

### Lesson 4: learn by reconstructing

```python
decoder = nn.Sequential(nn.Linear(16,128), nn.ReLU(),
                        nn.Linear(128,64), nn.Sigmoid())
x = torch.tensor(X[:128])
loss = F.mse_loss(decoder(encoder(x)), x)
loss.backward()
```

This is a single backward pass, not a trained network. The full experiment uses Adam with learning rate 0.002, 50 epochs and batch size 128. Inspect loss curves, but do not compare the absolute numerical value of reconstruction loss to contrastive loss: the units differ.

### Lesson 5: learn by matching views

```python
def augment(x):
    return (x + .18*torch.randn_like(x)).clamp(0,1)
a = encoder(augment(x))
b = encoder(augment(x))
loss = F.mse_loss(a,b)
```

Train with this objective first. Observe the variance of representations. Then substitute the contrastive or VICReg losses introduced in Sections 8 and 9. All three receive identical types of corruption. Noise is regenerated per view and batch. The clipping means the noise distribution is bounded and not exactly Gaussian after corruption.

### Lesson 6: freeze and probe

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import numpy as np

def label_subset(y,k,seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.choice(np.flatnonzero(y==c),k,
                           replace=False) for c in np.unique(y)])

with torch.no_grad():
    z_train = encoder(torch.tensor(X)).numpy()
    z_test = encoder(torch.tensor(T)).numpy()
ix = label_subset(y,1,1000)
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
clf.fit(z_train[ix], y[ix])
print(clf.score(z_test,t))
```

Here the encoder must already have been trained; otherwise the code is a random-feature baseline. The scaler sees only the labeled subset. A common error is fitting it on the full test representation. The actual lab repeats this procedure with 1, 5, 20 and 100 labels per class, and uses matched subsets for every method in a run. Subsets at different budgets are not explicitly nested.

### Lesson 7: evaluate distribution shift and collapse

Generate one test noise tensor with a fixed seed. Scale it by 0.35, clip intensities, and evaluate the same trained probes. Do not retrain on corrupted test images. Record feature standard deviation and effective rank on clean training representations. This distinguishes low-amplitude embeddings from embeddings with variance concentrated in a few directions.

[Insert Figure 2: outputs/collapse.png]

*Figure 2. Mean feature standard deviation by method. This is scale-dependent and should be interpreted with effective rank and downstream accuracy, not as a standalone quality score.*

## 15. Experimental results and interpretation

All values below are original measurements, averaged across seeds 0, 1 and 2; the probe subset also changes across seeds. Each encoder is evaluated on the same 450 held-out examples.

**pixels:** 1 labels/class: 56.37% clean, 34.30% noisy; 5 labels/class: 81.48% clean, 38.89% noisy; 20 labels/class: 92.15% clean, 43.26% noisy; 100 labels/class: 96.15% clean, 34.59% noisy.

**pca:** 1 labels/class: 48.74% clean, 38.74% noisy; 5 labels/class: 80.30% clean, 61.63% noisy; 20 labels/class: 91.41% clean, 72.30% noisy; 100 labels/class: 93.85% clean, 76.59% noisy.

**random:** 1 labels/class: 43.26% clean, 28.07% noisy; 5 labels/class: 68.44% clean, 38.00% noisy; 20 labels/class: 79.56% clean, 41.33% noisy; 100 labels/class: 82.81% clean, 41.04% noisy.

**ae:** 1 labels/class: 60.44% clean, 48.52% noisy; 5 labels/class: 82.22% clean, 61.26% noisy; 20 labels/class: 90.37% clean, 68.22% noisy; 100 labels/class: 93.63% clean, 67.56% noisy.

**match:** 1 labels/class: 39.33% clean, 24.81% noisy; 5 labels/class: 56.74% clean, 30.81% noisy; 20 labels/class: 75.70% clean, 37.63% noisy; 100 labels/class: 80.44% clean, 39.93% noisy.

**contrastive:** 1 labels/class: 50.74% clean, 41.11% noisy; 5 labels/class: 78.22% clean, 63.11% noisy; 20 labels/class: 89.70% clean, 72.07% noisy; 100 labels/class: 92.22% clean, 73.85% noisy.

**vicreg:** 1 labels/class: 71.33% clean, 62.22% noisy; 5 labels/class: 85.33% clean, 73.70% noisy; 20 labels/class: 89.93% clean, 78.96% noisy; 100 labels/class: 93.11% clean, 79.48% noisy.

[Insert Figure 3: outputs/clean.png]

*Figure 3. Clean held-out accuracy by label budget, showing that the ranking changes as more labeled data becomes available.*

VICReg improves noisy one-shot accuracy by 27.92 percentage points over raw pixels. The gain does not persist in the same form for clean classification with many labels: raw pixels achieve 96.15% at 100 labels per class, whereas VICReg achieves 93.11%. PCA reaches 76.59% on noisy images at that budget, compared with 79.48% for VICReg. A simple baseline remains competitive.

The plain matching objective reduces the mean feature standard deviation to about 0.0000674. Yet its standardized probe achieves 80.44% on clean images at 100 labels per class. This is an instructive near-collapse rather than exact collapse: tiny residual differences remain available to the scaler. Effective rank averages about 5.9 for matching and 15.7 for contrastive learning, despite contrastive features not winning every classification task. Neither amplitude nor rank is a substitute for task evaluation.

The experiment uses one dataset and one split, three seeds, fixed hyperparameters and one synthetic corruption type. It compares simplified objectives, not original SimCLR or VICReg recipes at their published scale. It is not a comparison of equal FLOPs, and the encoder has seen the unlabeled probe-training inputs. The test data are held out, but there is no separate validation search. Do not select hyperparameters from these test results and then present the same test set as unbiased evidence.

### Exercises that become research questions

1. Change augmentation strength from 0.18 to 0.05 or 0.35. Does the clean/noisy trade-off change? Reserve a validation split to select it.
2. Remove the variance term from VICReg. Record the feature scale and rank, then restore it and remove covariance regularization instead.
3. Add a separate projector for contrastive learning and probe the pre-projector features. Keep the encoder identical.
4. Replace Gaussian noise with occlusion or spatial shifts. Use separate test sets and report the full corruption protocol.
5. Design a colored-shape dataset with a training correlation between color and shape; reverse the correlation in a held-out domain. Train probes for both attributes to distinguish desirable invariance from discarded information.
6. Implement a two-encoder image/text toy dataset with synthetic attribute descriptions and hold out combinations rather than random individual examples. Test zero-shot compositionality while carefully preventing leakage.
7. Extend the lab to a moving-dot sequence and compare next-frame prediction against prediction of known position and velocity. The latter uses privileged state supervision, so report it as a separate condition rather than self-supervision.

These exercises are proposed extensions, not completed benchmark results. They turn the claims in the literature into testable questions.

### A second executable experiment: when the wrong feature wins

The companion script `transfer.py` generates two-channel images of circles and squares. In 1,200 training examples, color matches shape identity with probability 0.98; in 600 independent test examples the probability is 0.02. The geometry is otherwise generated by the same procedure. A logistic regression on flattened channels achieves 99.75% training accuracy but only 33.50% on the reversed domain. Summing the channels before fitting the same classifier gives 99.83% training and 99.83% test accuracy. A handcrafted area-to-bounding-box ratio yields 99.25% and 99.50% respectively.

These are measured synthetic results, not causal discovery by a neural model. We deliberately supplied the knowledge that color is a nuisance for shape classification. The exercise demonstrates the value of a correct inductive bias and the danger of a misleading training distribution. If the target were color rather than shape, the invariant representation would be inappropriate. Run `python transfer.py` to reproduce the shift and change the correlation strength to investigate the transition.

The same script includes a toy zero-shot descriptor exercise: two binary attributes generate four combinations, mapped to observations through an invertible linear transformation. Fit a linear map from observations to attribute descriptors on three combinations, then retrieve the fourth among the candidate descriptors. It recovers the held-out combination [1, 1] exactly up to floating-point error. This illustrates compositional alignment under deliberately ideal assumptions; it is not a CLIP reproduction or evidence of natural-language zero-shot competence.

## Conclusion

Representation learning began as a response to a simple observation: information can be easy or difficult to use depending on how it is organized. Greedy pretraining, distributed codes, self-supervised invariance, multimodal alignment and latent prediction all instantiate that principle differently. Our experiments show that an encoder can make classification easier with very few labels, but can also suppress useful distinctions or nearly collapse. The next challenge is not merely to produce embeddings with high accuracy on one benchmark. It is to learn representations that preserve what matters across tasks, shifts and interventions, and to understand when those representations can be trusted.

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 15. [MIT Press](https://www.deeplearningbook.org/contents/representation.html).
- Bengio, Y., Courville, A., & Vincent, P. (2013). Representation learning: A review and new perspectives. [arXiv](https://arxiv.org/abs/1206.5538).
- Hinton, G. E., Osindero, S., & Teh, Y. W. (2006). A fast learning algorithm for deep belief nets. [DOI](https://doi.org/10.1162/neco.2006.18.7.1527).
- Bengio, Y., et al. (2007). Greedy layer-wise training of deep networks. [NeurIPS](https://proceedings.neurips.cc/paper/2006/hash/5da713a690c067105aeb2fae32403405-Abstract.html).
- Erhan, D., et al. (2010). Why does unsupervised pre-training help deep learning? [JMLR](https://www.jmlr.org/papers/v11/erhan10a.html).
- Telgarsky, M. (2016). Benefits of depth in neural networks. [COLT](https://proceedings.mlr.press/v49/telgarsky16.html).
- Devlin, J., et al. (2019). BERT. [NAACL](https://aclanthology.org/N19-1423/).
- Hu, E. J., et al. (2022). LoRA. [arXiv](https://arxiv.org/abs/2106.09685).
- Ben-David, S., et al. (2010). A theory of learning from different domains. [DOI](https://doi.org/10.1007/s10994-009-5152-4).
- Snell, J., Swersky, K., & Zemel, R. (2017). Prototypical networks for few-shot learning. [arXiv](https://arxiv.org/abs/1703.05175).
- Chen, T., et al. (2020). A simple framework for contrastive learning of visual representations. [ICML](https://proceedings.mlr.press/v119/chen20j.html).
- He, K., et al. (2020). Momentum contrast for unsupervised visual representation learning. [arXiv](https://arxiv.org/abs/1911.05722).
- Bardes, A., Ponce, J., & LeCun, Y. (2022). VICReg. [arXiv](https://arxiv.org/abs/2105.04906).
- Zbontar, J., et al. (2021). Barlow Twins. [ICML](https://proceedings.mlr.press/v139/zbontar21a.html).
- Grill, J.-B., et al. (2020). Bootstrap your own latent. [arXiv](https://arxiv.org/abs/2006.07733).
- Chen, X., & He, K. (2021). Exploring simple Siamese representation learning. [arXiv](https://arxiv.org/abs/2011.10566).
- Caron, M., et al. (2021). Emerging properties in self-supervised vision transformers. [arXiv](https://arxiv.org/abs/2104.14294).
- Oquab, M., et al. (2023). DINOv2. [arXiv](https://arxiv.org/abs/2304.07193).
- Siméoni, O., et al. (2025). DINOv3. [arXiv](https://arxiv.org/abs/2508.10104).
- He, K., et al. (2022). Masked autoencoders are scalable vision learners. [arXiv](https://arxiv.org/abs/2111.06377).
- Assran, M., et al. (2023). Self-supervised learning from images with a joint-embedding predictive architecture. [arXiv](https://arxiv.org/abs/2301.08243).
- Assran, M., et al. (2025). V-JEPA 2. [arXiv](https://arxiv.org/abs/2506.09985).
- Radford, A., et al. (2021). Learning transferable visual models from natural language supervision. [ICML](https://proceedings.mlr.press/v139/radford21a.html).
- Zhai, X., et al. (2023). Sigmoid loss for language image pre-training. [arXiv](https://arxiv.org/abs/2303.15343).
- Chen, H.-Y., et al. (2025). Contrastive localized language-image pre-training. [ICML](https://proceedings.mlr.press/v267/chen25ah.html).
- Locatello, F., et al. (2019). Challenging common assumptions in unsupervised disentanglement. [ICML](https://proceedings.mlr.press/v97/locatello19a.html).
- Locatello, F., et al. (2020). Weakly-supervised disentanglement without compromises. [ICML](https://proceedings.mlr.press/v119/locatello20a.html).
- Schölkopf, B., et al. (2021). Towards causal representation learning. [arXiv](https://arxiv.org/abs/2102.11107).
- Yao, D., et al. (2024). Unifying causal representation learning with the invariance principle. [arXiv](https://arxiv.org/abs/2409.02772).
- Geirhos, R., et al. (2020). Shortcut learning in deep neural networks. [arXiv](https://arxiv.org/abs/2004.07780).
- V-JEPA 2.1 (2026). Unlocking dense features in video self-supervised learning. [arXiv](https://arxiv.org/abs/2603.14482).
- Rethinking JEPA (2026). Compute-efficient video self-supervised learning with frozen teachers. [ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e6d1d6195f6f3e32a930643e0ef46332-Abstract-Conference.html).
- Gögl, M., & Yau, C. (2026). Var-JEPA. [ICML](https://proceedings.mlr.press/v306/gogl26a.html).
- PhiJEPA (2026). Denoising latent predictions for visual representation learning. [Preprint](https://arxiv.org/abs/2611.27516).
- JEPADepth (2026). Masked predictive representation learning for self-supervised monocular depth estimation. [Preprint](https://arxiv.org/abs/2607.26600).
- V-JEPA Policy (2026). Building effective world-action models on predictive visual latents. [Preprint](https://arxiv.org/abs/2609.37250).
- Baumgartner, M. W., Lei, A., Watson, J., & Posner, I. (2026). Disentangling dynamical systems: Causal representation learning meets local sparse attention. [CLeaR](https://proceedings.mlr.press/v323/baumgartner26a.html).
