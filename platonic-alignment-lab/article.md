# Do All AI Models Learn the Same World? The Strange Tension Between Convergence and Creativity

*The Platonic Representation Hypothesis, the geometry of neural networks, neural thickets, and what happens when AI agents stop merely describing the world and start exploring it.*

Two neural networks have never been trained together. One has learned from photographs. The other has learned from language. They have different architectures, different objectives, different parameters, and different ways of receiving information.

Yet their internal representations may be similar enough that we can translate between them.

This is the premise behind a remarkable research program led by MIT professor Phillip Isola and his collaborators. In 2024, their team proposed the Platonic Representation Hypothesis: different neural networks may increasingly converge toward a shared statistical model of the world.

Then the evidence became more complicated.

In 2026, researchers showed that some measures of alignment become inflated simply because representation dimensions increase. Other researchers found that the apparent similarity between vision and language models weakens when the evaluation demands fine-grained correspondence. Meanwhile, a separate line of work from Isola's group found that pretrained networks can contain diverse task-specialized solutions nearby in weight space.

And when researchers put AI agents on virtual islands with little direction, the agents did not all behave identically. They explored, built things, conducted experiments, and developed different histories.

How can intelligence become increasingly universal while its behavior becomes increasingly diverse?

To understand that tension, I built a small experiment. Two independent clouds of random Gaussian features achieved a centered kernel alignment (CKA) score of 0.942 as their dimensionality grew. They shared no latent signal whatsoever. A second experiment, in which two representations shared object categories but not instance-level details, achieved 100% class-level retrieval and only 1.95% exact-instance retrieval after learning a map from paired training examples.

The experiments are synthetic, not measurements of language or vision models. But they expose the difficulty of interpreting the word *same* when we talk about representations.

[Insert hero GIF: Platonic-Representation-Hero.gif]

This article is inspired by Phillip Isola's discussion on Machine Learning Street Talk. It follows the central scientific questions raised in that conversation, checks the primary literature, and develops a mathematical framework for thinking about convergence, abstraction, and open-ended intelligence.

## Table of contents

- What does it mean for two networks to represent the same thing?
- The mathematics of shared geometry
- The Platonic Representation Hypothesis
- Translating between models without paired data
- The measurement trap
- Two controlled experiments
- What compression leaves behind
- Neural thickets and diversity in weight space
- From representation learning to agent behavior
- Self-improvement and open-ended evolution
- A research agenda for convergence and divergence

## 1. The problem is older than deep learning

Imagine holding a sphere and a cube in your hands without ever having seen them. You know the sphere has no corners and the cube has flat faces. Now suppose you receive usable vision for the first time. Can you identify those objects visually without learning to associate the two senses?

William Molyneux posed a version of this thought experiment to John Locke in the seventeenth century. It asks whether information acquired through one sensory modality can be recognized in another.

The question is not purely philosophical. Held et al. (2011) studied newly sighted people following treatment for congenital blindness. Immediate cross-modal matching was poor, although the association between sight and touch developed rapidly.

That finding does not refute multimodal machine learning. Humans and neural networks learn under different circumstances. But it makes the underlying question precise: knowing a concept through one channel does not automatically mean its representation can be read through another.

In computer vision, a related surprise emerged in 2018. Pixel-level image distances often fail to reflect what humans perceive. Shift an image slightly and its pixel-wise error may increase, even though a person sees essentially the same scene. Alter the structure of an object while preserving many pixels and the human judgment can change dramatically.

Zhang et al. (2018) compared internal features from neural networks against human perceptual judgments. They found that learned representations from several architectures and training objectives offered useful perceptual distances, including networks not originally trained to imitate human judgments. Their LPIPS metric builds on that observation.

This was an early indication of something deeper. A representation trained to solve one problem could contain a geometry useful for another.

Neuroscientists already had a related methodological problem. How do we compare the activity of two brains, or a brain and an artificial network, when their individual neurons cannot be matched directly? Representational similarity analysis compares relationships among stimuli rather than requiring a direct correspondence among neurons (Kriegeskorte et al., 2008).

The same idea is central to the Platonic Representation Hypothesis.

## 2. What does it mean for two representations to be the same?

Suppose a vision model maps an image into a vector x, while a text model maps a caption of the same scene into a vector y. Comparing the individual coordinates of x and y is usually meaningless. Even networks with the same architecture can learn features in different coordinate systems.

Let Z be a matrix containing representations of n observations, each represented in d dimensions. If Q is an orthogonal matrix, then:

    Z' = ZQ
    Q Qᵀ = I

The coordinates change, but all pairwise inner products remain the same:

    Z' Z'ᵀ = Z Q Qᵀ Zᵀ = ZZᵀ

The same is true of Euclidean distances. The two embeddings have identical geometry up to a rotation or reflection.

A useful way to distinguish levels of agreement is to ask progressively stronger questions.

First, do two models organize broadly similar concepts near one another? Second, do they agree about which individual examples are close? Third, can a simple map convert their embeddings? Fourth, can one model use the mapped internal state to perform the same computation as the other?

These questions are related, but they are not interchangeable.

A model might put all photographs of cats into one region, and another might put all descriptions of cats into a corresponding region. Both have learned a category. Yet the image model may encode precise coat markings, whisker positions, lighting, and pose, while the text model may distinguish whether a cat belongs to a particular fictional story.

Shared concept structure and interchangeable experience are very different claims.

### Different projections of one world

We can formalize the intuition through a latent-variable model.

Let S denote the underlying state of a scene. We receive two observations:

    X ~ p(x | S)
    Y ~ p(y | S)

An image and its description are different stochastic views of S. A model trained on X learns f(X), and a model trained on Y learns g(Y).

If their learning objectives favor the useful latent factors of S, perhaps some parts of f and g become related. But there is a basic identifiability problem: the observations may not determine S uniquely, and the objectives need not reward the same details.

Suppose S = (C, V, T), where C is the common semantic category, V is a detail available mainly in vision, and T is a detail available mainly in language. A perfectly sensible vision representation could encode (C,V) while a text representation encodes (C,T).

No rotation can recover information absent from the input.

If V is independent of Y conditional on C, a text encoder cannot reconstruct V exactly from Y alone. Under that assumption, the conditional entropy H(V | Y, C) is positive. More parameters cannot eliminate that irreducible uncertainty.

This is not a proof against the hypothesis. It is a way of making its boundary visible: the shared structure is limited by what is observable and relevant.

## 3. The Platonic Representation Hypothesis

In the 2024 ICML position paper, Huh, Cheung, Wang and Isola surveyed evidence of representational convergence and measured similarities across vision and language models (Huh et al., 2024).

The paper's more ambitious proposal is that better learners, trained on different data drawn from the same world, might increasingly recover similar statistical structure. The philosophical metaphor is Plato's distinction between appearances and underlying forms.

I find the idea compelling because of a familiar engineering principle. If two systems are given different measurements of the same physical process, but both must predict its behavior accurately, they face some of the same constraints.

A language model describing a falling glass and a video model predicting its motion do not receive identical evidence. Nonetheless, both may have to encode regularities such as gravity, object persistence, and temporal causality to solve their respective tasks well.

There are several reasons for convergence.

One is richer supervision: a wide range of tasks rules out representations that work only in narrow circumstances.

Another is capacity: models with more representational resources may not need to discard as much useful information.

A third is pressure toward prediction. A model that identifies generalizable regularities can use them in many scenarios instead of memorizing each observation individually.

None of these pressures establishes a mathematical guarantee that all training paths converge to one canonical representation. Even a sufficiently expressive model can learn a useful invertible reparameterization, retain different nuisance features, or fit the data with a different algorithm. The original paper frames convergence as a hypothesis and discusses limitations.

The important question is not whether the idea sounds plausible, but what measurements can distinguish meaningful convergence from coincidence.

## 4. From CLIP to an unpaired Rosetta Stone

CLIP demonstrated the value of training image and text encoders together using a very large collection of image-caption pairs (Radford et al., 2021).

For in-batch normalized image embeddings v_i and text embeddings t_j, CLIP uses a similarity matrix:

    s_ij = (v_i · t_j) / τ

The temperature τ controls the sharpness of the contrastive distribution. A symmetric loss encourages matching images and captions to score highly relative to other candidates in the batch.

Here the alignment is explicitly imposed by supervision. This architecture is not, by itself, evidence that independently trained unimodal networks acquire a common representation.

But the Platonic hypothesis suggests a more surprising possibility: perhaps the geometry is already similar enough that paired supervision is not always necessary.

### Paired alignment: orthogonal Procrustes

Imagine having paired embeddings X and Y, each of shape n × d. After subtracting their means, we seek an orthogonal transformation R that minimizes:

    minimize ||XR − Y||²_F
    subject to RᵀR = I

Expanding the squared Frobenius norm leaves a term proportional to −tr(Rᵀ XᵀY). If we compute:

    XᵀY = U Σ Vᵀ

then one optimum is:

    R = U Vᵀ

This solution allows a reflection. A proper-rotation constraint would require an additional determinant correction, which is not needed for the general orthogonal alignment problem here.

In Python:

```python
import numpy as np

def fit_map(x, y):
    mx, my = x.mean(0), y.mean(0)
    u, _, vt = np.linalg.svd(
        (x - mx).T @ (y - my),
        full_matrices=False
    )
    return u @ vt, mx, my

R, mx, my = fit_map(x_train, y_train)
translated = (x_test - mx) @ R + my
```

An optional uniform scaling factor can account for different embedding magnitudes. For unequal dimensions, a practical method must specify how it projects the spaces or defines a rectangular alignment. The square formula above assumes the same width.

The key scientific requirement is to evaluate the map on held-out correspondences rather than the data used to fit it.

### What if the pairs are unknown?

In the unpaired setting, both the coordinate transformation and the correspondence must be estimated. For two sets of equal size n, one simplified formulation is:

    minimize ||XR − PY||²_F

where P is a permutation matrix and R is orthogonal. For more general unequal or weighted samples, the permutation can be replaced by an optimal-transport coupling with specified marginal distributions.

Grave, Joulin and Berthet (2019) developed a Wasserstein Procrustes approach for aligning independently learned embedding spaces. The optimization is nonconvex even though the paired orthogonal subproblem has a simple solution. Meaningful initialization and sufficient geometric asymmetry matter.

In October 2026, Schnaus et al. extended this direction in *Shared Geometry as a Rosetta Stone*. They found that independently learned unimodal embeddings could be aligned at a coarse level without paired alignment data. Their method estimates an orthogonal map through optimal transport and geometric initialization. They also show that the resulting connections can support cross-modal tasks and generative applications.

This is substantial evidence that alignment can be useful even when learned independently. But it does not establish universality at every scale, or eliminate possible overlap in the data and concepts learned by the modalities.

Consider an extreme example: a perfectly symmetric square has several equally plausible rotations. Its geometry alone does not tell us which corner represents which real-world object. If every class cluster has the same shape and arrangement, a correspondence may be fundamentally ambiguous.

Geometry is evidence for a mapping, not always a unique identifier of one.

### Plato's Key: can a model actually use another model's knowledge?

In December 2026, Cheng et al. published *Plato's Key*. Rather than only comparing embedding neighborhoods, they asked whether a transformed hidden state from one frozen language model can be used by another during inference.

The paper uses a simple affine mapping based on centering, orthogonal alignment and uniform scaling. Across 12 base language models in eight families, ranging from 1.5 to 27 billion parameters, their abstract reports a median retention of 72.5% of within-model fact-transfer accuracy on held-out facts.

That is a ratio to a within-model reference, not 72.5% absolute question-answering accuracy.

They also report that composing two learned maps across a model triple retained 97.9% of the direct-map accuracy in their evaluation. Their work describes cases where a transferred activation helps uncover facts the recipient fails to retrieve through ordinary prompting.

This goes beyond relationship similarity. It provides functional evidence that certain aspects of hidden factual representations are compatible across models.

It still does not prove that arbitrary hidden states can be exchanged, that all concepts are linearly aligned, or that entire models share exactly the same computational mechanism. A mapping that works for factual recall may fail for reasoning, fine-grained perception, or behavior governed by different post-training objectives.

## 5. How we measure convergence can change the conclusion

Before accepting an alignment number, we need to understand what produces it.

Suppose X and Y are matrices of representations of the same n observations. Their widths may differ. Center the columns of each matrix across observations, yielding Xc and Yc.

Define:

    K = Xc Xcᵀ
    L = Yc Ycᵀ

Linear centered kernel alignment is:

    CKA(X,Y) = <K,L>_F / (||K||_F ||L||_F)

Equivalently, it can be written using the squared Frobenius norm of XcᵀYc in the numerator and feature-space Gram norms in the denominator.

Kornblith et al. (2019) demonstrated the usefulness of CKA for comparing network representations. It is invariant to independent orthogonal transformations and isotropic scaling. It is not generally invariant to arbitrary invertible linear changes.

But the commonly used empirical, biased estimator has a subtle property.

### The geometry of independent high-dimensional noise

Take X and Y to be independent matrices whose entries are independent standard Gaussians. Let n observations remain fixed while the feature dimension d grows.

Define the centering matrix:

    H = I − (11ᵀ)/n

Then the centered sample-space Gram matrix is K = HXXᵀH. By the law of large numbers in the feature dimension:

    K / d → H
    L / d → H

for fixed n as d tends to infinity.

The two independent Gram matrices approach the same centering matrix. Thus their normalized Frobenius inner product approaches one.

Their raw CKA can become arbitrarily close to perfect despite the absence of shared information about observations.

The effect is not paradoxical. The geometry of high-dimensional independent random features has become dominated by a common sample-space pattern. A high score is measuring agreement of those matrices, not identifying a latent semantic signal.

### Measure the relevant null

A simple diagnostic is to randomly permute Y's observation order while keeping its representation geometry intact. Compute CKA on each shuffled pairing.

If a high observed score remains equally high after shuffling, it does not establish sample-specific correspondence.

The baseline matters: it can depend on sample size, representation dimension, covariance spectrum, clustering, and metric implementation. A permutation test assumes some form of exchangeability under its null. For grouped or dependent observations, the randomization must respect that structure.

In July 2026, Gröger, Wen and Brbic presented *Revisiting the Platonic Representation Hypothesis: An Aristotelian View* at ICML. Their permutation-based calibration revealed that increasing model width or depth can inflate similarity measures. After calibration, much of the reported global spectral convergence weakened, while local neighborhood agreement remained more defensible across modalities. They motivate an Aristotelian alternative focused on relations among nearby observations rather than a globally shared geometry.

Their framework is more rigorous than the simple shuffled-baseline subtraction used in my educational experiment. Do not confuse the two.

### The scale of the neighborhood

Another common measure compares the k nearest neighbors of the same observation in two representation spaces:

    overlap(i) = |N_X(i) ∩ N_Y(i)| / k

Average it across examples. If the models agree locally, the overlap rises.

But what counts as local changes with the dataset.

With only a few samples per class, a list of ten neighbors may effectively test whether two encoders agree about categories. With hundreds of thousands of observations in a single broad domain, the same k can demand far more specific relationships.

Independent random k-neighbor sets among n−1 candidates have expected overlap fraction k/(n−1). If both representations agree on classes but choose neighbors independently inside a class containing m examples, expected overlap instead approaches k/(m−1), assuming all neighbors remain within that class.

The choice of baseline therefore determines whether an observed result indicates agreement about categories or alignment of individual observations.

Koepke et al. (2026), in *Back into Plato's Cave*, investigated cross-modal convergence at larger evaluation scales. They report that the alignment found on roughly one thousand image-caption pairs deteriorates substantially when the evaluation grows to millions of samples. They also identify problems with assuming one-to-one image-caption relationships, and challenge the original claim of monotonic improvement with stronger language models.

Their analysis does not show that cross-modal alignment never exists. It challenges the strength and generality of the existing evidence, especially at fine granularity.

That distinction is why the next two experiments matter.

## 6. Two experiments I actually ran

The companion lab uses NumPy, three seeds, and no external models or datasets. Its purpose is to isolate mechanisms rather than reproduce the published neural-network experiments.

### Experiment A: can independent representations look aligned?

Generate two independent random embedding matrices with 128 observations. Increase their common width through 8, 32, 128, 512 and 2048. For each seed and width, calculate raw linear CKA and a null mean from 40 random row permutations of the second representation.

Here are the measured three-seed means.

- Width 8: observed CKA 0.052; shuffled baseline 0.058.
- Width 32: observed 0.206; shuffled 0.202.
- Width 128: observed 0.502; shuffled 0.500.
- Width 512: observed 0.801; shuffled 0.800.
- Width 2048: observed 0.942; shuffled 0.941.

The observed-minus-null score remained near zero throughout. This is an original synthetic demonstration of the high-dimensional null behavior, not a replication of the full ICML calibration methodology.

Why is this useful? If a researcher showed me the raw numbers without revealing the baseline, I might reasonably imagine two networks becoming increasingly aligned. In reality, the features were sampled independently in every condition. No learning took place at all.

### Experiment B: can two worlds agree about objects without agreeing about instances?

Generate eight categories with 64 observations per class. Represent every observation by concatenating an eight-dimensional class vector with eight dimensions of instance detail. The class vector is four times a one-hot encoding. Each detail vector is normally distributed.

Construct two conditions. In the shared-detail condition, Y is a rotated version of X and therefore contains the same instance information. In the private-detail condition, Y has the same class vector but independently sampled instance details, then undergoes a random orthogonal rotation.

Fit orthogonal Procrustes on 32 observations per class. Evaluate on the other 32 per class, 256 held-out observations overall. Measure linear CKA, five-neighbor overlap, class-level nearest-neighbor retrieval and exact-instance retrieval.

Under shared detail all four metrics were 1.0 across all three seeds, as expected for an exactly recoverable transformation.

Under private detail:

- CKA: 0.7852.
- Five-neighbor overlap: 17.81%.
- Class retrieval: 100%.
- Exact-instance retrieval: 1.95%.

The five-neighbor overlap expected from independent selections within the same held-out class is roughly 5/31 = 16.13% if neighbors never cross class boundaries. The exact-instance chance level given a correct class is 1/32 = 3.125%. Finite sample variation and the fitted map affect the observed result.

This experiment does not demonstrate that actual language and vision models have these scores. It deliberately manufactures shared categories and independent details to establish an important logical distinction.

A model can identify the right concept while failing to recover the precise observation.

[Optional measured figure: results/alignment.png, provided in the companion lab.]

The takeaway is not that CKA is useless, but that a single agreement metric cannot answer every question about a representation. The right evaluation depends on what we intend to transfer.

## 7. Compression: what intelligence remembers and what it discards

A pressure toward compression is central to the story. A good model does not need to store every observation as an independent object. It may learn regularities that allow it to explain many observations using a shared structure.

But compression is selective.

If we want to recognize whether an image contains a bicycle, we may regard the color of its spokes or a reflection on its frame as irrelevant. If we want to reproduce that particular photograph, those same details become part of the target.

Formally, a representation R can be useful for a task T when it retains predictive information I(R;T), while discarding irrelevant variation. A representation sufficient for one T is not automatically sufficient for another T'.

In December 2026, Harrington, Koepke and Efros published a related preprint on reconstructing real videos with a frozen generator. An agent proposes conditioning signals and iteratively adjusts them to match a real video. A text prompt can recover coarse scene structure; adding a carefully selected frame supplies important appearance information, while sketches contribute motion information.

This is a concrete illustration of the boundary between what a generative model already knows statistically and what it needs to know about a particular observation.

The generator can create a plausible chair from a description. That is not equivalent to reconstructing the exact chair in the original scene.

Research into synthetic data arrives at a complementary point. Baradad et al. (2021), in *Learning to See by Looking at Noise*, showed that structured procedural data can support useful visual learning even without ordinary natural-image datasets. The statistics of the noise matter.

Choi et al. (2026), in *Shaping Useful Noise*, examine the distribution of negative log-probability levels under a reference image-density model. Their proposed Energy-Level Distribution Distance compares how real and synthetic samples populate different likelihood regimes. They find that this information predicts aspects of downstream visual pretraining quality beyond several existing dataset metrics.

A distribution consisting of only high-probability examples may lack the range of variation necessary for learning. That is not an argument against compression. It is a reminder that learning useful invariants can require exposure to unusual observations.

### The structured-versus-entangled debate

Kumar et al. (2025) question whether good task performance implies good internal organization. Their Fractured Entangled Representation hypothesis contrasts networks trained to reproduce a target behavior with more deliberately structured representations. They find that equivalent output behavior can conceal very different arrangements of internal computation in their controlled setting.

In 2026, Sheppard et al. proposed Unified Factored Organizers: auxiliary autoencoder-based objectives that encourage a primary model to learn representations that are easier to compress. Their reported modular-arithmetic experiments show substantially earlier grokking under some configurations.

One important nuance in their results is that training-step reduction is not automatically the same as wall-clock speedup, because the auxiliary model and losses perform additional work.

These proposals invite us to separate questions that sometimes get collapsed together. Do models converge geometrically? Are their representations human-legible? Do they factor into reusable components? Can they generalize systematically?

A positive answer to one does not establish the others.

## 8. Neural thickets: maybe convergence leaves room for diversity

The Platonic hypothesis concerns relationships among representations. In 2026, Gan and Isola proposed a related but different picture of pretrained networks in *Neural Thickets: Diverse Task Experts Are Dense Around Pretrained Weights*.

Let θ₀ be pretrained parameters. Consider perturbed parameters:

    θ = θ₀ + δ
    δ ~ q(δ)

We can study the fraction of samples whose performance exceeds a threshold on a downstream task:

    p_task = Prδ[score(θ₀ + δ, task) ≥ threshold]

The researchers propose treating pretraining as the formation of a neighborhood containing many task-specialized solutions, rather than merely a single starting vector awaiting optimization.

They show that suitable experts are difficult to find by unguided sampling around small or inadequately pretrained models. In the larger, well-pretrained models studied, useful specialists can occupy a much greater fraction of an appropriately chosen neighborhood. Their sampling, selection and majority-vote approach is competitive with several post-training baselines in the reported setting.

This does not say all random perturbations are beneficial. The perturbation distribution, magnitude, parameterization, evaluation threshold, model and task are crucial. The weight-space distance itself is sensitive to parameter scaling and symmetries. Results on the studied models should not be generalized to every pretrained network.

Nevertheless, the hypothesis offers a way to reconcile convergence with plural behavior.

Suppose many large models learn broadly compatible representations of objects, relationships, and physics. They need not all adopt the same policy. Their pretrained weights can support different specialized responses selected by adaptation.

Think of a common map of a city. One person uses it to navigate quickly to work. Another chooses the route with the best architecture. Both know where the streets are. Their goals and actions differ.

Mathematically, the state representation and policy are separate objects:

    z = fθ(o)
    a ~ πφ(a | z, g, m)

The observation o maps to a latent representation z. Actions also depend on a goal g and memory m, alongside the learned policy parameters φ.

Even if two agents share fθ and φ, different goals, memories, histories or random decisions can generate divergent trajectories.

Thus model convergence in representational space does not imply behavioral convergence. Nor does variation in behavior necessarily demonstrate different world models.

## 9. What happens when models become agents?

This is where Isola's interview moved from geometry into ethology.

Ethology studies animal behavior. Applying a related observational lens to AI means studying what systems actually do over extended periods, especially when they are given capabilities rather than a detailed sequence of instructions.

In *Is this machine playing?*, Cloos et al. placed embodied AI coding agents in simulated islands. They could interact with objects and their surroundings, maintain records, and develop their own activities. Over thirty-hour runs, agents constructed towers, invented games, experimented with physical interactions, and created visual arrangements.

The project describes thirteen main runs with Claude-based agents; its expanded analysis also includes runs with GPT and Kimi agents. The authors examine play-like behavior using criteria drawn from existing work on play and consider whether exploration produces useful experience.

This is scientifically interesting precisely because the behaviors are not identical. Yet it would be a mistake to conclude from an agent arranging a heart or narrating sadness that it experiences human emotion. A linguistic report is an observable output, not a direct measurement of subjective experience.

The study's language-model judging, harness, action APIs, prompts, environment and inherited pretraining all influence what emerges. There are possible selection and interpretation effects in identifying play episodes. The appropriate scientific conclusion concerns the observed behavior under these conditions.

The research question becomes: do agents acquire reusable techniques through exploratory interaction?

For a frozen model, the relevant learning may occur through changes to context, external memory or executable tools, rather than altering weights.

We can describe an agent as:

    a_t ~ πθ(a | o_t, m_t)
    o_{t+1} ~ P(o | o_t, a_t)
    m_{t+1} = U(m_t, o_t, a_t, o_{t+1})

The base parameters θ can remain fixed while memory m changes. Therefore the system after thirty hours does not necessarily behave like a fresh instance.

This is a different form of adaptation than gradient-based learning. It is still worth studying, but we must keep vocabulary precise.

## 10. Can an agent teach itself?

In November 2026, Sundaram, Sancaktar and Isola explored *Do LLM Agents Still Need to Be Told How to Self-Improve?*

Their setting gives a frozen agent an overall learning goal, a computational budget, and tools for collecting experience and updating text artifacts. Rather than implementing a prescribed optimization loop for the agent, the researchers examine whether capable models construct learning procedures themselves in a gameplay domain.

The paper describes agents generating curricula, experimenting, and developing reusable context-based skills.

The key distinction is that this is not recursive weight improvement in an unconstrained environment. The base model is frozen, the resources and environment are specified, and the agent updates context-level artifacts. It can improve its behavior without becoming a fundamentally different pretrained model.

There is a useful argument here for studying the relationship between performance and task difficulty.

If a generated task is trivially solved, it provides little evidence of what the agent needs to improve. If the task is entirely impossible, it may provide weak information about which changes are constructive. Intermediate challenges can provide feedback that guides a curriculum.

But agents can also discover shortcuts, generate tasks biased toward what they already know, create ineffective instructions, or overfit an internal evaluation set. Self-improvement must ultimately be measured on tasks and instances withheld from the agent's optimization process.

A useful experiment would compare:

- A fixed base model with no external adaptation.
- A hand-designed curriculum.
- An agent-generated curriculum under matched resources.
- An agent with memory but no permission to create new tasks.
- An agent whose generated skills are evaluated on unseen task families.

The outcome should be judged against cost, held-out performance, robustness, and regressions, not just the complexity of the agent's self-generated artifacts.

## 11. Why open-endedness does not imply endless diversity

Open-ended learning differs from optimizing a fixed benchmark. Instead of finding the best solution to a static problem, we may search for novel artifacts, strategies, and environments that produce fresh opportunities.

Lehman and Stanley (2011) demonstrated that directly optimizing an objective can be deceptive: greedy progress toward the target may lead search into dead ends. Novelty search explores differing behaviors rather than rewarding only immediate progress toward a predefined goal.

Lehman et al. (2022), in *Evolution through Large Models*, showed how language models can act as mutation operators in evolutionary program search. Rather than mutating arbitrary characters, a language model uses learned programming structure to propose candidate changes.

Kumar et al. (2026), in *Digital Red Queen*, study continual adversarial adaptation in a bounded simulated programming game. Each round changes the effective objective through new opponents. Their results indicate increasing generality relative to held-out human-created artifacts.

Intriguingly, the paper also reports that behavior across independent runs becomes less diverse over time. Even a dynamic competitive environment can create convergence pressures.

This is an important correction to the simple story that pretraining converges while open-ended evolution diverges. Exploration can discover diversity, but selection may compress it again into reusable effective strategies.

We can think of a population as sampling behavior b from a distribution P_t(b). Search may increase coverage of a behavior space; competition may concentrate probability around effective strategies. Which dominates depends on the environment, the selection rule, diversity measures, memory, and interaction among agents.

If the environment keeps changing in relevant new ways, multiple strategies may coexist. If the most robust policy works across many circumstances, trajectories may converge despite a diversity of starting points.

Open-endedness is a scientific research problem, not a guarantee that novelty increases indefinitely.

## 12. A theory that could contain both convergence and divergence

At this point the debate looks less like a contradiction and more like a problem of confusing levels of description.

A representation of physical constraints can converge because successful predictions face shared evidence. A policy can diverge because different tasks reward different actions. Two policies can converge because they face similar selection pressures. And agents with identical pretrained parameters can diverge because the environment and memory histories differ.

I propose thinking about this as three interacting spaces.

**The representation space.** What information about observations is accessible, and what transformations preserve relationships among concepts?

**The parameter space.** What task-specific solutions are available around pretrained weights, and how does their density depend on training?

**The behavioral space.** What trajectories arise when policies interact with changing environments, goals and histories?

The papers discussed here each primarily illuminate one or more of these spaces. The Platonic and Aristotelian hypotheses concern representation geometry. Neural Thickets concerns the neighborhoods of learned parameters. Agent ethology and self-generated curricula concern trajectories and adaptation over time.

They are not competing answers to exactly the same mathematical question.

That helps explain the apparent tension from the interview: we might need shared statistical knowledge to act effectively in unfamiliar environments, while open-ended interaction generates experiences not determined by that knowledge alone.

This is a conceptual synthesis, not an established unified theory. Testing it requires measurements spanning all three spaces.

## 13. A possible original research project

I think a strong follow-up study would ask:

**When does a shared representation enable transfer, and when does it conceal task-relevant differences?**

Start with an environment whose latent factors are independently controllable: shape, color, position, texture, motion and a symbolic identity. Generate separate observations for two modalities, each exposing a chosen subset of factors.

Train small independent encoders using different objectives, such as reconstruction or masked prediction. Hold out complete combinations of factors and instances. Gradually increase training data and model width independently, rather than conflating them.

Measure raw and calibrated CKA, neighbor overlap across multiple k values, factor-specific probe performance, held-out cross-modal retrieval, and compositional out-of-distribution generalization. Include explicit paired alignment and unpaired alignment baselines.

The critical intervention is to change which factors are visible or relevant. If one modality never reveals texture, a model trained on it should not be credited with texture alignment merely because both modalities separate object classes.

A second experiment could freeze the encoders and train multiple downstream policies with distinct goals in a simple simulated environment. Measure whether representational similarity predicts behavior similarity after controlling for goals and information. Evaluate behavioral diversity using predefined descriptors rather than relying solely on an LLM judge.

A third experiment could sample controlled weight perturbations around different pretraining checkpoints, estimate task-expert density with confidence intervals, and compare it with representation and behavior alignment.

The main hypothesis is that convergence scores predict transfer only when the aligned factors are relevant to the receiving task. Under shared category but private detail, global similarity may overstate exact-instance transfer. Under divergent goals, similar representations may support dissimilar behavior.

A negative result would be valuable. Perhaps calibrated alignment does not predict transfer at all beyond simple measures of representation quality. Perhaps behavioral similarity is much more strongly explained by goal conditions than latent geometry. We should not predeclare the outcome.

The first phase is feasible with small synthetic datasets and a consumer GPU. The included NumPy lab is an initial measurement demonstration, not a trained version of this proposed research program.

## Conclusion

When I started investigating the Platonic Representation Hypothesis, the most appealing idea was that sufficiently good neural networks might independently learn the same underlying world.

The research is more subtle than that.

There is evidence that different models share substantial geometry, that embeddings can be aligned without explicit pairing, and that some transferred representations are useful inside other language models. There is equally important evidence that alignment depends on metric calibration, granularity, sample size and task.

There is also evidence that pretraining can make diverse specialized solutions accessible. Agents can accumulate different experiences, develop different context-based skills, and follow different trajectories. Yet even open-ended competition can generate convergence.

Intelligence may not be a choice between compression and creativity. It may require both the extraction of reusable regularities and the capacity to explore how those regularities can be combined in novel circumstances.

A model that knows a great deal about the world need not have experienced every possible future.

The question worth asking is not whether all intelligence eventually becomes identical. It is which aspects of intelligence are shared, which are contingent on experience, and how those two properties interact to produce useful new behavior.

## References and reading guide

The following is a broad, selected bibliography of the primary papers relevant to the supplied interview, plus foundational methods. It is not an exhaustive systematic review. Conference venues are listed where verified; other works are labeled as preprints.

### Foundations of representation and alignment

1. Kriegeskorte, N., Mur, M., & Bandettini, P. (2008). [Representational similarity analysis: connecting the branches of systems neuroscience](https://doi.org/10.3389/neuro.06.004.2008). Frontiers in Systems Neuroscience.
2. Held, R., et al. (2011). [The newly sighted fail to match seen with felt](https://www.nature.com/articles/nn.2795). Nature Neuroscience.
3. Zhang, R., Isola, P., Efros, A. A., Shechtman, E., & Wang, O. (2018). [The Unreasonable Effectiveness of Deep Features as a Perceptual Metric](https://arxiv.org/abs/1801.03924). CVPR.
4. Kornblith, S., Norouzi, M., Lee, H., & Hinton, G. (2019). [Similarity of Neural Network Representations Revisited](https://proceedings.mlr.press/v97/kornblith19a.html). ICML.
5. Grave, E., Joulin, A., & Berthet, Q. (2019). [Unsupervised Alignment of Embeddings with Wasserstein Procrustes](https://proceedings.mlr.press/v89/grave19a.html). AISTATS.
6. Radford, A., et al. (2021). [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html). ICML.
7. Baradad, M., et al. (2021). [Learning to See by Looking at Noise](https://arxiv.org/abs/2106.05963). NeurIPS.

### Convergence, critiques and transfer

8. Huh, M., Cheung, B., Wang, T., & Isola, P. (2024). [Position: The Platonic Representation Hypothesis](https://proceedings.mlr.press/v235/huh24a.html). ICML. [Project page](https://phillipi.github.io/prh/).
9. Kumar, A., Clune, J., Lehman, J., & Stanley, K. O. (2025). [Questioning Representational Optimism in Deep Learning: The Fractured Entangled Representation Hypothesis](https://arxiv.org/abs/2505.11581). Position preprint.
10. Koepke, A. S., Zverev, D., Ginosar, S., & Efros, A. A. (2026). [Back into Plato's Cave: Examining Cross-modal Representational Convergence at Scale](https://arxiv.org/abs/2604.18572). Preprint.
11. Gröger, F., Wen, S., & Brbic, M. (2026). [Revisiting the Platonic Representation Hypothesis: An Aristotelian View](https://proceedings.mlr.press/v306/groger26a.html). ICML.
12. Schnaus, D., Dagès, T., Cremers, D., Wang, X., & Isola, P. (2026). [Shared Geometry As A Rosetta Stone: Cross-Modal Alignment Without Paired Data](https://arxiv.org/abs/2610.09411). Preprint. [Code and project](https://dominik-schnaus.github.io/unpaired-rosetta/).
13. Cheng, V., Liu, J., Sul, S. H., Baig, Y., Yau, M., & Ré, C. (2026). [Plato's Key: The Shared Geometry of Language Models](https://arxiv.org/abs/2612.33762). Preprint.
14. Sheppard, T. X., Albalak, A., Lehman, J., & Stanley, K. O. (2026). [Are UFOs Real? Introducing Unified Factored Organizers](https://arxiv.org/abs/2611.11862). Preprint.
15. Choi, C. L., Torralba, A., Isola, P., & Jegelka, S. (2026). [Shaping Useful Noise: Energy Distributions Predict Visual Pretraining Quality](https://arxiv.org/abs/2611.11962). NeurIPS.
16. Harrington, A., Koepke, A. S., & Efros, A. A. (2026). [How Little Does a Frozen Video Generator Need to Reconstruct a Real Video? An Agentic Method for Video Inversion](https://arxiv.org/abs/2612.49467). Preprint.

### Diverse specialists, agents and open-endedness

17. Lehman, J., & Stanley, K. O. (2011). [Abandoning Objectives: Evolution Through the Search for Novelty Alone](https://doi.org/10.1162/EVCO_a_00025). Evolutionary Computation.
18. Lehman, J., Gordon, J., Jain, S., Ndousse, K., Yeh, C., & Stanley, K. O. (2022). [Evolution through Large Models](https://arxiv.org/abs/2206.08896). Preprint.
19. Gan, Y., & Isola, P. (2026). [Neural Thickets: Diverse Task Experts Are Dense Around Pretrained Weights](https://proceedings.mlr.press/v306/gan26a.html). ICML.
20. Cloos, N., Norelli, A., Durbin, D., Andreas, J., Rus, D., & Isola, P. (2026). [Is this machine playing?](https://machineplaying.org/paper/). Preprint. [Project](https://machineplaying.org/).
21. Sundaram, S., Sancaktar, C., & Isola, P. (2026). [Do LLM Agents Still Need to Be Told How to Self-Improve?](https://arxiv.org/abs/2611.23219). Preprint.
22. Kumar, A., Bahlous-Boldi, R., Sharma, P., Isola, P., Risi, S., Tang, Y., & Ha, D. (2026). [Digital Red Queen: Adversarial Program Evolution in Core War with LLMs](https://arxiv.org/abs/2601.03335). Preprint.

**Source and evidence note:** This article uses the supplied Machine Learning Street Talk interview transcript with Phillip Isola as a thematic backbone. The linked primary papers were identified through research searches. The interview's philosophical ideas are distinguished from tested findings. The companion experiment uses synthetic NumPy data, not trained deep networks. The original research protocol is proposed rather than executed, and its novelty remains to be established. Figures report measured toy results or clearly marked conceptual material.
