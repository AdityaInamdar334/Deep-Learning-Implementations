# How Does a 27B AI Model Fit Into 6 GB? Let's Run It Locally.

*A hands-on exploration of Ternary Bonsai 2.5, neural networks with three possible weight values, ultra-low-bit inference and running a 27-billion-parameter language model on consumer hardware.*

Imagine opening Hugging Face and downloading a 27-billion-parameter language model.

Normally, you would expect its full-precision weights to occupy more than 50 GB of storage.

Your ordinary MacBook probably cannot accommodate that comfortably.

Your gaming GPU might not have enough VRAM.

Even before generating a single token, you have encountered a hardware limitation.

Now imagine downloading a version of that model that occupies approximately 5.93 GB.

Not a smaller model with fewer transformer layers.

Not a model that activates only a fraction of its parameters through a mixture-of-experts architecture.

A compressed version of a 27B-class neural network whose language-model weights are represented using three possible values:

- Negative one.
- Zero.
- Positive one.

This is the idea behind Ternary Bonsai 2.5 27B, developed by PrismML.

The interesting question is not simply how the researchers compressed the model.

It is how much useful behavior survives when billions of neural network weights lose almost all their original numerical precision.

In this article, we will investigate the mathematics behind ternary neural networks, implement a simplified ternary layer ourselves, run Bonsai locally and evaluate its coding and agentic capabilities.

You can follow along on a MacBook, Mac mini or consumer GPU.

No paid inference API is required.

## Table of Contents

1. What Is Ternary Bonsai 2.5?
2. Why Language Models Require So Much Memory
3. What Does 1.58-Bit Quantization Actually Mean?
4. How Ternary Weights Represent Real Numbers
5. Building a Ternary Neural Network in Python
6. Packing Five Weights Into One Byte
7. Why Hadamard Rotations Matter
8. Training Neural Networks With Discrete Weights
9. Understanding Bonsai's Architecture
10. Can Your Computer Run Bonsai?
11. Installing and Running Bonsai Locally
12. Connecting Python to the Local Model
13. Experiment 1: Coding and Algorithmic Reasoning
14. Experiment 2: Building a Local AI Agent
15. Experiment 3: Speculative Decoding
16. Understanding the Published Benchmarks
17. Why Smaller Weights Can Improve Inference Speed
18. Benchmarking Bonsai on Your Own Hardware
19. Limitations and Experimental Disclosure
20. Final Thoughts and References
## 1. What Is Ternary Bonsai 2.5?

Ternary Bonsai 2.5 27B is an open-weight language model released by PrismML on November 24, 2026.

It is derived from Qwen3.8–27B and retains the underlying hybrid-attention architecture.

The model has approximately 27.36 billion total parameters, including its vision components and embedding parameters.

Its text-model weights use a ternary representation with group-wise scaling.

The smallest official PTQ1_0 checkpoint occupies approximately 5.93 GB, compared with the 53.8 GB full-precision reference reported by the developers.

That represents roughly a ninefold reduction in weight storage.

Bonsai 2.5 is particularly focused on:

- Agentic software engineering.
- Multi-step tool calling.
- Local document processing.
- Mathematical reasoning.
- Programming.
- Long-running autonomous workflows.

It is released under the Apache 2.0 license.

Official model repository:

<https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF>

Unlike conventional four-bit quantization, Bonsai restricts the underlying language-model weights to a ternary representation.

To understand why this is interesting, we need to examine what neural network parameters actually represent.

## 2. Why Language Models Require So Much Memory

A large language model contains billions of learned numerical parameters.

Most of its computation involves transforming vectors through matrix multiplication.

A simplified neural network layer performs:

```text
y = Wx + b
```

Here, W is a matrix of learned weights, x is the input representation and b is an optional bias.

During training, these weights are adjusted to improve the model's predictions.

A small portion of a weight matrix might look like this:

```python
weights = [
    [0.0341, -0.2187, 0.0023],
    [0.1945, -0.0821, 0.3176]
]
```

These values are typically stored using floating-point representations.

A 16-bit floating-point parameter requires two bytes.

For a hypothetical model containing exactly 27 billion parameters:

```text
27,000,000,000 × 2 bytes
= 54,000,000,000 bytes
= 54 GB
```

This is only the weight-storage requirement.

Actual inference also requires memory for:

- Attention caches.
- Intermediate activations.
- Runtime buffers.
- Temporary computational resources.
- Optional vision components.
- Speculative decoding heads.

Reducing the precision of the weights is therefore one of the most effective ways to make large language models accessible to ordinary hardware.

But how far can we reduce that precision?

## 3. What Does 1.58-Bit Quantization Actually Mean?

A binary value has two possible states:

```text
0 or 1
```

One bit is sufficient to represent those states.

A ternary value has three possible states:

```text
-1, 0, +1
```

These values are sometimes called trits.

According to information theory, the information required to represent one of three equally likely states is:

```text
log2(3) ≈ 1.585 bits
```

This is where the expression 1.58-bit neural network comes from.

However, it does not mean a computer physically allocates a fractional bit to every parameter.

Instead, multiple ternary values can be packed together into conventional binary storage.

The actual deployed storage requirement also includes scales, metadata and other representation overhead.

Bonsai's compact PTQ1_0 format is reported at approximately 1.76 bits per weight.

The distinction is important:

```text
1.585 bits:
The theoretical information content of
one equally probable ternary value.
1.76 bits:
The approximate deployed weight
representation reported for Bonsai.
```

The former describes an information-theoretic limit.

The latter describes an actual storage format.

## 4. How Ternary Weights Represent Real Numbers

At first glance, restricting neural network weights to three values seems excessively destructive.

Consider these original weights:

```python
weights = [
    -0.82,
    -0.41,
     0.03,
     0.37,
     0.91
]
```

A naive ternary representation might produce:

```python
ternary = [
    -1,
    -1,
     0,
     1,
     1
]
```

Clearly, we have lost numerical information.

The original values had different magnitudes, whereas the ternary values only encode three states.

To recover some magnitude information, we introduce a scale factor.

```text
W_approx = s × T
```

Where:

- T is a ternary weight matrix.
- s is a floating-point scaling factor.

For example:

```python
scale = 0.65
ternary = [-1, -1, 0, 1, 1]
reconstructed = [
    scale * value
    for value in ternary
]
print(reconstructed)
```

Output:

```text
[-0.65, -0.65, 0.0, 0.65, 0.65]
```

This is still an approximation, but it retains more information than the ternary values alone.

### Group-Wise Scaling

A single scale factor for an entire neural network would be too restrictive.

Different layers and different regions of a weight matrix have different numerical distributions.

Bonsai uses groups of 128 ternary weights with a shared FP16 scale.

Conceptually:

```text
Group 1:
128 ternary weights + scale 1
Group 2:
128 ternary weights + scale 2
Group 3:
128 ternary weights + scale 3
```

Each group can represent a different magnitude distribution.

This provides greater flexibility without requiring a separate floating-point scale for every parameter.

## 5. Building a Ternary Neural Network in Python

Before downloading billions of parameters, let's build a small educational demonstration.

Create a project directory:

```bash
mkdir bonsai-ternary-lab
cd bonsai-ternary-lab
python3 -m venv .venv
source .venv/bin/activate
pip install numpy torch matplotlib
```

Create `ternary_quantization.py`.

```python
import numpy as np

def ternarize(weights, group_size=128):
    weights = np.asarray(
        weights,
        dtype=np.float32
    )
    original_shape = weights.shape
    flat = weights.reshape(-1)
    padding = (
        -len(flat)
    ) % group_size
    padded = np.pad(
        flat,
        (0, padding)
    )
    groups = padded.reshape(
        -1,
        group_size
    )
    initial_scale = np.mean(
        np.abs(groups),
        axis=1,
        keepdims=True
    )
    initial_scale = np.maximum(
        initial_scale,
        1e-8
    )
    ternary = np.clip(
        np.round(groups / initial_scale),
        -1,
        1
    ).astype(np.int8)
    denominator = np.sum(
        ternary.astype(np.float32) ** 2,
        axis=1,
        keepdims=True
    )
    scales = np.divide(
        np.sum(
            groups * ternary,
            axis=1,
            keepdims=True
        ),
        denominator,
        out=np.zeros_like(initial_scale),
        where=denominator > 0
    ).astype(np.float16)
    reconstructed = (
        ternary.astype(np.float32)
        * scales.astype(np.float32)
    )
    reconstructed = reconstructed.reshape(-1)
    reconstructed = reconstructed[
        :len(flat)
    ].reshape(original_shape)
    return ternary, scales, reconstructed

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    weights = rng.normal(
        0,
        0.1,
        size=(1024, 1024)
    ).astype(np.float32)
    ternary, scales, reconstructed = (
        ternarize(weights)
    )
    mse = np.mean(
        (weights - reconstructed) ** 2
    )
    print("Original shape:", weights.shape)
    print(
        "Unique ternary values:",
        np.unique(ternary)
    )
    print("MSE:", float(mse))
    print(
        "FP16 reference bytes:",
        weights.size * 2
    )
    print(
        "Scale bytes:",
        scales.nbytes
    )
```

Run:

```bash
python ternary_quantization.py
```

This experiment converts a synthetic floating-point matrix into ternary values and reconstructs an approximate version of the original matrix.

The scale is refined using a least-squares calculation after the ternary assignments have been selected.

This is an educational approximation. It is not PrismML's actual quantization algorithm.

### Measuring Quantization Error

The reconstruction error can be expressed as mean squared error:

```text
MSE = mean((W - W_approx)^2)
```

A lower reconstruction error indicates that the quantized matrix more closely approximates the original weights.

However, weight reconstruction error is not equivalent to language-model quality.

Two weight matrices with similar reconstruction errors may behave differently when embedded inside a deep neural network.

We therefore need to evaluate downstream tasks as well.

## 6. Packing Five Weights Into One Byte

This is where ternary storage becomes particularly interesting.

A byte contains eight bits.

It can represent 256 different states.

Five ternary values can represent:

```text
3^5 = 243 states
```

Since 243 is smaller than 256, we can encode five ternary values inside one byte.

That gives us:

```text
8 bits / 5 weights
= 1.6 bits per weight
```

This is remarkably close to the theoretical 1.585-bit limit.

Let's implement it.

Create `packing.py`.

```python
import numpy as np

def pack_ternary(values):
    values = np.asarray(values)
    if not np.all(
        np.isin(values, [-1, 0, 1])
    ):
        raise ValueError(
            "Weights must be -1, 0 or 1"
        )
    values = values.astype(
        np.int16
    ).reshape(-1)
    original_length = len(values)
    digits = values + 1
    padding = (-len(digits)) % 5
    digits = np.pad(
        digits,
        (0, padding)
    )
    groups = digits.reshape(-1, 5)
    powers = np.array(
        [1, 3, 9, 27, 81],
        dtype=np.int16
    )
    packed = np.sum(
        groups * powers,
        axis=1
    ).astype(np.uint8)
    return packed, original_length

def unpack_ternary(
    packed,
    original_length
):
    packed = np.asarray(packed)
    if np.any(packed < 0) or np.any(
        packed > 242
    ):
        raise ValueError(
            "Invalid packed ternary byte"
        )
    packed = packed.astype(
        np.int16
    ).reshape(-1)
    if not (
        0 <= original_length
        <= len(packed) * 5
    ):
        raise ValueError(
            "Invalid original length"
        )
    digits = []
    for power in [1, 3, 9, 27, 81]:
        digits.append(
            (packed // power) % 3
        )
    values = np.stack(
        digits,
        axis=1
    ).reshape(-1)
    values = values - 1
    return values[
        :original_length
    ].astype(np.int8)

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    original = rng.choice(
        [-1, 0, 1],
        size=1_000_000
    ).astype(np.int8)
    packed, length = pack_ternary(
        original
    )
    restored = unpack_ternary(
        packed,
        length
    )
    assert np.array_equal(
        original,
        restored
    )
    print(
        "FP16 reference:",
        original.size * 2,
        "bytes"
    )
    print(
        "Packed ternary:",
        packed.nbytes,
        "bytes"
    )
    print(
        "Exact round-trip:",
        np.array_equal(
            original,
            restored
        )
    )
```

Run:

```bash
python packing.py
```

For one million ternary weights, the packed representation requires exactly 200,000 bytes, excluding metadata.

The equivalent number of FP16 weights requires two million bytes.

That is a tenfold reduction in this simplified storage experiment.

### Where Does the Additional Overhead Come From?

Our packing demonstration excludes group scales.

If every 128 weights require one FP16 scale:

```text
Scale overhead:
16 bits / 128 weights
= 0.125 bits per weight
```

For a separately packed group of 128 weights, we need 26 bytes to store its ternary values.

Adding a two-byte scale gives:

```text
(26 + 2) × 8 / 128
= 1.75 bits per weight
```

This provides an intuitive explanation of how a practical ternary representation can approach the reported storage density of Bonsai.

It is not a specification of the actual PTQ1_0 binary format.

## 7. Why Hadamard Rotations Matter

Not every weight distribution is equally easy to quantize.

Consider a vector with one unusually large value:

```python
x = [8.0, 0.1, -0.2, 0.1]
```

If we quantize this vector using one shared scale, the large value may dominate the representation.

The smaller values become difficult to preserve.

One approach is to transform the coordinate system before quantization.

An orthogonal transformation preserves the overall Euclidean norm while redistributing the values across dimensions.

Bonsai uses blockwise Hadamard transformations as part of its weight representation.

### A Small Hadamard Example

Create `rotation.py`.

```python
import numpy as np
from ternary_quantization import ternarize

H = np.array([
    [1, 1, 1, 1],
    [1, -1, 1, -1],
    [1, 1, -1, -1],
    [1, -1, -1, 1]
], dtype=np.float32) / 2

weights = np.array([
    [8.0, 0.1, -0.2, 0.1],
    [0.2, 0.1, -0.1, 0.3]
], dtype=np.float32)

rotated = weights @ H

_, _, direct = ternarize(
    weights,
    group_size=4
)

_, _, rotated_quantized = ternarize(
    rotated,
    group_size=4
)

reconstructed = (
    rotated_quantized @ H.T
)

direct_error = np.mean(
    (weights - direct) ** 2
)

rotation_error = np.mean(
    (weights - reconstructed) ** 2
)

print("Original weights:")
print(weights)
print("\nRotated weights:")
print(rotated)
print("\nDirect MSE:", direct_error)
print("Rotated MSE:", rotation_error)
```

Run:

```bash
python rotation.py
```

The purpose is to investigate whether rotating the weight representation improves ternary reconstruction for this particular synthetic example.

An orthogonal rotation does not guarantee lower quantization error for every possible matrix.

### Why the Transformation Can Preserve Computation

Suppose H is orthogonal.

Then:

```text
H × H_transpose = I
```

We can rewrite a matrix-vector product:

```text
Wx = (WH)(H_transpose x)
```

The mathematical operation remains equivalent before quantization.

The transformed weight matrix can then be represented using ternary values.

The inference runtime applies the corresponding transformation to the input activations.

This idea is related to rotation-based quantization techniques such as QuIP# and QuaRot (Tseng et al., 2024; Ashkboos et al., 2024).

Bonsai's actual implementation uses its own representation and optimized computational kernels.

## 8. Training Neural Networks With Discrete Weights

A natural question arises.

If we round every weight to negative one, zero or positive one, how can we train the model using gradient descent?

The rounding operation is not smoothly differentiable.

Its derivative is zero almost everywhere.

One educational approach is the straight-through estimator.

During the forward pass, the network uses quantized weights.

During backpropagation, we approximate the gradient as though the quantization operation were an identity transformation.

This allows an underlying floating-point parameter representation to continue receiving gradient updates.

Create `ternary_layer.py`.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class TernaryLinear(nn.Module):
    def __init__(
        self,
        in_features,
        out_features
    ):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(
                out_features,
                in_features
            ) * 0.1
        )
        self.bias = nn.Parameter(
            torch.zeros(out_features)
        )
    def forward(self, x):
        with torch.no_grad():
            scale = (
                self.weight.abs()
                .mean(
                    dim=1,
                    keepdim=True
                )
                .clamp_min(1e-8)
            )
            ternary = torch.clamp(
                torch.round(
                    self.weight / scale
                ),
                -1,
                1
            )
            quantized = ternary * scale
        effective_weight = (
            self.weight
            + (
                quantized - self.weight
            ).detach()
        )
        return F.linear(
            x,
            effective_weight,
            self.bias
        )
```

The forward pass uses the quantized representation.

The gradient flows through the underlying floating-point weights.

This illustrates the general concept behind training with quantized parameters.

It does not reproduce Bonsai's actual training pipeline.

### Training a Small Ternary Classifier

Create `train_classifier.py`.

```python
import torch
import torch.nn as nn
from ternary_layer import TernaryLinear

torch.manual_seed(42)
x = torch.randn(4096, 16)
target = (
    x[:, 0]
    + 0.7 * x[:, 1]
    - 0.4 * x[:, 2]
    > 0
).long()

x_train = x[:3072]
y_train = target[:3072]
x_test = x[3072:]
y_test = target[3072:]

model = nn.Sequential(
    TernaryLinear(16, 64),
    nn.ReLU(),
    TernaryLinear(64, 2)
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.003
)

criterion = nn.CrossEntropyLoss()

for epoch in range(100):
    model.train()
    optimizer.zero_grad()
    logits = model(x_train)
    loss = criterion(
        logits,
        y_train
    )
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 20 == 0:
        print(
            "Epoch:",
            epoch + 1,
            "Loss:",
            loss.item()
        )

model.eval()
with torch.no_grad():
    predictions = model(
        x_test
    ).argmax(dim=1)
    accuracy = (
        predictions == y_test
    ).float().mean().item()

print("Test accuracy:", accuracy)
```

Run:

```bash
python train_classifier.py
```

This is a deliberately simple synthetic classification problem.

The experiment demonstrates that a neural network can learn while its forward-pass weights are restricted to scaled ternary values.

It does not establish that a 27B language model can be trained using the same simplified procedure.

Also notice that our PyTorch implementation still stores floating-point training parameters. It demonstrates ternary computation during the forward pass, not compressed training memory or optimized ternary inference.

## 9. Understanding Bonsai's Architecture

Bonsai 2.5 retains the hybrid-attention architecture of Qwen3.8–27B.

According to the official model documentation, its architecture contains 64 language-model blocks and combines approximately:

- 75% linear-attention blocks.
- 25% full-attention blocks.

The model also incorporates SwiGLU feed-forward networks, rotary positional embeddings and RMS normalization.

### Why Hybrid Attention Matters

Conventional full attention compares token representations against earlier token representations.

During autoregressive generation, the runtime commonly stores previous keys and values in a KV cache.

As the sequence grows, this cache consumes additional memory.

Linear-attention architectures use alternative computational formulations that can reduce dependence on storing a conventional full-attention cache for every layer.

A hybrid architecture combines different attention mechanisms to balance modeling capability and computational efficiency.

This is particularly useful when running long-context models locally.

However, the advertised 262K-token context window should not be interpreted as a guarantee that every laptop can process a sequence of that length.

The practical context capacity depends on available memory, runtime configuration, cache precision and workload.

### Multi-Token Prediction

Bonsai 2.5 also offers checkpoint variants containing a multi-token prediction draft head.

Rather than relying exclusively on ordinary one-token-at-a-time decoding, compatible runtimes can propose additional tokens and verify them.

This can reduce the number of expensive sequential decoding operations.

The draft head adds additional weight storage and computational requirements.

We will investigate this separately from ternary quantization.

## 10. Can Your Computer Run Bonsai?

Before downloading the model, we need to distinguish its different checkpoint formats.

### PTQ1_0

The compact ternary packing occupies approximately 5.93 GB for the base checkpoint.

It requires PrismML's compatible llama.cpp fork unless upstream support has subsequently been merged into your installed version.

### PQ2_0

This format stores ternary values in two-bit slots.

It uses more storage but can offer favorable performance characteristics on certain backends.

It is also supported by PrismML's fork.

### Q2_0

This is the standard llama.cpp-compatible two-bit representation provided by the developers.

It is supported by sufficiently recent upstream llama.cpp releases.

The underlying ternary model is shared across these packings, but their storage layouts and execution kernels differ.

The MTP versions additionally contain a draft head.

### MacBooks With 8 GB Unified Memory

The smallest checkpoint may appear to fit on paper.

However, operating-system memory, inference buffers and context storage leave very little headroom.

I would treat the 27B model as experimental on an 8 GB Mac.

The smaller Bonsai 2 family models are more practical alternatives.

### MacBooks and Mac Minis With 16 GB Unified Memory

This is a reasonable starting point for investigating Bonsai 2.5.

Begin with a short context, text-only inference and no additional memory-intensive applications.

Monitor actual memory pressure.

### Macs With 24–32 GB Unified Memory

These configurations offer greater flexibility for longer contexts, speculative decoding and larger application workloads.

### NVIDIA RTX 3060, RTX 4060 and RTX 4070

Cards with 8–12 GB of VRAM are interesting targets for the compact ternary formats.

An 8 GB GPU may require partial offloading or a smaller context.

A 12 GB GPU provides additional flexibility.

### RTX 3090, RTX 4090 and RTX 5090

These GPUs offer considerably more memory headroom for experimentation.

However, the performance of ternary inference depends on runtime support and optimized kernels, not simply GPU capacity.

### AMD GPUs

The official demo documents Vulkan and ROCm deployment paths.

Check the backend compatibility guide before selecting a checkpoint format.

These recommendations are starting configurations, not independently measured hardware guarantees.

## 11. Installing and Running Bonsai Locally

PrismML provides an official deployment repository containing backend-specific setup scripts.

This is preferable to guessing which runtime version supports each ternary packing.

Official repository:

<https://github.com/PrismML-Eng/Bonsai-demo>

### macOS and Linux

Clone the repository:

```bash
git clone https://github.com/PrismML-Eng/Bonsai-demo.git
cd Bonsai-demo
```

Review the setup script and its documentation before executing it.

For a minimal experiment, disable the optional Open WebUI and code interpreter installations:

```bash
BONSAI_OPENWEBUI=0 \
BONSAI_CODE_INTERPRETER=0 \
./setup.sh
```

The default setup selects Bonsai 2.5 27B and compatible runtime components.

Depending on the backend, the downloaded model may use a different packing from the smallest 5.93 GB checkpoint.

The official default setup may also include an MTP head and optional vision components.

Start the server:

```bash
BONSAI_CTX=4096 \
./scripts/start_llama_server.sh
```

Open:

<http://127.0.0.1:8080>

For a first experiment, a 4,096-token context is a reasonable starting point.

You can increase it after establishing that the model runs comfortably.

### Windows

Open PowerShell.

```powershell
git clone https://github.com/PrismML-Eng/Bonsai-demo.git
cd Bonsai-demo
$env:BONSAI_OPENWEBUI = "0"
$env:BONSAI_CODE_INTERPRETER = "0"
.\setup.ps1
```

If PowerShell blocks the script, review it and follow the official repository's execution-policy instructions.

Then start the server:

```powershell
$env:BONSAI_CTX = "4096"
.\scripts\start_llama_server.ps1
```

### Apple Silicon With MLX

The developers also provide a text-only MLX export of Bonsai 2.5.

Use the official setup instructions for the appropriate MLX runtime and bundled loader.

After setup:

```bash
./scripts/start_mlx_server.sh
```

The MLX version uses a different deployment representation from PTQ1_0.

Do not assume identical storage requirements or inference performance.

### CPU-Only Inference

To investigate CPU inference:

```bash
BONSAI_NGL=0 \
BONSAI_CTX=4096 \
BONSAI_SPECULATIVE=0 \
./scripts/start_llama_server.sh
```

CPU-only inference may be substantially slower.

### Verify the Server

For the llama.cpp endpoint:

```bash
curl http://127.0.0.1:8080/v1/models
```

A successful response should identify the model loaded by the server.

## 12. Connecting Python to the Local Model

Create a separate directory for our companion benchmark.

```bash
mkdir bonsai-local-benchmark
cd bonsai-local-benchmark
python3 -m venv .venv
source .venv/bin/activate
pip install openai matplotlib pydantic
```

Create `chat.py`.

```python
import os
import time
from openai import OpenAI

client = OpenAI(
    base_url=os.getenv(
        "LOCAL_LLM_URL",
        "http://127.0.0.1:8080/v1"
    ),
    api_key="local",
    timeout=600,
    max_retries=0
)

model = client.models.list().data[0].id

start = time.perf_counter()

response = client.chat.completions.create(
    model=model,
    messages=[
        {
            "role": "user",
            "content": (
                "Explain ternary quantization "
                "using a simple numerical example."
            )
        }
    ],
    temperature=1.0,
    top_p=0.95,
    max_tokens=2048
)

elapsed = time.perf_counter() - start

print(response.choices[0].message.content)
print("Finish reason:", (
    response.choices[0].finish_reason
))
print(f"Elapsed: {elapsed:.2f} seconds")

if response.usage:
    print(
        "Completion tokens:",
        response.usage.completion_tokens
    )
```

Run:

```bash
python chat.py
```

The OpenAI client is communicating with a local inference endpoint.

It does not require a commercial inference API.

## 13. Experiment 1: Coding and Algorithmic Reasoning

One of Bonsai 2.5's primary goals is improving coding performance.

Rather than evaluating its ability to produce impressive-looking code, let's use deterministic test cases.

### Task 1: Merge Overlapping Intervals

Ask:

```text
Implement a Python function called
merge_intervals(intervals).
Merge overlapping and touching intervals.
Handle empty inputs.
Do not modify the original input.
Return only the implementation.
```

Evaluate the generated function using:

```python
assert merge_intervals([]) == []
assert merge_intervals(
    [[1, 3], [2, 6], [8, 10]]
) == [[1, 6], [8, 10]]
assert merge_intervals(
    [[1, 4], [4, 5]]
) == [[1, 5]]
original = [[5, 7], [1, 3]]
snapshot = [row[:] for row in original]
merge_intervals(original)
assert original == snapshot
```

### Task 2: Dependency Resolution

Ask:

```text
Implement topological_sort(graph).
The graph maps each node to its
outgoing neighbors.
Include nodes that appear only as neighbors.
Raise ValueError if a cycle exists.
Return a valid topological ordering.
```

A topological ordering is not necessarily unique.

Our evaluator must therefore check the ordering constraints rather than compare the generated result against one predetermined list.

### Task 3: Debugging

Give the model this function:

```python
def binary_search(values, target):
    left = 0
    right = len(values) - 1
    while left < right:
        mid = (left + right) // 2
        if values[mid] == target:
            return mid
        if values[mid] < target:
            left = mid
        else:
            right = mid - 1
    return -1
```

Ask it to identify the termination and boundary-condition problems.

The original function can fail to advance its search interval.

A correct implementation must update the boundaries appropriately and examine the remaining candidate when necessary.

Review generated code before execution, and use an isolated environment with execution time limits.

These are proposed evaluation tasks, not recorded Bonsai results.

## 14. Experiment 2: Building a Local AI Agent

In our previous Nanbeige experiment, we discovered an important distinction.

A language model can retrieve the correct information and calculate the correct answer while still failing a strict machine-readable output contract.

Our Nanbeige Q6_K benchmark achieved only three strict grounded passes across fifteen executions, despite reported inspection indicating correct answers in every run.

Let's reuse that evaluation framework for Bonsai.

The complete implementation is available here:

<https://github.com/AdityaInamdar334/Deep-Learning-Implementations/tree/main/nanbeige-local-agent>

Our agent exposes three bounded tools:

```text
get_sales
calculate
read_document
```

The model must retrieve information, perform calculations and return a JSON response.

For example:

```json
{"answer": 9250}
```

This gives us a useful opportunity to compare two different approaches to local intelligence:

- A compact 3B-class model using six-bit quantization.
- A 27B-class model using ternary weights.
### Reusing the Benchmark

Clone the companion repository:

```bash
git clone https://github.com/AdityaInamdar334/Deep-Learning-Implementations.git
cd Deep-Learning-Implementations/nanbeige-local-agent
```

Create and activate the Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

With Bonsai running at the local endpoint:

```bash
export LOCAL_LLM_URL=http://127.0.0.1:8080/v1
```

Confirm that the server has loaded Bonsai rather than Nanbeige.

Run:

```bash
python benchmark.py \
  --label bonsai_ternary \
  --hardware "Your computer" \
  --quant PTQ1_0 \
  --repeats 3 \
  --budget 1024
```

Replace PTQ1_0 with the actual loaded checkpoint format.

The quantization argument records metadata. It does not change the loaded model.

### What Should We Measure?

We should distinguish between:

- Successful execution.
- Correct tool selection.
- Valid tool arguments.
- Semantic answer correctness.
- Strict JSON validity.
- Grounded task success.
- End-to-end latency.

Keep the task definitions, prompts, generation budget and evaluator unchanged when comparing against Nanbeige.

Record any unavoidable differences in reasoning configuration, runtime and sampling parameters.

The previous Nanbeige experiment provides a useful reference, but differences in architecture and inference settings prevent us from attributing every performance difference exclusively to ternary quantization.

## 15. Experiment 3: Speculative Decoding

Ternary quantization reduces the amount of weight data that must be stored and potentially transferred during inference.

Speculative decoding targets a different problem.

Autoregressive language models generate tokens sequentially.

Each token depends on the preceding sequence.

A speculative mechanism proposes multiple future tokens and verifies those proposals using the target model.

When the proposals are accepted, the system can make more progress per verification operation.

Bonsai's MTP variants provide a draft head for this purpose.

### Configuration A: Disable Speculation

Using an MTP-capable checkpoint:

```bash
BONSAI_SPECULATIVE=0 \
BONSAI_CTX=8192 \
./scripts/start_llama_server.sh
```

Run the benchmark and record the results.

### Configuration B: Enable Speculation

Stop the server and restart it:

```bash
BONSAI_SPECULATIVE=1 \
BONSAI_CTX=8192 \
./scripts/start_llama_server.sh
```

Run the same benchmark again.

Verify from the runtime logs that speculative decoding was actually enabled and supported.

Keep the same MTP-capable checkpoint in both conditions.

Otherwise, the experiment would change both the model representation and the decoding mechanism.

### What We Want to Discover

Does speculative decoding improve:

- Token-generation throughput?
- End-to-end task latency?
- Coding workflow completion time?

Does it introduce additional memory requirements?

How frequently are proposed tokens accepted?

If the runtime exposes acceptance statistics, record them alongside throughput.

A speculative decoder may perform well on predictable code but offer a different acceleration profile on more uncertain reasoning tasks.

## 16. Understanding the Published Benchmarks

The developers report significant improvements over Bonsai 2 while retaining the same compact ternary weight representation.

### Agentic Coding

On SWE-bench Verified:

```text
Bonsai 2:       60.8
Bonsai 2.5:     75.6
FP16 reference: 80.6
```

On DeepSWE v1.1:

```text
Bonsai 2:        0.0
Bonsai 2.5:     27.0
FP16 reference: 30.1
```

On Terminal-Bench 2.1:

```text
Bonsai 2:       52.8
Bonsai 2.5:     60.1
FP16 reference: 70.8
```

These are developer-reported benchmark scores under specific evaluation environments.

They suggest that improvements in training and agentic behavior can substantially change the usefulness of a compressed model without increasing its weight-storage footprint.

### Tool Calling

Across five tool-calling benchmarks, the developers report an average score of 77.2 for Bonsai 2.5, compared with 77.7 for the full-precision reference.

This is an interesting result.

However, it does not establish that ternary weights preserve every capability of the original model.

Performance remains dependent on the benchmark, evaluation harness, inference budget and task distribution.

### Reported Consumer Hardware Performance

The official documentation reports approximately 29.2 generated tokens per second on an Apple M4 Pro under its evaluated configuration.

For an Apple M5 Pro, the developers report approximately 30.2 tokens per second using llama.cpp in a separate comparison against their MLX export.

The reported RTX 4090 configuration reaches approximately 204 tokens per second with MTP and the evaluated optimized kernels.

These figures should not be treated as expected speeds for every installation.

They involve specific runtime builds, checkpoint formats and benchmark configurations.

Our own experiments must report independently measured results.

## 17. Why Smaller Weights Can Improve Inference Speed

Reducing weight storage is not only about fitting a model into memory.

It can also reduce memory traffic.

During single-request autoregressive decoding, a large model may need to access a substantial portion of its weights for every generated token.

If memory bandwidth is the primary bottleneck, smaller weight representations can improve throughput.

A simplified bandwidth-limited estimate is:

```text
Tokens per second ≈
Effective memory bandwidth
/
Weight bytes accessed per token
```

Consider a hypothetical device with 200 GB/s of effective bandwidth.

For a model requiring 53.8 GB of weight traffic per token:

```text
200 / 53.8 ≈ 3.7 tokens/s
```

For a compact representation requiring 5.93 GB:

```text
200 / 5.93 ≈ 33.7 tokens/s
```

These are illustrative bandwidth calculations, not measured inference speeds.

Actual throughput depends on:

- Computational kernel efficiency.
- Weight unpacking.
- Activation transformations.
- Cache traffic.
- Hardware utilization.
- Batch size.
- Speculative decoding.
- Runtime scheduling.
### Does Ternary Arithmetic Eliminate Multiplication?

For an unscaled ternary weight:

```text
-1 × x = -x
 0 × x = 0
+1 × x = x
```

This creates opportunities for specialized computation.

However, group scales, activation transformations and other neural network operations still require numerical computation.

A ternary language model is not automatically a multiplication-free inference system.

Its practical efficiency depends on the hardware and implementation.

## 18. Benchmarking Bonsai on Your Own Hardware

Let's implement a lightweight benchmark that records actual model-generation behavior.

Create `benchmark.py`.

```python
import argparse
import json
import os
import time
from pathlib import Path
from openai import OpenAI

PROMPTS = [
    {
        "name": "algorithm",
        "prompt": (
            "Implement merge sort in Python "
            "and explain its complexity."
        )
    },
    {
        "name": "debugging",
        "prompt": (
            "Explain why updating left = mid "
            "in a binary search can cause "
            "an infinite loop."
        )
    },
    {
        "name": "quantization",
        "prompt": (
            "Explain how five ternary values "
            "can be represented in one byte."
        )
    },
    {
        "name": "reasoning",
        "prompt": (
            "A product costs $120. Its price "
            "increases by 25 percent and then "
            "decreases by 20 percent. "
            "What is its final price?"
        )
    }
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--label",
        required=True
    )
    parser.add_argument(
        "--hardware",
        required=True
    )
    parser.add_argument(
        "--runtime",
        required=True
    )
    parser.add_argument(
        "--format",
        required=True
    )
    parser.add_argument(
        "--speculative",
        choices=["on", "off"],
        required=True
    )
    parser.add_argument(
        "--context",
        type=int,
        default=8192
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=2048
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3
    )
    args = parser.parse_args()
    client = OpenAI(
        base_url=os.getenv(
            "LOCAL_LLM_URL",
            "http://127.0.0.1:8080/v1"
        ),
        api_key="local",
        timeout=600,
        max_retries=0
    )
    model = client.models.list().data[0].id
    report = {
        "configuration": vars(args),
        "model": model,
        "runs": []
    }
    directory = Path("results")
    directory.mkdir(exist_ok=True)
    path = directory / f"{args.label}.json"
    # Warm up the inference server.
    client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": "Say ready."
            }
        ],
        max_tokens=64
    )
    for repeat in range(args.repeats):
        for task in PROMPTS:
            start = time.perf_counter()
            first_output = None
            first_answer = None
            usage = None
            finish_reason = None
            answer = []
            reasoning = []
            result = {
                "task": task["name"],
                "repeat": repeat + 1
            }
            try:
                stream = (
                    client.chat.completions.create(
                        model=model,
                        messages=[
                            {
                                "role": "user",
                                "content": task["prompt"]
                            }
                        ],
                        temperature=1.0,
                        top_p=0.95,
                        max_tokens=args.budget,
                        stream=True,
                        stream_options={
                            "include_usage": True
                        },
                        extra_body={
                            "top_k": 20,
                            "min_p": 0.05
                        }
                    )
                )
                for chunk in stream:
                    if chunk.usage:
                        usage = chunk.usage
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    delta = choice.delta
                    content = delta.content or ""
                    thought = getattr(
                        delta,
                        "reasoning_content",
                        None
                    ) or ""
                    now = time.perf_counter()
                    if content or thought:
                        if first_output is None:
                            first_output = now - start
                    if content:
                        if first_answer is None:
                            first_answer = now - start
                        answer.append(content)
                    if thought:
                        reasoning.append(thought)
                    if choice.finish_reason:
                        finish_reason = (
                            choice.finish_reason
                        )
                elapsed = (
                    time.perf_counter() - start
                )
                result.update({
                    "status": "completed",
                    "elapsed_seconds": elapsed,
                    "first_output_seconds": first_output,
                    "first_answer_seconds": first_answer,
                    "finish_reason": finish_reason,
                    "answer": "".join(answer),
                    "reasoning_characters": len(
                        "".join(reasoning)
                    ),
                    "completion_tokens": (
                        usage.completion_tokens
                        if usage else None
                    ),
                    "correct": None
                })
            except Exception as exc:
                result.update({
                    "status": "error",
                    "error": str(exc),
                    "elapsed_seconds": (
                        time.perf_counter() - start
                    )
                })
            report["runs"].append(result)
            path.write_text(
                json.dumps(
                    report,
                    indent=2
                )
            )
            print(
                task["name"],
                result["status"],
                result["elapsed_seconds"]
            )

if __name__ == "__main__":
    main()
```

This benchmark records:

- Total response latency.
- Time to first streamed output.
- Time to first final-answer content.
- Completion-token counts when available.
- Termination reasons.
- Generated answers.
- Runtime errors.

Some runtimes may not expose reasoning separately or support streamed usage reporting. Check your server's API compatibility before interpreting those fields.

### Run Without Speculation

After starting the server with speculative decoding disabled:

```bash
python benchmark.py \
  --label bonsai_no_spec \
  --hardware "Apple M5 Pro 64GB" \
  --runtime "llama.cpp" \
  --format PQ2_0 \
  --speculative off \
  --repeats 3
```

### Run With Speculation

Restart the server with speculative decoding enabled:

```bash
python benchmark.py \
  --label bonsai_spec \
  --hardware "Apple M5 Pro 64GB" \
  --runtime "llama.cpp" \
  --format PQ2_0 \
  --speculative on \
  --repeats 3
```

The format, context and speculative arguments are metadata.

They do not configure the inference server.

Record the actual loaded model, runtime version and launch settings.

Review the generated answers before marking their correct fields as true or false.

A response that ends because it exhausted its token budget should be treated separately from a normally completed response.

### Visualizing the Results

Create `plot_results.py`.

```python
import json
import sys
from pathlib import Path
from statistics import median
import matplotlib.pyplot as plt

labels = []
latencies = []
success_rates = []

for filename in sys.argv[1:]:
    report = json.loads(
        Path(filename).read_text()
    )
    runs = report["runs"]
    if not runs:
        continue
    successful = [
        run for run in runs
        if run.get("correct") is True
        and run.get("finish_reason") == "stop"
    ]
    labels.append(
        report["configuration"]["label"]
    )
    if successful:
        latencies.append(
            median(
                run["elapsed_seconds"]
                for run in successful
            )
        )
    else:
        latencies.append(None)
    fully_reviewed = all(
        run.get("status") == "error"
        or run.get("finish_reason") == "length"
        or isinstance(
            run.get("correct"),
            bool
        )
        for run in runs
    )
    success_rates.append(
        100 * len(successful) / len(runs)
        if fully_reviewed else None
    )

valid_latency = [
    (label, value)
    for label, value in zip(
        labels,
        latencies
    )
    if value is not None
]

if valid_latency:
    names, values = zip(*valid_latency)
    plt.figure(figsize=(8, 5))
    plt.bar(names, values)
    plt.ylabel("Median latency (seconds)")
    plt.title(
        "Bonsai: Correct Completed Responses"
    )
    plt.tight_layout()
    plt.savefig(
        "results/latency.png",
        dpi=300
    )
    plt.close()

valid_success = [
    (label, value)
    for label, value in zip(
        labels,
        success_rates
    )
    if value is not None
]

if valid_success:
    names, values = zip(*valid_success)
    plt.figure(figsize=(8, 5))
    plt.bar(names, values)
    plt.ylim(0, 100)
    plt.ylabel("Task success (%)")
    plt.title("Bonsai: Task Reliability")
    plt.tight_layout()
    plt.savefig(
        "results/task_success.png",
        dpi=300
    )
    plt.close()
```

run:

```bash
python plot_results.py \
  results/bonsai_no_spec.json \
  results/bonsai_spec.json
```

The plots intentionally exclude unreviewed responses from correctness claims.

Latency among successful responses should always be interpreted alongside the overall success rate.

## 19. Limitations and Experimental Disclosure

The checkpoint sizes, architectural specifications and published benchmark scores discussed in this article are sourced from PrismML's official documentation.

The ternary quantization, packing, Hadamard rotation and classifier implementations are independently authored educational demonstrations.

They do not reproduce PrismML's proprietary training and quantization procedures or its exact inference kernels.

The synthetic packing example demonstrates storage efficiency, not actual GPU inference acceleration.

At the time of writing, the proposed Bonsai companion experiments have not been executed against the downloaded model on local hardware.

No original Bonsai inference-speed, coding-accuracy, memory-consumption or agent-reliability results are claimed.

The comparison with our earlier Nanbeige experiment is a proposed follow-up investigation.

Any future results should record the exact checkpoint, runtime version, hardware, context length, sampling parameters, reasoning configuration and speculative decoding settings.

In particular, a 5.93 GB checkpoint does not imply that the complete inference process requires only 5.93 GB of RAM or VRAM.

## 20. Final Thoughts

For decades, neural networks have represented learned knowledge using numerical parameters.

We have traditionally assumed that preserving those parameters with sufficient precision is necessary to preserve the network's capabilities.

Ternary language models challenge how much precision is actually required.

Instead of storing billions of detailed floating-point values, they represent weights using three discrete states and carefully designed scaling and transformation mechanisms.

The resulting model can occupy dramatically less storage.

But compression alone is not the entire story.

A useful language model must still reason, generate code, retrieve information and interact reliably with external tools.

Bonsai 2.5 is particularly interesting because it attempts to improve those capabilities while retaining its compact ternary representation.

The broader implication is that the number of parameters may not be the most useful way to describe a model's practical accessibility.

We should also ask:

How many bits are required to represent those parameters?

How much memory traffic does inference generate?

How effectively does the runtime use the hardware?

And how much useful work can the model actually accomplish?

A 27B-class model no longer necessarily implies a 54 GB weight file.

Perhaps the next generation of accessible artificial intelligence will emerge not only from building smaller neural networks, but from discovering how much numerical information larger networks truly need.

## References

PrismML. (2026a). Introducing Ternary Bonsai 2.5 27B: Powering Agentic Coding and Private Knowledge Work.

<https://prismml.com/news/bonsai-2-5-27b>

PrismML. (2026b). Ternary Bonsai 2.5 27B GGUF. Official model documentation.

<https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF>

PrismML. (2026c). Bonsai Demo. Official deployment and runtime documentation.

<https://github.com/PrismML-Eng/Bonsai-demo>

Shannon, C. E. (1948). A Mathematical Theory of Communication. Bell System Technical Journal.

<https://doi.org/10.1002/j.1538-7305.1948.tb01338.x>

Bengio, Y., Léonard, N., & Courville, A. (2013). Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation.

<https://arxiv.org/abs/1308.3432>

Li, F., Zhang, B., & Liu, B. (2016). Ternary Weight Networks.

<https://arxiv.org/abs/1605.04711>

Wang, H., et al. (2023). BitNet: Scaling 1-bit Transformers for Large Language Models.

<https://arxiv.org/abs/2310.11453>

Ma, S., et al. (2024). The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits.

<https://arxiv.org/abs/2402.17764>

Frantar, E., et al. (2023). GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.

<https://arxiv.org/abs/2210.17323>

Tseng, A., et al. (2024). QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks.

<https://arxiv.org/abs/2402.04396>

Ashkboos, S., et al. (2024). QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs.

<https://arxiv.org/abs/2404.00456>

Leviathan, Y., Kalman, M., & Matias, Y. (2023). Fast Inference from Transformers via Speculative Decoding.

<https://arxiv.org/abs/2211.17192>

Gloeckle, F., et al. (2024). Better & Faster Large Language Models via Multi-token Prediction.

<https://arxiv.org/abs/2404.19737>

GGML Contributors. llama.cpp.

<https://github.com/ggml-org/llama.cpp>

