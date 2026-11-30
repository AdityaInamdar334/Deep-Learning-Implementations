# Autoencoders: a guided research laboratory

Start with the notebook, not the full benchmark. Each lesson introduces one idea, shows its implementation and ends with an exercise. No GPU, model download or API key is needed.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install jupyterlab
jupyter lab guided_lab.ipynb
```

On Windows PowerShell use `.venv\Scripts\Activate.ps1`. Alternatively run `python guided_lab.py` without Jupyter. Run commands from the extracted repository directory. Use the same Python environment for the notebook kernel.

## Learning path

### 01. Inspect the data and establish a baseline

Each image is an 8 × 8 grid. Flatten it to 64 features and divide intensities by 16. Split before fitting anything. The identity baseline returns the observation unchanged, so its clean reconstruction error is exactly zero. That says nothing about robustness.

Exercise: Predict what happens to identity MSE at zero noise. Verify by calling corrupt with sigma=0.

### 02. Compress using PCA before training a network

PCA learns eight orthogonal directions of high training variance. Its inverse transform returns a 64-coordinate approximation. Fit only on training data; compare the same held-out noisy observations for each model.

Exercise: Fit PCA with 2, 8, and 16 components on training data. Use a validation split for choosing the width, not test results.

### 03. Build an autoencoder from scratch in PyTorch

The encoder maps [batch,64] to [batch,8]. The decoder reverses the shape. ReLU restricts latent coordinates to nonnegative values; sigmoid constrains the output to [0,1]. Count parameters, inspect gradients, and compare with PCA.

Exercise: Calculate each layer parameter count by hand, including biases. Check against the printed value.

### 04. Change the task, not the architecture

Train clean, denoising, sparse and masked variants with the same architecture and budget. Denoising changes the observation but retains the clean target. Masking removes random pixels; sparse training adds an activation cost. This is a teaching implementation of experiment B, not a transformer MAE.

Exercise: Explain why the denoising target is x rather than u. Try a different training noise only after creating a validation split.

### 05. Inspect reconstructions visually

The same eight held-out examples appear in each row. Compare fine details and overall digit shape; visual inspection is complementary to aggregate MSE, not a replacement.

Exercise: Find a reconstruction that looks like a different digit. Why might conditional-mean prediction blur ambiguous inputs?

### 06. Freeze representations and measure what they know

A linear probe is a separate classifier. Labels are used only here, not to train the autoencoder. StandardScaler and logistic regression fit clean training codes. Test on a shared noise sweep; compare raw pixels and PCA. One seed is used for this guided run; probe.py runs the full three-seed experiment.

Exercise: Compare clean and noisy rankings. Explain why a deterministic encoder can improve a finite linear classifier without creating new information about the label.

### 07. Go beyond reconstruction: a small variational autoencoder

A VAE predicts mean and log variance, samples a latent through reparameterization, and minimizes a negative ELBO. Here normalized grayscale intensities are modeled with a fixed-variance Gaussian decoder; use summed squared error per example divided by 2σ² and summed KL. The decoder mean is bounded by sigmoid. This is a separate new educational experiment, not part of the original article benchmarks.

Exercise: Try beta values 0.1, 1, and 4 on a validation partition. Track KL separately from reconstruction. Do samples look more plausible as beta increases?

## Full research experiments

```bash
python lab.py
python probe.py
```

Experiment A compares reconstruction objectives and includes a 96-dimensional sparse model; experiment B uses matched eight-dimensional bottlenecks and a stratified split. Do not pool their measurements. The original results and figures are included. The guided notebook uses one seed for speed and adds a two-dimensional VAE lesson; it is not a new multi-seed benchmark. `guided_outputs/` holds its plots and results. Keep test data out of tuning decisions. Use a validation partition for exercises involving choices of hyperparameters.

## Reading order

Read `article.md` sections 1–7 alongside lessons 1–5; section 16 alongside lesson 6; section 8 alongside lesson 7. The article's contemporary literature sections describe published research rather than reproducing frontier systems.

## Recorded guided run

The Python script was executed successfully. See `guided_run.log` for output and `guided_outputs/` for figures. The notebook contains the same lesson code but was not separately executed as a notebook. The headless script emits harmless noninteractive plotting warnings. The original full benchmark scripts and outputs were retained, not rerun.
