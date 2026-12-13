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
