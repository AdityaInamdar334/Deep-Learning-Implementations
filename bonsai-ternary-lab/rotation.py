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
