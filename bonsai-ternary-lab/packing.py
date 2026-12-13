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
