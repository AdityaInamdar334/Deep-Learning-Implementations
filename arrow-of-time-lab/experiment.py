import subprocess
import tempfile
from pathlib import Path
import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--profile", choices=["quick", "standard", "extended"], default="quick")
parser.add_argument("--skip-crf", action="store_true")
args = parser.parse_args()
N_TRAIN, N_TEST, SIZE = {
    "quick": (30, 15, 128),
    "standard": (120, 60, 128),
    "extended": (500, 200, 256),
}[args.profile]
FRAMES = 32

def generate_video(seed):
    rng = np.random.default_rng(seed)
    background = rng.integers(
        0, 256,
        size=(SIZE, SIZE, 3),
        dtype=np.uint8
    )
    background = cv2.GaussianBlur(
        background, (9, 9), 0
    )
    objects = []
    for _ in range(8):
        texture = rng.integers(
            0, 256,
            size=(20, 20, 3),
            dtype=np.uint8
        )
        position = rng.uniform(
            0, SIZE, size=2
        )
        velocity = rng.uniform(
            -2, 2, size=2
        )
        objects.append(
            (texture, position, velocity)
        )
    frames = []
    for t in range(FRAMES):
        frame = background.copy()
        for texture, position, velocity in objects:
            x, y = np.floor(
                position + velocity * t
            ).astype(int)
            xs = (
                np.arange(20) + x
            ) % SIZE
            ys = (
                np.arange(20) + y
            ) % SIZE
            frame[np.ix_(ys, xs)] = texture
        frames.append(frame)
    return np.stack(frames)

def compress_video(frames, crf=35):
    frames = np.ascontiguousarray(frames)
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "video.mp4")
        encode = [
            "ffmpeg",
            "-y",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{SIZE}x{SIZE}",
            "-r", "16",
            "-i", "pipe:0",
            "-an",
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", str(crf),
            "-g", str(FRAMES),
            "-keyint_min", str(FRAMES),
            "-sc_threshold", "0",
            "-bf", "0",
            "-pix_fmt", "yuv420p",
            path
        ]
        subprocess.run(
            encode,
            input=frames.tobytes(),
            check=True,
            capture_output=True
        )
        decode = [
            "ffmpeg",
            "-loglevel", "error",
            "-i", path,
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "pipe:1"
        ]
        result = subprocess.run(
            decode,
            check=True,
            capture_output=True
        )
        decoded = np.frombuffer(
            result.stdout,
            dtype=np.uint8
        ).reshape(-1, SIZE, SIZE, 3)
        if len(decoded) != len(frames):
            raise RuntimeError(
                "Unexpected decoded frame count"
            )
        return decoded.copy()

def build_conditions(video, crf=35):
    forward_encoded = compress_video(
        video, crf
    )
    backward_encoded = compress_video(
        video[::-1], crf
    )
    return {
        "encode_then_reverse": (
            forward_encoded,
            forward_encoded[::-1]
        ),
        "reverse_then_encode": (
            forward_encoded,
            backward_encoded
        ),
        "lossless": (
            video,
            video[::-1]
        ),
        "opposite_encoding": (
            backward_encoded[::-1],
            backward_encoded
        )
    }

def sharpness(gray):
    return float(
        cv2.Laplacian(
            gray, cv2.CV_64F
        ).var()
    )

def blockiness(gray, block_size=8):
    image = gray.astype(np.float32)
    dx = np.abs(np.diff(image, axis=1))
    dy = np.abs(np.diff(image, axis=0))
    xmask = (
        (np.arange(dx.shape[1]) + 1)
        % block_size == 0
    )
    ymask = (
        (np.arange(dy.shape[0]) + 1)
        % block_size == 0
    )
    boundary = (
        dx[:, xmask].mean()
        + dy[ymask, :].mean()
    ) / 2
    interior = (
        dx[:, ~xmask].mean()
        + dy[~ymask, :].mean()
    ) / 2
    return float(boundary - interior)

def high_frequency_energy(gray):
    image = gray.astype(np.float32)
    image -= image.mean()
    spectrum = np.fft.fftshift(
        np.fft.fft2(image)
    )
    power = np.abs(spectrum) ** 2
    h, w = gray.shape
    yy, xx = np.ogrid[:h, :w]
    radius = np.sqrt(
        ((yy - h // 2) / h) ** 2
        + ((xx - w // 2) / w) ** 2
    )
    high_band = radius >= 0.25
    return float(
        power[high_band].sum()
        / (power.sum() + 1e-12)
    )

def frame_features(frame):
    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_RGB2GRAY
    )
    return [
        np.log1p(sharpness(gray)),
        blockiness(gray, 8),
        blockiness(gray, 16),
        high_frequency_energy(gray)
    ]

def video_features(video):
    features = np.array([
        frame_features(frame)
        for frame in video
    ])
    half = len(features) // 2
    quarter = len(features) // 4
    half_difference = (
        features[:half].mean(axis=0)
        - features[-half:].mean(axis=0)
    )
    edge_difference = (
        features[:quarter].mean(axis=0)
        - features[-quarter:].mean(axis=0)
    )
    slope = np.polyfit(
        np.arange(len(features)),
        features,
        deg=1
    )[0]
    return np.concatenate([
        half_difference,
        edge_difference,
        slope
    ])

def build_dataset(seeds, crf=35):
    conditions = {}
    for seed in seeds:
        video = generate_video(seed)
        versions = build_conditions(
            video, crf
        )
        for name, pair in versions.items():
            forward, backward = pair
            if name not in conditions:
                conditions[name] = {
                    "X": [],
                    "y": []
                }
            conditions[name]["X"].extend([
                video_features(forward),
                video_features(backward)
            ])
            conditions[name]["y"].extend([
                1, 0
            ])
    return {
        name: (
            np.asarray(values["X"]),
            np.asarray(values["y"])
        )
        for name, values in conditions.items()
    }

train = build_dataset(
    range(N_TRAIN), crf=35
)
test = build_dataset(
    range(1000, 1000 + N_TEST), crf=35
)

X_train, y_train = train[
    "encode_then_reverse"
]
classifier = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        C=1.0,
        max_iter=2000,
        random_state=42
    )
)
classifier.fit(
    X_train,
    y_train
)

results = {}
for name, (X_test, y_test) in test.items():
    predictions = classifier.predict(
        X_test
    )
    accuracy = accuracy_score(
        y_test,
        predictions
    )
    results[name] = float(accuracy)
    print(
        name,
        f"{accuracy:.2%}"
    )

crf_results = {}
for crf in ([] if args.skip_crf else [18, 23, 28, 35, 40]):
    shifted = build_dataset(
        range(1000, 1000 + N_TEST),
        crf=crf
    )
    X, y = shifted[
        "encode_then_reverse"
    ]
    crf_results[crf] = float(
        classifier.score(X, y)
    )
    print(
        "CRF:", crf,
        "Accuracy:", crf_results[crf]
    )

import json
import matplotlib.pyplot as plt
Path("results").mkdir(exist_ok=True)
labels = [
    "Encode then reverse",
    "Reverse then encode",
    "Lossless",
    "Opposite encoding"
]
values = [
    results["encode_then_reverse"],
    results["reverse_then_encode"],
    results["lossless"],
    results["opposite_encoding"]
]
plt.figure(figsize=(10, 5))
plt.bar(
    labels,
    np.array(values) * 100
)
plt.axhline(
    50,
    linestyle="--",
    label="Random guessing"
)
plt.ylabel("Classification accuracy (%)")
plt.title("Arrow-of-Time Accuracy Across Encoding Pipelines")
plt.ylim(0, 110)
plt.xticks(rotation=15)
plt.legend()
plt.tight_layout()
plt.savefig(
    "results/encoding_intervention.png",
    dpi=300
)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(
    list(crf_results.keys()),
    np.array(
        list(crf_results.values())
    ) * 100,
    marker="o"
)
plt.axhline(
    50,
    linestyle="--",
    label="Random guessing"
)
plt.xlabel("H.264 CRF")
plt.ylabel("Classification accuracy (%)")
plt.title("Sensitivity to Compression Strength")
plt.legend()
plt.tight_layout()
plt.savefig(
    "results/compression_sensitivity.png",
    dpi=300
)
plt.close()
with open(
    "results/metrics.json", "w"
) as file:
    json.dump(
        {
            "conditions": results,
            "crf": crf_results
        },
        file,
        indent=2
    )
