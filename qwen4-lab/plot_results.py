"""Generate a side-by-side summary chart from a qwen4-lab runs.csv file."""
from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_groups(csv_path: Path) -> dict[int, list[dict[str, float]]]:
    groups: dict[int, list[dict[str, float]]] = defaultdict(list)
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            length = int(row["prompt_tokens"])
            groups[length].append({
                "first_text_ms": float(row["first_text_ms"]),
                "prefill_tok_s": float(row["prefill_tok_s"]),
                "decode_tok_s": float(row["decode_tok_s"]),
                "wall_ms": float(row["wall_ms"]),
            })
    return dict(sorted(groups.items()))


def plot_benchmark(csv_path: Path, out_path: Path, title: str) -> None:
    groups = load_groups(csv_path)
    lengths = list(groups.keys())
    labels = [f"{n:,}\ntokens" for n in lengths]
    x = list(range(len(lengths)))

    first_text_med = [statistics.median(r["first_text_ms"] for r in groups[n]) for n in lengths]
    decode_med = [statistics.median(r["decode_tok_s"] for r in groups[n]) for n in lengths]
    prefill_med = [statistics.median(r["prefill_tok_s"] for r in groups[n]) for n in lengths]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), layout="constrained")
    fig.suptitle(title, fontsize=13, fontweight="bold")

    palette = ["#2563eb", "#dc2626", "#059669", "#7c3aed"][: len(lengths)]

    # Panel 1: Time to First Text (ms)
    ax = axes[0]
    bars = ax.bar(x, first_text_med, width=0.52, color=palette, alpha=0.9)
    for xi, n in zip(x, lengths):
        pts = [r["first_text_ms"] for r in groups[n]]
        ax.scatter([xi] * len(pts), pts, color="#111827", s=24, zorder=4)
    for bar, val in zip(bars, first_text_med):
        ax.text(bar.get_x() + bar.get_width() / 2, val + max(first_text_med) * 0.03,
                f"{val:,.1f} ms", ha="center", va="bottom", fontweight="bold", fontsize=10)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Milliseconds (lower is faster)")
    ax.set_title("Time to First Text (Wait)")
    ax.set_ylim(0, max(first_text_med) * 1.2)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)

    # Panel 2: Decode Speed (tok/s)
    ax = axes[1]
    bars = ax.bar(x, decode_med, width=0.52, color="#059669", alpha=0.9)
    for xi, n in zip(x, lengths):
        pts = [r["decode_tok_s"] for r in groups[n]]
        ax.scatter([xi] * len(pts), pts, color="#111827", s=24, zorder=4)
    for bar, val in zip(bars, decode_med):
        ax.text(bar.get_x() + bar.get_width() / 2, val + max(decode_med) * 0.03,
                f"{val:.1f} tok/s", ha="center", va="bottom", fontweight="bold", fontsize=10)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Tokens / second (higher is faster)")
    ax.set_title("Decode Speed (128 Output Tokens)")
    ax.set_ylim(0, max(decode_med) * 1.25)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)

    # Panel 3: Prefill Speed (tok/s)
    ax = axes[2]
    bars = ax.bar(x, prefill_med, width=0.52, color="#4f46e5", alpha=0.9)
    for xi, n in zip(x, lengths):
        pts = [r["prefill_tok_s"] for r in groups[n]]
        ax.scatter([xi] * len(pts), pts, color="#111827", s=24, zorder=4)
    for bar, val in zip(bars, prefill_med):
        ax.text(bar.get_x() + bar.get_width() / 2, val + max(prefill_med) * 0.03,
                f"{val:,.1f} tok/s", ha="center", va="bottom", fontweight="bold", fontsize=10)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Tokens / second (higher is faster)")
    ax.set_title("Prefill Throughput")
    ax.set_ylim(0, max(prefill_med) * 1.22)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("m5-pro-qwen4-run/runs.csv"))
    parser.add_argument("--out", type=Path, default=Path("figures/m5_pro_qwen4_benchmark.png"))
    parser.add_argument(
        "--title",
        default="Qwen4-35B-A3B (Q4_K_M) on Apple M5 Pro (64 GB, Metal, ctx 8192)",
    )
    args = parser.parse_args()
    plot_benchmark(args.csv, args.out, args.title)
    print(f"Saved chart to {args.out}")


if __name__ == "__main__":
    main()
