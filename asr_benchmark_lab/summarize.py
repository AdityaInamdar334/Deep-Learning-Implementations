#!/usr/bin/env python3
"""Aggregate ASR benchmark metrics into Markdown tables, CSV, and publication-grade PNG charts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CATEGORIES = [
    "clean_read",
    "noisy_5db",
    "telephone_8k",
    "overlap_speech",
    "earnings_jargon",
    "long_form_ts",
]

BACKEND_LABELS = {
    "qwen3_asr_17b": "Qwen3-ASR-1.7B (Audio-LLM BF16)",
    "qwen3_asr_06b": "Qwen3-ASR-0.6B (Audio-LLM BF16)",
    "fun_asr_nano_2512": "Fun-ASR-Nano-2512 (SenseVoice+Qwen3)",
    "granite_speech_33_2b": "Granite-Speech-3.3-2B (Audio-LLM NF4)",
    "voxtral_mini_4b_rt": "Voxtral-Mini-4B-Realtime (2602 NF4)",
    "voxtral_mini_3b": "Voxtral-Mini-3B (2507 Audio-LLM NF4)",
    "seamless_m4t_v2_large": "SeamlessM4T-v2-Large (w2v-BERT2 FP16)",
    "whisper_large_v3_pt": "Whisper-Large-v3 (1.55B PyTorch FP16)",
    "faster_whisper_large_v3_vad": "Faster-Whisper-Large-v3 (CT2 INT8+VAD)",
    "whisper_medium_pt": "Whisper-Medium (769M 24+24 FP16)",
    "whisper_small_pt": "Whisper-Small (244M 12+12 FP16)",
    "whisper_base_pt": "Whisper-Base (74M 6+6 FP16)",
    "whisper_tiny_pt": "Whisper-Tiny (39M 4+4 FP16)",
    "whisper_v3_turbo_pt": "Whisper-v3-Turbo (809M PyTorch FP16)",
    "distil_whisper_v3_5": "Distil-Whisper-v3.5 (756M PyTorch FP16)",
    "distil_whisper_medium_en": "Distil-Whisper-Medium.en (394M FP16)",
    "faster_whisper_v3_turbo_vad": "Faster-Whisper-Turbo (CT2 INT8+VAD)",
    "faster_whisper_v3_turbo": "Faster-Whisper-Turbo (CT2 INT8 raw)",
    "canary_1b_v2": "Canary-1B-v2 (FastConformer-AED ONNX)",
    "parakeet_tdt_06b_v2": "Parakeet-TDT-0.6B-v2 (EN CUDA ONNX)",
    "parakeet_tdt_06b_v3": "Parakeet-TDT-0.6B-v3 (Multi CUDA ONNX)",
    "parakeet_rnnt_06b": "Parakeet-RNNT-0.6B (RNN-T CUDA ONNX)",
    "parakeet_ctc_06b": "Parakeet-CTC-0.6B (CTC CUDA ONNX)",
    "moonshine_base": "Moonshine-Base (61.5M FP16)",
    "moonshine_tiny": "Moonshine-Tiny (27.1M FP16)",
    "mms_1b_all": "MMS-1B-All (1.0B 1100-Lang CTC FP16)",
    "wav2vec2_conformer_rope": "Wav2Vec2-Conformer-RoPE (618M CTC)",
    "hubert_large_960h": "HuBERT-Large-960h (316M CTC FP16)",
    "wav2vec2_large_960h": "Wav2Vec2-Large-960h (317M CTC FP16)",
    "wav2vec2_base_960h": "Wav2Vec2-Base-960h (95M CTC FP16)",
}


def load_records(root: Path, mode: str) -> list[dict[str, Any]]:
    rows = []
    fname = f"{mode}_metrics.jsonl"
    for p in sorted(root.glob(f"*/{fname}")):
        for line in p.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def med(vals: list[float]) -> float | None:
    return float(np.median(vals)) if vals else None


def mean(vals: list[float]) -> float | None:
    return float(np.mean(vals)) if vals else None


def fmt(v: float | None, spec: str = ".4f", dash: str = "—") -> str:
    return dash if v is None else format(v, spec)


def summarize(root: Path) -> None:
    warm = load_records(root, "warm")
    cold = load_records(root, "cold")
    backends = sorted({r["backend"] for r in warm}, key=lambda b: list(BACKEND_LABELS).index(b) if b in BACKEND_LABELS else 99)

    overall_rows = []
    cat_rows = []

    for b in backends:
        sub = [r for r in warm if r["backend"] == b]
        ok = [r for r in sub if r.get("ok")]
        total_audio = sum(r["duration_s"] for r in ok)
        total_infer = sum(r["infer_s"] for r in ok)
        pooled_rtf = total_infer / total_audio if total_audio > 0 else None
        # Weighted WER by reference word count
        w_wer = (
            sum(r["wer"] * r["ref_words"] for r in ok) / sum(r["ref_words"] for r in ok)
            if ok
            else None
        )
        w_cer = mean([r["cer"] for r in ok])
        ent = mean([r["entity_recall"] for r in ok])
        j_vals = [r["joules"] for r in ok if r.get("joules") is not None]
        j_per_hr = (sum(j_vals) * 3600.0 / total_audio) if (j_vals and len(j_vals) == len(ok) and total_audio > 0) else None
        watts = mean([r["watts"] for r in ok if r.get("watts") is not None])
        vram = max((r["peak_device_vram_mib"] for r in ok if r.get("peak_device_vram_mib") is not None), default=None)
        torch_vram = max((r["peak_torch_vram_mib"] for r in ok if r.get("peak_torch_vram_mib") is not None), default=None)
        rss = max((r["rss_mb"] for r in ok if r.get("rss_mb") is not None), default=None)
        ts_drifts = [r["ts_drift_median_ms"] for r in ok if r["category"] == "long_form_ts" and r.get("ts_drift_median_ms") is not None]
        ts_p95s = [r["ts_drift_p95_ms"] for r in ok if r["category"] == "long_form_ts" and r.get("ts_drift_p95_ms") is not None]
        ts_gran = next((r.get("ts_granularity") for r in ok if r["category"] == "long_form_ts" and r.get("ts_granularity")), "none")

        c_sub = [r for r in cold if r["backend"] == b and r.get("ok")]
        cold_load = med([r["load_s"] for r in c_sub if r.get("load_s") is not None])
        cold_wall = med([r["wall_s"] for r in c_sub if r.get("wall_s") is not None])

        overall_rows.append({
            "backend": b,
            "label": BACKEND_LABELS.get(b, b),
            "ok": f"{len(ok)}/{len(sub)}",
            "weighted_wer_pct": round(w_wer * 100, 2) if w_wer is not None else None,
            "mean_cer_pct": round(w_cer * 100, 2) if w_cer is not None else None,
            "entity_recall_pct": round(ent * 100, 2) if ent is not None else None,
            "pooled_rtf": round(pooled_rtf, 5) if pooled_rtf is not None else None,
            "x_realtime": round(1.0 / pooled_rtf, 1) if pooled_rtf else None,
            "ts_granularity": ts_gran,
            "ts_drift_med_ms": round(med(ts_drifts), 1) if ts_drifts else None,
            "ts_drift_p95_ms": round(med(ts_p95s), 1) if ts_p95s else None,
            "peak_vram_mib": round(vram, 0) if vram is not None else None,
            "peak_torch_vram_mib": round(torch_vram, 0) if torch_vram is not None else None,
            "mean_watts": round(watts, 1) if watts is not None else None,
            "joules_per_audio_hr": round(j_per_hr, 1) if j_per_hr is not None else None,
            "cold_load_s": round(cold_load, 2) if cold_load is not None else None,
            "cold_wall_s": round(cold_wall, 2) if cold_wall is not None else None,
            "peak_rss_mb": round(rss, 0) if rss is not None else None,
        })

        for cat in CATEGORIES:
            csub = [r for r in ok if r["category"] == cat]
            if not csub:
                continue
            caud = sum(r["duration_s"] for r in csub)
            cinf = sum(r["infer_s"] for r in csub)
            crtf = cinf / caud if caud > 0 else None
            cwer = sum(r["wer"] * r["ref_words"] for r in csub) / sum(r["ref_words"] for r in csub)
            ccer = mean([r["cer"] for r in csub])
            cent = mean([r["entity_recall"] for r in csub])
            cj = [r["joules"] for r in csub if r.get("joules") is not None]
            cjhr = (sum(cj) * 3600.0 / caud) if (cj and len(cj) == len(csub)) else None
            cdrift = [r["ts_drift_median_ms"] for r in csub if r.get("ts_drift_median_ms") is not None]
            cat_rows.append({
                "backend": b,
                "category": cat,
                "n": len(csub),
                "wer_pct": round(cwer * 100, 2),
                "cer_pct": round(ccer * 100, 2) if ccer is not None else None,
                "entity_recall_pct": round(cent * 100, 2) if cent is not None else None,
                "rtf": round(crtf, 5) if crtf is not None else None,
                "x_realtime": round(1.0 / crtf, 1) if crtf else None,
                "med_infer_s": round(med([r["infer_s"] for r in csub]), 3),
                "ts_drift_ms": round(med(cdrift), 1) if cdrift else None,
                "joules_per_hr": round(cjhr, 1) if cjhr is not None else None,
                "peak_vram_mib": round(max(r["peak_device_vram_mib"] for r in csub if r.get("peak_device_vram_mib") is not None), 0),
                "len_ratio": round(mean([r["length_ratio"] for r in csub]), 3),
            })

    # Write CSVs
    if overall_rows:
        with (root / "leaderboard.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(overall_rows[0]))
            w.writeheader()
            w.writerows(overall_rows)
    if cat_rows:
        with (root / "by_category.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cat_rows[0]))
            w.writeheader()
            w.writerows(cat_rows)

    # Emit Markdown summary
    md = [f"# RTX 3060 6 GB Master ASR Leaderboard Summary ({len(overall_rows)} Models)", ""]
    md.append("## Overall Leaderboard (Warm Pooled Across All 6 Categories)")
    md.append("")
    md.append("| Model | OK | WER (%) | CER (%) | Entity Recall (%) | RTF | Speed (xRT) | TS Drift (ms) | Peak VRAM (MiB) | Watts | J / Audio Hr | Cold Load (s) |")
    md.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in sorted(overall_rows, key=lambda x: x["weighted_wer_pct"] if x["weighted_wer_pct"] is not None else 999):
        ts_str = f"{r['ts_drift_med_ms']:.0f} ({r['ts_granularity']})" if r["ts_drift_med_ms"] is not None else "—"
        md.append(
            f"| **{r['label']}** | {r['ok']} | {fmt(r['weighted_wer_pct'], '.2f')} | {fmt(r['mean_cer_pct'], '.2f')} | "
            f"{fmt(r['entity_recall_pct'], '.1f')} | {fmt(r['pooled_rtf'], '.4f')} | {fmt(r['x_realtime'], '.1f')}x | "
            f"{ts_str} | {fmt(r['peak_vram_mib'], '.0f')} | {fmt(r['mean_watts'], '.1f')} | "
            f"{fmt(r['joules_per_audio_hr'], '.0f')} | {fmt(r['cold_load_s'], '.2f')} |"
        )

    md.append("")
    md.append("## Per-Category WER (%) Breakdown")
    md.append("")
    md.append("| Model | `clean_read` | `noisy_5db` | `telephone_8k` | `overlap_speech` | `earnings_jargon` | `long_form_ts` |")
    md.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    cat_lookup = {(r["backend"], r["category"]): r for r in cat_rows}
    for r in sorted(overall_rows, key=lambda x: x["weighted_wer_pct"] if x["weighted_wer_pct"] is not None else 999):
        b = r["backend"]
        cells = [fmt(cat_lookup.get((b, c), {}).get("wer_pct"), ".2f") for c in CATEGORIES]
        md.append(f"| **{r['label']}** | " + " | ".join(cells) + " |")

    md.append("")
    md.append("## Per-Category Speed (x Real-Time) Breakdown")
    md.append("")
    md.append("| Model | `clean_read` | `noisy_5db` | `telephone_8k` | `overlap_speech` | `earnings_jargon` | `long_form_ts` |")
    md.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in sorted(overall_rows, key=lambda x: -(x["x_realtime"] or 0)):
        b = r["backend"]
        cells = [
            f"{cat_lookup[(b, c)]['x_realtime']:.1f}x" if (b, c) in cat_lookup and cat_lookup[(b, c)].get("x_realtime") else "—"
            for c in CATEGORIES
        ]
        md.append(f"| **{r['label']}** | " + " | ".join(cells) + " |")

    (root / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # Generate 2x2 overview chart
    if overall_rows:
        ordered = sorted(overall_rows, key=lambda x: x["weighted_wer_pct"] if x["weighted_wer_pct"] is not None else 999)
        short_names = [r["backend"].replace("_", " ") for r in ordered]
        palette = [
            "#0f766e", "#14b8a6", "#0284c7", "#2563eb", "#4f46e5",
            "#7c3aed", "#c026d3", "#e11d48", "#ea580c", "#64748b",
        ]
        colors = [palette[i % len(palette)] for i in range(len(ordered))]
        fig_h = max(8.5, 1.05 * len(ordered))

        fig, axes = plt.subplots(2, 2, figsize=(15, fig_h), layout="constrained")
        # 1. Weighted WER (%)
        ax = axes[0, 0]
        vals = [r["weighted_wer_pct"] or 0 for r in ordered]
        bars = ax.barh(short_names, vals, color=colors)
        ax.invert_yaxis()
        ax.set_title("Pooled Word Error Rate (%, lower is better)")
        ax.set_xlim(0, max(vals) * 1.18 + 1.0)
        for bar, v in zip(bars, vals):
            ax.text(v + max(vals) * 0.015, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)

        # 2. Speed (x Real-Time)
        ax = axes[0, 1]
        vals = [r["x_realtime"] or 0 for r in ordered]
        bars = ax.barh(short_names, vals, color=colors)
        ax.invert_yaxis()
        ax.set_title("Throughput (x Real-Time, higher is better)")
        ax.set_xlim(0, max(vals) * 1.18 + 1.0)
        for bar, v in zip(bars, vals):
            ax.text(v + max(vals) * 0.015, bar.get_y() + bar.get_height() / 2, f"{v:.1f}x", va="center", fontsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)

        # 3. Energy per Hour of Audio (kJ)
        ax = axes[1, 0]
        vals = [(r["joules_per_audio_hr"] or 0) / 1000.0 for r in ordered]
        bars = ax.barh(short_names, vals, color=colors)
        ax.invert_yaxis()
        ax.set_title("GPU Energy per Hour of Audio (kJ, lower is better)")
        ax.set_xlim(0, max(vals) * 1.18 + 1.0)
        for bar, v in zip(bars, vals):
            ax.text(v + max(vals) * 0.015, bar.get_y() + bar.get_height() / 2, f"{v:.2f} kJ", va="center", fontsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)

        # 4. Peak Device VRAM (MiB)
        ax = axes[1, 1]
        vals = [r["peak_vram_mib"] or 0 for r in ordered]
        bars = ax.barh(short_names, vals, color=colors)
        ax.invert_yaxis()
        ax.axvline(5806, color="#c1121f", linestyle="--", linewidth=1.2, label="RTX 3060 CUDA Limit (5,806 MiB)")
        ax.set_title("Peak Device VRAM (MiB)")
        ax.set_xlim(0, 6800)
        for bar, v in zip(bars, vals):
            ax.text(v + 80, bar.get_y() + bar.get_height() / 2, f"{v:.0f} MiB", va="center", fontsize=8.5)
        ax.legend(loc="lower right", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)

        fig.suptitle(f"RTX 3060 Laptop 6 GB — Master ASR Leaderboard ({len(ordered)} Models, 6 Failure Modes)", fontsize=13, fontweight="bold")
        fig.savefig(root / "leaderboard_overview.png", dpi=200)
        plt.close(fig)

        # Heatmap of WER by category
        fig, ax = plt.subplots(figsize=(11.5, max(4.8, 0.55 * len(ordered) + 1.4)), layout="constrained")
        mat = np.array([
            [cat_lookup.get((r["backend"], c), {}).get("wer_pct", np.nan) for c in CATEGORIES]
            for r in ordered
        ])
        im = ax.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0, vmax=min(60.0, max(35.0, float(np.nanmax(mat)))))
        ax.set_xticks(range(len(CATEGORIES)), CATEGORIES, rotation=20, ha="right")
        ax.set_yticks(range(len(ordered)), [r["label"] for r in ordered])
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:.1f}%", ha="center", va="center",
                            color="white" if val > 25 else "black", fontsize=9, fontweight="bold")
        fig.colorbar(im, ax=ax, label="WER (%)")
        ax.set_title(f"Word Error Rate (%) by Audio Failure Mode — RTX 3060 6 GB ({len(ordered)} Models)")
        fig.savefig(root / "wer_by_category.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results"))
    args = p.parse_args()
    summarize(args.root)
