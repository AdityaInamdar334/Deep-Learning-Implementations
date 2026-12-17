#!/usr/bin/env python3
"""RTX 3060 6 GB ASR Benchmark Harness (Wave-1: 5 Architectures).

Runs isolated subprocesses per backend so VRAM/RSS/cuDNN state never leaks between models.
Automatically configures LD_LIBRARY_PATH for .venv NVIDIA CUDA/cuDNN wheels.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import metrics as asr_metrics

ALL_BACKENDS = [
    "whisper_v3_turbo_pt",
    "faster_whisper_v3_turbo",
    "faster_whisper_v3_turbo_vad",
    "faster_whisper_large_v3_vad",
    "parakeet_tdt_06b_v3",
    "moonshine_base",
    "qwen3_asr_17b",
    "whisper_large_v3_pt",
    "whisper_medium_pt",
    "whisper_small_pt",
    "whisper_base_pt",
    "whisper_tiny_pt",
    "distil_whisper_v3_5",
    "distil_whisper_medium_en",
    "qwen3_asr_06b",
    "canary_1b_v2",
    "wav2vec2_large_960h",
    "wav2vec2_base_960h",
    "mms_1b_all",
    "hubert_large_960h",
    "wav2vec2_conformer_rope",
    "parakeet_ctc_06b",
    "parakeet_rnnt_06b",
    "parakeet_tdt_06b_v2",
    "moonshine_tiny",
    "granite_speech_33_2b",
    "voxtral_mini_3b",
    "voxtral_mini_4b_rt",
    "fun_asr_nano_2512",
    "seamless_m4t_v2_large",
]


def build_cuda_env(python_exe: str) -> dict[str, str]:
    env = os.environ.copy()
    venv_root = Path(python_exe).absolute().parent.parent
    lib_dirs = sorted(glob.glob(str(venv_root / "lib" / "python*" / "site-packages" / "nvidia" / "*" / "lib")))
    existing = env.get("LD_LIBRARY_PATH", "")
    parts = lib_dirs + ([existing] if existing else [])
    if parts:
        env["LD_LIBRARY_PATH"] = ":".join(parts)
    zig_cc = venv_root / "bin" / "zig-cc"
    if zig_cc.exists() and not env.get("CC"):
        env["CC"] = str(zig_cc)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    return env


def save_hardware_info(out_root: Path, python_exe: str) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    if not (out_root / "cpu.txt").exists():
        (out_root / "cpu.txt").write_text(subprocess.check_output(["lscpu"], text=True))
    if not (out_root / "gpu.txt").exists():
        (out_root / "gpu.txt").write_text(subprocess.check_output(["nvidia-smi"], text=True))
    if not (out_root / "packages.txt").exists():
        (out_root / "packages.txt").write_text(
            subprocess.check_output([python_exe, "-m", "pip", "freeze"], text=True)
        )


def enrich_record(rec: dict, row: dict, mode: str, wall_s: float | None = None) -> dict:
    rec = dict(rec)
    rec["mode"] = mode
    dur = float(row["duration_s"])
    rec["duration_s"] = dur
    if wall_s is not None:
        rec["wall_s"] = round(wall_s, 4)
    if rec.get("ok"):
        infer_s = float(rec["infer_s"])
        rtf = infer_s / max(1e-6, dur)
        rec["rtf"] = round(rtf, 5)
        rec["x_realtime"] = round(1.0 / max(1e-6, rtf), 2)
        if rec.get("joules") is not None:
            rec["joules_per_audio_hr"] = round(float(rec["joules"]) * (3600.0 / max(1e-6, dur)), 1)
        else:
            rec["joules_per_audio_hr"] = None
        scored = asr_metrics.score_prediction(
            row,
            rec.get("text") or "",
            pred_words=rec.get("words"),
            pred_segments=rec.get("segments"),
        )
        rec.update(scored)
    return rec


def run_warm(backend: str, rows: list[dict], repeats: int, out_dir: Path, python_exe: str, env: dict[str, str]) -> None:
    jobs = []
    row_by_id = {r["id"]: r for r in rows}
    for rep in range(repeats):
        for r in rows:
            jobs.append({
                "id": r["id"],
                "category": r["category"],
                "file": str(Path(r["file"]).resolve()),
                "duration_s": r["duration_s"],
                "repeat": rep,
            })

    with tempfile.TemporaryDirectory() as tmp:
        manifest_file = Path(tmp) / "jobs.json"
        raw_out = Path(tmp) / "raw.jsonl"
        manifest_file.write_text(json.dumps(jobs))
        cmd = [
            python_exe,
            "asr_worker.py",
            "--backend", backend,
            "--batch-manifest", str(manifest_file),
            "--out", str(raw_out),
        ]
        print(f"\n=== WARM [{backend}] ({len(jobs)} runs) ===", flush=True)
        subprocess.run(cmd, env=env, check=True)

        out_dir.mkdir(parents=True, exist_ok=True)
        tx_dir = out_dir / "transcripts"
        tx_dir.mkdir(exist_ok=True)
        scored_lines = []
        for line in raw_out.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            row = row_by_id[rec["id"]]
            enriched = enrich_record(rec, row, mode="warm")
            # Save repeat-0 transcripts cleanly for qualitative audit
            if enriched.get("ok") and enriched["repeat"] == 0:
                (tx_dir / f"{enriched['id']}.txt").write_text(
                    f"REF:  {row['reference']}\nPRED: {enriched.get('text', '')}\n"
                    f"WER={enriched.get('wer')} CER={enriched.get('cer')} "
                    f"ENT_REC={enriched.get('entity_recall')} RTF={enriched.get('rtf')} "
                    f"TS_DRIFT_MS={enriched.get('ts_drift_median_ms')}\n"
                )
            # Strip bulky word arrays from metrics jsonl to keep repo lightweight
            slim = {k: v for k, v in enriched.items() if k not in ("words", "segments")}
            slim["n_words_ts"] = len(enriched.get("words") or [])
            slim["n_segments_ts"] = len(enriched.get("segments") or [])
            scored_lines.append(json.dumps(slim))
        (out_dir / "warm_metrics.jsonl").write_text("\n".join(scored_lines) + "\n")


def run_cold(backend: str, rows: list[dict], out_dir: Path, python_exe: str, env: dict[str, str]) -> None:
    print(f"\n=== COLD [{backend}] ({len(rows)} clips) ===", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for idx, row in enumerate(rows, 1):
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "cold.json"
            cmd = [
                python_exe,
                "asr_worker.py",
                "--backend", backend,
                "--single", str(Path(row["file"]).resolve()),
                "--out", str(out_json),
            ]
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
            wall_s = time.perf_counter() - t0
            if proc.returncode == 0 and out_json.exists():
                rec = json.loads(out_json.read_text())
                rec.update(ok=True, id=row["id"], category=row["category"], repeat=0)
            else:
                rec = {
                    "ok": False,
                    "backend": backend,
                    "id": row["id"],
                    "category": row["category"],
                    "repeat": 0,
                    "error": (proc.stderr or proc.stdout)[-2000:],
                }
            enriched = enrich_record(rec, row, mode="cold", wall_s=wall_s)
            slim = {k: v for k, v in enriched.items() if k not in ("words", "segments")}
            lines.append(json.dumps(slim))
            print(
                f"  [cold {backend}] {idx}/{len(rows)} {row['id']} ok={enriched['ok']} "
                f"wall={wall_s:.2f}s load={enriched.get('load_s')}s infer={enriched.get('infer_s')}s",
                flush=True,
            )
    (out_dir / "cold_metrics.jsonl").write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, default=Path("dataset/manifest.json"))
    p.add_argument("--out-root", type=Path, default=Path("results"))
    p.add_argument("--backends", nargs="+", default=ALL_BACKENDS, choices=ALL_BACKENDS)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--cold-per-cat", type=int, default=1)
    p.add_argument("--smoke", action="store_true", help="1 clip per category, 1 warm repeat, no cold")
    p.add_argument("--skip-cold", action="store_true")
    p.add_argument("--python", default=sys.executable)
    args = p.parse_args()

    manifest = json.loads(args.manifest.read_text())
    save_hardware_info(args.out_root, args.python)
    env = build_cuda_env(args.python)

    if args.smoke:
        seen = set()
        warm_rows = []
        for r in manifest:
            if r["category"] not in seen:
                warm_rows.append(r)
                seen.add(r["category"])
        repeats = 1
        cold_rows = []
    else:
        warm_rows = manifest
        repeats = args.repeats
        cold_rows = []
        if not args.skip_cold and args.cold_per_cat > 0:
            counts: dict[str, int] = {}
            for r in manifest:
                c = r["category"]
                if counts.get(c, 0) < args.cold_per_cat:
                    cold_rows.append(r)
                    counts[c] = counts.get(c, 0) + 1

    for backend in args.backends:
        bdir = args.out_root / backend
        run_warm(backend, warm_rows, repeats, bdir, args.python, env)
        if cold_rows:
            run_cold(backend, cold_rows, bdir, args.python, env)

    print("\nAll requested benchmark runs completed.", flush=True)


if __name__ == "__main__":
    main()
