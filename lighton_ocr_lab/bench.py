import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import psutil
from rapidfuzz.distance import Levenshtein


LIGHTON_BACKENDS = [
    "lighton-3-0.8b",
    "lighton-3-0.8b-grounding",
    "lighton-3-1b",
    "lighton-3-1b-grounding",
]
ALL_BACKENDS = LIGHTON_BACKENDS + ["ocria", "paddle"]


def raw_norm(s: str) -> str:
    return " ".join(re.sub(r"[|*#`]", " ", s).split()).casefold()


def clean_norm(s: str) -> str:
    # Strip LightOnOCR-3 grounding tags like ![title](80,70,920,140)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", s)
    # Strip fenced code language tags like ```python
    t = re.sub(r"```[a-zA-Z0-9_+-]*", " ", t)
    # Strip HTML tags
    t = re.sub(r"<[^>]+>", " ", t)
    # Strip markdown formatting markers and table divider dashes
    t = re.sub(r"[|*#`]", " ", t)
    t = re.sub(r"(?:^|\s)-{3,}(?=\s|$)", " ", t)
    return " ".join(t.split()).casefold()


def score_text(row: dict, text: str) -> dict:
    r_ref = raw_norm(row["reference"])
    r_pred = raw_norm(text)
    c_ref = clean_norm(row["reference"])
    c_pred = clean_norm(text)
    return {
        "raw_cer": Levenshtein.distance(r_ref, r_pred) / len(r_ref),
        "raw_field_recall": sum(raw_norm(f) in r_pred for f in row["fields"]) / len(row["fields"]),
        "clean_cer": Levenshtein.distance(c_ref, c_pred) / len(c_ref),
        "clean_field_recall": sum(clean_norm(f) in c_pred for f in row["fields"]) / len(row["fields"]),
        "output_chars": len(text),
    }


def run_monitored_subprocess(cmd: list[str], env: dict, measure_gpu: bool, timeout_s: int = 120):
    start = time.perf_counter()
    peak_rss = 0
    gpu_peak = None
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        proc = subprocess.Popen(cmd, stdout=stdout, stderr=stderr, env=env)
        root = psutil.Process(proc.pid)
        while proc.poll() is None:
            if time.perf_counter() - start > timeout_s:
                proc.kill()
                proc.wait()
                raise RuntimeError(f"Timeout after {timeout_s}s")
            try:
                rss = 0
                for child in [root, *root.children(recursive=True)]:
                    try:
                        rss += child.memory_info().rss
                    except psutil.Error:
                        pass
                peak_rss = max(peak_rss, rss)
            except psutil.Error:
                pass
            if measure_gpu:
                try:
                    q = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                        text=True,
                        timeout=3,
                    )
                    gpu_peak = max(gpu_peak or 0, int(q.strip()))
                except (OSError, ValueError, subprocess.SubprocessError):
                    pass
            time.sleep(0.15)
        stdout.seek(0)
        stderr.seek(0)
        raw_out = stdout.read().decode(errors="replace")
        raw_err = stderr.read().decode(errors="replace")
        elapsed = time.perf_counter() - start
        if proc.returncode:
            raise RuntimeError(raw_err[-3000:] or raw_out[-3000:])
    return raw_out, elapsed, (peak_rss / (1024 ** 2) if peak_rss else None), gpu_peak


def run_cold(args, rows: list[dict], out_dir: Path):
    done = set()
    metrics_path = out_dir / "metrics.jsonl"
    if args.resume and metrics_path.exists():
        for line in metrics_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["file"], r["repeat"]))

    for row in rows:
        for repeat in range(args.repeats):
            if (row["file"], repeat) in done:
                continue
            rec = {
                "suite": args.suite,
                "mode": "cold",
                "backend": args.backend,
                "file": row["file"],
                "kind": row["kind"],
                "repeat": repeat,
            }
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    if args.backend in LIGHTON_BACKENDS:
                        out_json = str(Path(tmp) / "res.json")
                        cmd = [
                            args.lighton_python,
                            "lighton_worker.py",
                            "--backend",
                            args.backend,
                            "--pdf",
                            row["file"],
                            "--out-json",
                            out_json,
                            "--max-new-tokens",
                            str(args.max_new_tokens),
                        ]
                        _, elapsed, rss_mb, gpu_peak = run_monitored_subprocess(
                            cmd, dict(os.environ), measure_gpu=True, timeout_s=150
                        )
                        data = json.loads(Path(out_json).read_text())
                        text = data["text"]
                        rec.update(
                            seconds=elapsed,
                            load_seconds=data.get("load_seconds"),
                            infer_seconds=data.get("seconds"),
                            output_tokens=data.get("output_tokens"),
                            tokens_per_sec=data.get("tokens_per_sec"),
                            peak_sampled_process_rss_mb=rss_mb,
                            peak_torch_vram_mib=data.get("peak_torch_vram_mib"),
                            peak_sampled_device_vram_mib=max(
                                [v for v in [gpu_peak, data.get("peak_device_vram_mib")] if v is not None],
                                default=None,
                            ),
                        )
                    elif args.backend == "ocria":
                        cmd = [
                            args.lit,
                            "parse",
                            row["file"],
                            "--format",
                            "markdown",
                            "--ocr-backend",
                            "ocria-nano",
                        ]
                        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
                        text, elapsed, rss_mb, _ = run_monitored_subprocess(
                            cmd, env, measure_gpu=False, timeout_s=90
                        )
                        rec.update(
                            seconds=elapsed,
                            peak_sampled_process_rss_mb=rss_mb,
                            peak_sampled_device_vram_mib=None,
                        )
                    elif args.backend == "paddle":
                        cmd = [
                            args.paddle_python,
                            "../ocr_benchmark_lab/paddle_worker.py",
                            row["file"],
                            tmp,
                        ]
                        _, elapsed, rss_mb, gpu_peak = run_monitored_subprocess(
                            cmd, dict(os.environ), measure_gpu=True, timeout_s=120
                        )
                        files = sorted(Path(tmp).rglob("*.md"))
                        if not files:
                            raise RuntimeError("No markdown output from paddle_worker")
                        text = "\n".join(f.read_text() for f in files)
                        rec.update(
                            seconds=elapsed,
                            peak_sampled_process_rss_mb=rss_mb,
                            peak_sampled_device_vram_mib=gpu_peak,
                        )

                rec.update(score_text(row, text), status="ok")
                (out_dir / f"{Path(row['file']).stem}_{repeat}.md").write_text(text)
            except Exception as e:
                rec.update(status="error", error=str(e))

            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(rec, flush=True)


def run_warm(args, rows: list[dict], out_dir: Path):
    if args.backend == "ocria":
        raise SystemExit("ocria CLI runs per-document; use --mode cold for ocria.")

    row_by_file = {r["file"]: r for r in rows}
    jobs = []
    for row in rows:
        for repeat in range(args.repeats):
            jobs.append(
                {
                    "file": row["file"],
                    "repeat": repeat,
                    "out_md": str(out_dir / f"{Path(row['file']).stem}_{repeat}.md"),
                }
            )

    metrics_path = out_dir / "metrics.jsonl"
    with tempfile.TemporaryDirectory() as tmp:
        batch_json = str(Path(tmp) / "jobs.json")
        out_json = str(Path(tmp) / "results.json")
        Path(batch_json).write_text(json.dumps(jobs))

        if args.backend in LIGHTON_BACKENDS:
            cmd = [
                args.lighton_python,
                "lighton_worker.py",
                "--backend",
                args.backend,
                "--batch-json",
                batch_json,
                "--out-json",
                out_json,
                "--max-new-tokens",
                str(args.max_new_tokens),
            ]
        elif args.backend == "paddle":
            cmd = [
                args.paddle_python,
                "paddle_warm_worker.py",
                "--batch-json",
                batch_json,
                "--out-json",
                out_json,
            ]

        _, total_elapsed, peak_rss_mb, peak_gpu_mib = run_monitored_subprocess(
            cmd, dict(os.environ), measure_gpu=True, timeout_s=max(900, len(jobs) * 200)
        )
        raw_results = json.loads(Path(out_json).read_text())

    for item in raw_results:
        row = row_by_file[item["file"]]
        rec = {
            "suite": args.suite,
            "mode": "warm",
            "backend": args.backend,
            "file": item["file"],
            "kind": row["kind"],
            "repeat": item["repeat"],
            "status": item["status"],
            "batch_peak_rss_mb": peak_rss_mb,
            "batch_peak_device_vram_mib": peak_gpu_mib,
        }
        if item["status"] == "ok":
            md_path = out_dir / f"{Path(item['file']).stem}_{item['repeat']}.md"
            text = md_path.read_text()
            rec.update(
                seconds=item["seconds"],
                load_seconds=item.get("load_seconds"),
                output_tokens=item.get("output_tokens"),
                tokens_per_sec=item.get("tokens_per_sec"),
                peak_torch_vram_mib=item.get("peak_torch_vram_mib"),
                peak_sampled_device_vram_mib=item.get("peak_device_vram_mib") or peak_gpu_mib,
                peak_sampled_process_rss_mb=peak_rss_mb,
            )
            rec.update(score_text(row, text))
        else:
            rec["error"] = item.get("error", "unknown error")
        with metrics_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(rec, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=["parity", "hard"], required=True)
    p.add_argument("--mode", choices=["cold", "warm"], required=True)
    p.add_argument("--backend", choices=ALL_BACKENDS, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--lighton-python", default=".venv/bin/python")
    p.add_argument("--lit", default="../ocr_benchmark_lab/.venv/bin/lit")
    p.add_argument("--paddle-python", default="../ocr_benchmark_lab/.venv-paddle/bin/python")
    p.add_argument("--out-root", default="results")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    manifest_file = Path("parity_manifest.json" if args.suite == "parity" else "hard_manifest.json")
    rows = json.loads(manifest_file.read_text())
    if args.limit:
        rows = rows[: args.limit]

    out_dir = Path(args.out_root) / args.suite / args.mode / args.backend
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "cold":
        run_cold(args, rows, out_dir)
    else:
        run_warm(args, rows, out_dir)


if __name__ == "__main__":
    main()
