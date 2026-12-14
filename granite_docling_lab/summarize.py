import argparse
import json
import statistics as s
from pathlib import Path


def fmt(vals, digits=4):
    return f"{s.median(vals):.{digits}f}" if vals else "N/A"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results")
    args = p.parse_args()

    root = Path(args.root)
    paths = sorted(root.glob("*/*/*/metrics.jsonl"))
    if not paths:
        print(f"No metrics found under {root}")
        return

    print("| Suite | Mode | Backend | Kind | OK | ParseOK | FineRoute | Med Sec | Pages/Min | Clean CER | Clean Recall | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |")
    print("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for path in paths:
        suite, mode, backend = path.parts[-4:-1]
        rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        for kind in sorted({r["kind"] for r in rows}):
            sub = [r for r in rows if r["kind"] == kind]
            ok = [r for r in sub if r["status"] == "ok"]
            secs = [r["seconds"] for r in ok if r.get("seconds") is not None]
            ppm = f"{60.0 / s.median(secs):.1f}" if secs else "N/A"
            c_cer = [r["clean_cer"] for r in ok if r.get("clean_cer") is not None]
            c_rec = [r["clean_field_recall"] for r in ok if r.get("clean_field_recall") is not None]
            tps = [r["tokens_per_sec"] for r in ok if r.get("tokens_per_sec") is not None]
            vram = [r["peak_sampled_device_vram_mib"] for r in ok if r.get("peak_sampled_device_vram_mib") is not None]
            rss = [r["peak_sampled_process_rss_mb"] for r in ok if r.get("peak_sampled_process_rss_mb") is not None]
            pok = sum(1 for r in ok if r.get("parse_ok") is True)
            fr_vals = [r["fine_route"] for r in ok if r.get("fine_route") is not None]
            fr_s = f"{sum(1 for v in fr_vals if v)}/{len(fr_vals)}" if fr_vals else "N/A"
            print(
                f"| {suite} | {mode} | `{backend}` | {kind} | {len(ok)}/{len(sub)} | {pok}/{len(ok)} | {fr_s} | "
                f"{fmt(secs, 3)} | {ppm} | {fmt(c_cer, 4)} | {fmt(c_rec, 4)} | "
                f"{fmt(tps, 1)} | {fmt(vram, 0)} | {fmt(rss, 0)} |"
            )


if __name__ == "__main__":
    main()
