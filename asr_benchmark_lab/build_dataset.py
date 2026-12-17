#!/usr/bin/env python3
"""Build a reproducible 30-clip, 6-category real-speech hard ASR benchmark suite.

Categories (16 kHz mono PCM16 WAV):
  1. clean_read      (6 clips): LibriSpeech test-clean, 6 distinct speakers (6-12s).
  2. noisy_5db       (6 clips): LibriSpeech test-other + deterministic 5 dB pink/babble + light reverb.
  3. telephone_8k    (4 clips): Paired clean_read clips degraded via 300-3400 Hz bandpass + 8 kHz + u-law.
  4. overlap_speech  (4 clips): Real LibriSpeech primary speaker + competing speaker at -7 dB SIR (+0.8s offset).
  5. earnings_jargon (6 clips): Real human corporate/financial calls from distil-whisper/earnings22 (accents/jargon/numbers).
  6. long_form_ts    (4 clips): 60-75s real multi-utterance concatenations with sample-exact [start_s, end_s] ground truth.
"""

from __future__ import annotations

import io
import json
import os
import re
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset
from scipy import signal

SR = 16000
OUT_DIR = Path("dataset")
MANIFEST_PATH = OUT_DIR / "manifest.json"


def decode_audio_bytes(audio_dict: dict) -> tuple[np.ndarray, int]:
    raw = audio_dict.get("bytes")
    if raw is not None:
        wav, sr = sf.read(io.BytesIO(raw), dtype="float32")
    else:
        wav, sr = sf.read(audio_dict["path"], dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR:
        g = np.gcd(sr, SR)
        wav = signal.resample_poly(wav, SR // g, sr // g).astype(np.float32)
    return wav, SR


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x * x) + 1e-12))


def peak_normalize(x: np.ndarray, target: float = 0.92) -> np.ndarray:
    m = float(np.max(np.abs(x)))
    if m > 1e-8:
        x = x * (target / m)
    return np.clip(x, -0.99, 0.99).astype(np.float32)


def make_pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    spec = np.fft.rfft(white)
    scale = np.where(freqs > 20.0, 1.0 / np.sqrt(np.maximum(freqs, 20.0)), 0.0)
    pink = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    return pink / (rms(pink) + 1e-8)


def add_room_reverb(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    ir_len = int(0.18 * SR)
    t = np.arange(ir_len, dtype=np.float32) / SR
    ir = rng.standard_normal(ir_len).astype(np.float32) * np.exp(-t / 0.045)
    ir[0] = 1.0
    ir /= np.sqrt(np.sum(ir * ir))
    y = signal.fftconvolve(x, ir, mode="full")[: len(x)].astype(np.float32)
    return 0.78 * x + 0.22 * y


def add_noisy_5db(x: np.ndarray, babble_pool: list[np.ndarray], rng: np.random.Generator, snr_db: float = 5.0) -> np.ndarray:
    rev = add_room_reverb(x, rng)
    pink = make_pink_noise(len(rev), rng)
    babble = np.zeros(len(rev), dtype=np.float32)
    for _ in range(3):
        src = babble_pool[int(rng.integers(0, len(babble_pool)))]
        rep = np.tile(src, int(np.ceil(len(rev) / len(src))) + 1)
        off = int(rng.integers(0, max(1, len(rep) - len(rev))))
        seg = rep[off : off + len(rev)]
        babble += seg / (rms(seg) + 1e-8)
    babble /= rms(babble) + 1e-8
    noise = 0.55 * pink + 0.45 * babble
    noise /= rms(noise) + 1e-8
    sig_rms = rms(rev)
    target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    return peak_normalize(rev + noise * target_noise_rms)


def degrade_telephone_8k(x: np.ndarray) -> np.ndarray:
    # 300-3400 Hz telephony bandpass -> 8 kHz -> 8-bit u-law companding -> 16 kHz
    sos = signal.butter(4, [300.0, 3400.0], btype="bandpass", fs=SR, output="sos")
    bp = signal.sosfilt(sos, x).astype(np.float32)
    down = signal.resample_poly(bp, 1, 2).astype(np.float32)
    down = peak_normalize(down, target=0.85)
    mu = 255.0
    comp = np.sign(down) * np.log1p(mu * np.abs(down)) / np.log1p(mu)
    quant = np.round((comp + 1.0) * 127.5) / 127.5 - 1.0
    exp = np.sign(quant) * (1.0 / mu) * ((1.0 + mu) ** np.abs(quant) - 1.0)
    up = signal.resample_poly(exp.astype(np.float32), 2, 1)[: len(x)].astype(np.float32)
    return peak_normalize(up)


def mix_overlap(primary: np.ndarray, interferer: np.ndarray, sir_db: float = 7.0, delay_s: float = 0.8) -> np.ndarray:
    p = primary.copy()
    start = min(int(delay_s * SR), max(0, len(p) - SR))
    avail = len(p) - start
    rep = np.tile(interferer, int(np.ceil(avail / len(interferer))) + 1)[:avail]
    fade = np.minimum(1.0, np.arange(avail, dtype=np.float32) / (0.15 * SR))
    rep = rep * fade
    target_rms = rms(p) / (10.0 ** (sir_db / 20.0))
    rep = rep * (target_rms / (rms(rep) + 1e-8))
    p[start:] += rep
    return peak_normalize(p)


def extract_key_terms(text: str) -> list[str]:
    stop = {
        "the", "and", "that", "this", "with", "from", "have", "were", "been",
        "they", "their", "there", "which", "would", "about", "could", "should",
        "into", "your", "more", "very", "just", "what", "when", "then", "than",
        "some", "also", "will", "here", "well", "know", "think", "going", "really",
        "because", "through", "where", "other", "these", "those", "being", "after",
    }
    words = re.findall(r"[A-Za-z0-9]+(?:['.-][A-Za-z0-9]+)*", text)
    # Prioritize digits/numbers and longer content words
    nums = [w for w in words if any(ch.isdigit() for ch in w)]
    content = [w for w in words if len(w) >= 6 and w.lower() not in stop and w not in nums]
    seen = set()
    terms = []
    for w in nums + content:
        k = w.lower()
        if k not in seen:
            seen.add(k)
            terms.append(w)
        if len(terms) >= 8:
            break
    return terms


def collect_librispeech(
    config: str,
    target_count: int,
    min_s: float,
    max_s: float,
    max_per_speaker: int = 3,
) -> list[dict]:
    ds = load_dataset("openslr/librispeech_asr", config, split="test", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    picked = []
    spk_counts: dict[str, int] = {}
    for row in ds:
        spk = str(row["speaker_id"])
        if spk_counts.get(spk, 0) >= max_per_speaker:
            continue
        wav, _ = decode_audio_bytes(row["audio"])
        dur = len(wav) / SR
        if not (min_s <= dur <= max_s):
            continue
        text = " ".join(row["text"].strip().split())
        if len(text.split()) < 10:
            continue
        picked.append({
            "id": str(row["id"]),
            "speaker_id": spk,
            "text": text,
            "wav": peak_normalize(wav),
            "duration_s": round(dur, 4),
        })
        spk_counts[spk] = spk_counts.get(spk, 0) + 1
        if len(picked) >= target_count:
            break
    return picked


def collect_earnings22(target_count: int = 6) -> list[dict]:
    ds = load_dataset("distil-whisper/earnings22", "chunked", split="test", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    jargon_re = re.compile(
        r"(\d|percent|million|billion|quarter|revenue|margin|ebitda|growth|guidance|capital|operating|fiscal|basis|points|year-over-year|cash|cloud|platform|software|market|enterprise|supply)",
        re.I,
    )
    picked = []
    last_idx = -100
    for idx, row in enumerate(ds):
        if idx - last_idx < 8:
            continue
        fid = str(row["file_id"])
        text = " ".join((row.get("transcription") or "").strip().split())
        if not text or "<" in text or "[" in text or "(" in text:
            continue
        if len(text.split()) < 16 or len(text.split()) > 55:
            continue
        if len(jargon_re.findall(text)) < 2:
            continue
        wav, _ = decode_audio_bytes(row["audio"])
        dur = len(wav) / SR
        if not (7.5 <= dur <= 18.0):
            continue
        picked.append({
            "id": f"e22_{fid}_{row['segment_id']}",
            "speaker_id": fid,
            "text": text,
            "wav": peak_normalize(wav),
            "duration_s": round(dur, 4),
        })
        last_idx = idx
        if len(picked) >= target_count:
            break
    return picked


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261216)

    print("Collecting LibriSpeech test-clean utterances...", flush=True)
    clean_pool = collect_librispeech("clean", target_count=32, min_s=5.0, max_s=11.5, max_per_speaker=3)
    print(f"  collected {len(clean_pool)} clean utterances ({len({x['speaker_id'] for x in clean_pool})} speakers)", flush=True)

    print("Collecting LibriSpeech test-other utterances...", flush=True)
    other_pool = collect_librispeech("other", target_count=32, min_s=5.0, max_s=11.5, max_per_speaker=3)
    print(f"  collected {len(other_pool)} other utterances ({len({x['speaker_id'] for x in other_pool})} speakers)", flush=True)

    print("Collecting Earnings22 real jargon/accent utterances...", flush=True)
    earnings_pool = collect_earnings22(target_count=6)
    print(f"  collected {len(earnings_pool)} earnings22 utterances", flush=True)

    # Pick distinct speakers for short-form categories first
    def pick_distinct(pool: list[dict], n: int, used_ids: set[str]) -> list[dict]:
        out, spks = [], set()
        for item in pool:
            if item["id"] in used_ids or item["speaker_id"] in spks:
                continue
            out.append(item)
            used_ids.add(item["id"])
            spks.add(item["speaker_id"])
            if len(out) == n:
                break
        return out

    used_clean: set[str] = set()
    used_other: set[str] = set()

    clean_6 = pick_distinct(clean_pool, 6, used_clean)
    overlap_primaries = pick_distinct(clean_pool, 4, used_clean)
    overlap_interferers = pick_distinct(other_pool, 4, used_other)
    noisy_6 = pick_distinct(other_pool, 6, used_other)
    babble_pool = [x["wav"] for x in other_pool[-8:]]

    manifest: list[dict] = []

    def write_clip(clip_id: str, category: str, wav: np.ndarray, ref: str, source: str, extra: dict | None = None):
        fname = f"{clip_id}.wav"
        fpath = OUT_DIR / fname
        sf.write(fpath, wav, SR, subtype="PCM_16")
        rec = {
            "id": clip_id,
            "category": category,
            "file": f"dataset/{fname}",
            "duration_s": round(len(wav) / SR, 4),
            "reference": ref,
            "key_terms": extract_key_terms(ref),
            "source": source,
        }
        if extra:
            rec.update(extra)
        manifest.append(rec)

    # 1. clean_read (6 clips)
    for i, item in enumerate(clean_6):
        write_clip(
            f"clean_{i:02d}",
            "clean_read",
            item["wav"],
            item["text"],
            f"openslr/librispeech_asr:clean/test:{item['id']}",
            {"speaker_id": item["speaker_id"]},
        )

    # 2. noisy_5db (6 clips)
    for i, item in enumerate(noisy_6):
        noisy_wav = add_noisy_5db(item["wav"], babble_pool, rng, snr_db=5.0)
        write_clip(
            f"noisy_{i:02d}",
            "noisy_5db",
            noisy_wav,
            item["text"],
            f"openslr/librispeech_asr:other/test:{item['id']}+pink_babble_reverb_5db",
            {"speaker_id": item["speaker_id"], "snr_db": 5.0},
        )

    # 3. telephone_8k (4 clips — paired with clean_00..03!)
    for i, item in enumerate(clean_6[:4]):
        tel_wav = degrade_telephone_8k(item["wav"])
        write_clip(
            f"tele_{i:02d}",
            "telephone_8k",
            tel_wav,
            item["text"],
            f"paired:clean_{i:02d}+bp300_3400_8khz_ulaw",
            {"paired_clean_id": f"clean_{i:02d}", "speaker_id": item["speaker_id"]},
        )

    # 4. overlap_speech (4 clips)
    for i, (prim, interf) in enumerate(zip(overlap_primaries, overlap_interferers)):
        ov_wav = mix_overlap(prim["wav"], interf["wav"], sir_db=7.0, delay_s=0.8)
        write_clip(
            f"overlap_{i:02d}",
            "overlap_speech",
            ov_wav,
            prim["text"],
            f"openslr/librispeech_asr:clean:{prim['id']}+interferer:other:{interf['id']}@7dB",
            {"speaker_id": prim["speaker_id"], "interferer_id": interf["id"], "sir_db": 7.0},
        )

    # 5. earnings_jargon (6 clips)
    for i, item in enumerate(earnings_pool):
        write_clip(
            f"jargon_{i:02d}",
            "earnings_jargon",
            item["wav"],
            item["text"],
            f"distil-whisper/earnings22:chunked/test:{item['id']}",
            {"speaker_id": item["speaker_id"]},
        )

    # 6. long_form_ts (4 clips, 60-75s each with exact ground-truth segment timestamps)
    rem_clean = [x for x in clean_pool if x["id"] not in used_clean]
    rem_other = [x for x in other_pool if x["id"] not in used_other]
    long_sources = [
        ("long_00", rem_clean[0:9], "clean"),
        ("long_01", rem_clean[9:18], "clean"),
        ("long_02", rem_other[0:9], "other"),
        ("long_03", rem_other[9:18], "other"),
    ]
    for clip_id, segs, subset in long_sources:
        pieces = []
        gt_segments = []
        cursor = 0.0
        lead_sil = 0.5
        pieces.append(np.zeros(int(lead_sil * SR), dtype=np.float32))
        cursor += lead_sil
        full_texts = []
        for idx, s in enumerate(segs):
            w = s["wav"]
            start_s = cursor
            end_s = cursor + len(w) / SR
            gt_segments.append({
                "index": idx,
                "utt_id": s["id"],
                "start_s": round(start_s, 4),
                "end_s": round(end_s, 4),
                "text": s["text"],
            })
            pieces.append(w)
            full_texts.append(s["text"])
            cursor = end_s
            gap_s = float(rng.uniform(0.65, 1.15))
            pieces.append(np.zeros(int(gap_s * SR), dtype=np.float32))
            cursor += gap_s
            if cursor >= 62.0:
                break
        long_wav = peak_normalize(np.concatenate(pieces))
        write_clip(
            clip_id,
            "long_form_ts",
            long_wav,
            " ".join(full_texts),
            f"openslr/librispeech_asr:{subset}/test:concat_{len(gt_segments)}_utts",
            {"segments": gt_segments},
        )

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    total_s = sum(r["duration_s"] for r in manifest)
    by_cat: dict[str, list[float]] = {}
    for r in manifest:
        by_cat.setdefault(r["category"], []).append(r["duration_s"])
    print(f"\nWrote {len(manifest)} clips ({total_s:.1f}s = {total_s/60:.2f} min) to {MANIFEST_PATH}")
    for cat, durs in by_cat.items():
        print(f"  {cat:16s}: {len(durs):2d} clips, {sum(durs):6.1f}s total (min {min(durs):.1f}s, max {max(durs):.1f}s)")
    os._exit(0)


if __name__ == "__main__":
    main()
