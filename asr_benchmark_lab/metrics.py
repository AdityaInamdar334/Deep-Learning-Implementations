"""Standardized ASR evaluation metrics: normalized WER, CER, key-term recall,
hallucination ratio, and segment/word timestamp drift (ms).
"""

from __future__ import annotations

import difflib
import re
from typing import Any

import jiwer

# Common spoken contractions & number words for fair cross-model normalization
_CONTRACTIONS = {
    "can't": "cannot",
    "won't": "will not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "wouldn't": "would not",
    "couldn't": "could not",
    "shouldn't": "should not",
    "i'm": "i am",
    "you're": "you are",
    "we're": "we are",
    "they're": "they are",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "he's": "he is",
    "she's": "she is",
    "i've": "i have",
    "we've": "we have",
    "they've": "they have",
    "you've": "you have",
    "i'll": "i will",
    "we'll": "we will",
    "you'll": "you will",
    "they'll": "they will",
    "i'd": "i would",
    "we'd": "we would",
    "let's": "let us",
}

_UNITS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
    "10": "ten", "11": "eleven", "12": "twelve", "13": "thirteen",
    "14": "fourteen", "15": "fifteen", "16": "sixteen", "17": "seventeen",
    "18": "eighteen", "19": "nineteen",
    "20": "twenty", "30": "thirty", "40": "forty", "50": "fifty",
    "60": "sixty", "70": "seventy", "80": "eighty", "90": "ninety",
}


def _int_to_words(n: int) -> str:
    if str(n) in _UNITS:
        return _UNITS[str(n)]
    if 20 < n < 100:
        tens = (n // 10) * 10
        rem = n % 10
        return f"{_UNITS[str(tens)]} {_UNITS[str(rem)]}"
    return str(n)


def normalize_text(text: str) -> str:
    """Whisper-style English normalization for fair WER/CER across cased/uncased models."""
    s = (text or "").lower()
    # Strip Qwen3-ASR / SenseVoice style metadata tags if any leak through
    s = re.sub(r"<\|[^|]+\|>", " ", s)
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("%", " percent ")
    s = s.replace("$", " dollars ")
    s = s.replace("&", " and ")
    # Expand common contractions
    for k, v in _CONTRACTIONS.items():
        s = re.sub(rf"\b{re.escape(k)}\b", v, s)
    # Hyphens between words -> space
    s = re.sub(r"(?<=[a-z0-9])-(?=[a-z0-9])", " ", s)
    # Normalize small standalone integers (0..99) to spoken words for Earnings22 consistency
    def _num_sub(m: re.Match[str]) -> str:
        val = int(m.group(0))
        return _int_to_words(val) if 0 <= val <= 99 else m.group(0)
    s = re.sub(r"\b\d{1,2}\b", _num_sub, s)
    # Remove punctuation
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    s = re.sub(r"(?<!\w)'|'(?!\w)", " ", s)
    return " ".join(s.split())


def compute_timestamp_drift_ms(
    gt_segments: list[dict[str, Any]],
    pred_words: list[dict[str, Any]] | None,
    pred_segments: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Measure median & p95 absolute onset/offset timestamp drift (ms) on long_form_ts clips.

    Uses word-level timestamps when available; falls back to linearly interpolated
    segment timestamps if only segment-level timestamps were emitted.
    """
    word_spans: list[tuple[str, float, float]] = []
    granularity = "none"

    if pred_words:
        granularity = "word"
        for item in pred_words:
            st = item.get("start")
            en = item.get("end")
            if st is None or en is None:
                continue
            for tok in normalize_text(item.get("word") or item.get("text") or "").split():
                word_spans.append((tok, float(st), float(en)))
    elif pred_segments:
        granularity = "segment"
        for seg in pred_segments:
            st = seg.get("start")
            en = seg.get("end")
            if st is None or en is None:
                continue
            toks = normalize_text(seg.get("text") or "").split()
            if not toks:
                continue
            dur = max(0.0, float(en) - float(st))
            step = dur / len(toks)
            for idx, tok in enumerate(toks):
                word_spans.append((tok, float(st) + idx * step, float(st) + (idx + 1) * step))

    if not word_spans or not gt_segments:
        return {
            "ts_granularity": granularity,
            "ts_matched_segments": 0,
            "ts_total_segments": len(gt_segments),
            "ts_onset_median_ms": None,
            "ts_offset_median_ms": None,
            "ts_drift_median_ms": None,
            "ts_drift_p95_ms": None,
        }

    # Build full GT word list with segment index ownership
    gt_words: list[str] = []
    gt_seg_ranges: list[tuple[int, int, float, float]] = []
    for seg in gt_segments:
        toks = normalize_text(seg["text"]).split()
        i0 = len(gt_words)
        gt_words.extend(toks)
        i1 = len(gt_words)
        if i1 > i0:
            gt_seg_ranges.append((i0, i1, float(seg["start_s"]), float(seg["end_s"])))

    pred_tokens = [w for w, _, _ in word_spans]
    sm = difflib.SequenceMatcher(None, gt_words, pred_tokens, autojunk=False)
    gt_to_pred: dict[int, int] = {}
    for block in sm.get_matching_blocks():
        for k in range(block.size):
            gt_to_pred[block.a + k] = block.b + k

    onset_errs: list[float] = []
    offset_errs: list[float] = []
    matched = 0
    for i0, i1, gt_st, gt_en in gt_seg_ranges:
        idxs = [gt_to_pred[i] for i in range(i0, i1) if i in gt_to_pred]
        if not idxs:
            continue
        matched += 1
        # Use first matched word near segment start & last matched word near segment end
        first_gt = next(i for i in range(i0, i1) if i in gt_to_pred)
        last_gt = next(i for i in range(i1 - 1, i0 - 1, -1) if i in gt_to_pred)
        if first_gt - i0 <= 2:
            onset_errs.append(abs(word_spans[gt_to_pred[first_gt]][1] - gt_st) * 1000.0)
        if (i1 - 1) - last_gt <= 2:
            offset_errs.append(abs(word_spans[gt_to_pred[last_gt]][2] - gt_en) * 1000.0)

    all_errs = sorted(onset_errs + offset_errs)
    if not all_errs:
        return {
            "ts_granularity": granularity,
            "ts_matched_segments": matched,
            "ts_total_segments": len(gt_segments),
            "ts_onset_median_ms": None,
            "ts_offset_median_ms": None,
            "ts_drift_median_ms": None,
            "ts_drift_p95_ms": None,
        }

    def pct(arr: list[float], q: float) -> float:
        s = sorted(arr)
        pos = (len(s) - 1) * q
        lo = int(pos)
        hi = min(len(s) - 1, lo + 1)
        return round(s[lo] + (s[hi] - s[lo]) * (pos - lo), 1)

    return {
        "ts_granularity": granularity,
        "ts_matched_segments": matched,
        "ts_total_segments": len(gt_segments),
        "ts_onset_median_ms": pct(onset_errs, 0.5) if onset_errs else None,
        "ts_offset_median_ms": pct(offset_errs, 0.5) if offset_errs else None,
        "ts_drift_median_ms": pct(all_errs, 0.5),
        "ts_drift_p95_ms": pct(all_errs, 0.95),
    }


def score_prediction(
    row: dict[str, Any],
    pred_text: str,
    pred_words: list[dict[str, Any]] | None = None,
    pred_segments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    ref_norm = normalize_text(row["reference"])
    pred_norm = normalize_text(pred_text)

    if not ref_norm:
        wer = 0.0 if not pred_norm else 1.0
        cer = 0.0 if not pred_norm else 1.0
    elif not pred_norm:
        wer = 1.0
        cer = 1.0
    else:
        wer = float(jiwer.wer(ref_norm, pred_norm))
        cer = float(jiwer.cer(ref_norm, pred_norm))

    key_terms = row.get("key_terms") or []
    pred_word_set = set(pred_norm.split())
    if key_terms:
        hits = 0
        for term in key_terms:
            tn = normalize_text(term)
            if not tn:
                continue
            if " " in tn:
                if tn in pred_norm:
                    hits += 1
            elif tn in pred_word_set:
                hits += 1
        entity_recall = hits / len(key_terms)
    else:
        entity_recall = 1.0

    ref_wc = max(1, len(ref_norm.split()))
    pred_wc = len(pred_norm.split())
    out: dict[str, Any] = {
        "wer": round(wer, 5),
        "cer": round(cer, 5),
        "entity_recall": round(entity_recall, 5),
        "ref_words": ref_wc,
        "pred_words": pred_wc,
        "length_ratio": round(pred_wc / ref_wc, 4),
    }
    if row.get("segments"):
        out.update(compute_timestamp_drift_ms(row["segments"], pred_words, pred_segments))
    return out
