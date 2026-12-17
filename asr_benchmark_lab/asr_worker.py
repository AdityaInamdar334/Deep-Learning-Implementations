#!/usr/bin/env python3
"""Unified GPU ASR benchmark worker supporting 5 distinct Wave-1 backends:
  1. whisper_v3_turbo_pt      : openai/whisper-large-v3-turbo (PyTorch FP16 SDPA)
  2. faster_whisper_v3_turbo  : mobiuslabsgmbh/faster-whisper-large-v3-turbo (CTranslate2 INT8_FLOAT16)
  3. parakeet_tdt_06b_v3      : nvidia/parakeet-tdt-0.6b-v3 (FastConformer-TDT CUDA ONNX via onnx-asr)
  4. moonshine_base           : UsefulSensors/moonshine-base (61.5M Edge RoPE Transformer FP16)
  5. qwen3_asr_17b            : Qwen/Qwen3-ASR-1.7B (1.7B Multimodal Audio-LLM BF16 SDPA)

Supports both --single (cold start) and --batch (warm persistent model) modes,
with 100 ms NVML power/VRAM/temperature sampling per clip.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import pynvml as nv
import soundfile as sf
import torch

SR = 16000


class NVMLSampler:
    """100 ms GPU telemetry sampler (power, energy Joules, VRAM, temp)."""

    def __init__(self, gpu_index: int = 0) -> None:
        nv.nvmlInit()
        self.handle = nv.nvmlDeviceGetHandleByIndex(gpu_index)
        self.gpu_name = nv.nvmlDeviceGetName(self.handle)

    def _read(self, fn: str, *args: Any) -> Any:
        try:
            return getattr(nv, "nvmlDeviceGet" + fn)(self.handle, *args)
        except nv.NVMLError:
            return None

    def measure(self, fn):
        samples: list[tuple[float, Any, Any, Any]] = []
        stop = threading.Event()

        def poll() -> None:
            while True:
                mem = self._read("MemoryInfo")
                samples.append((
                    time.monotonic(),
                    self._read("PowerUsage"),
                    self._read("Temperature", 0),
                    (mem.used / (1024 ** 2)) if mem else None,
                ))
                if stop.wait(0.08):
                    break

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        t = threading.Thread(target=poll, daemon=True)
        t.start()
        t0 = time.perf_counter()
        try:
            result = fn()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        finally:
            elapsed = time.perf_counter() - t0
            stop.set()
            t.join()

        mem_end = self._read("MemoryInfo")
        samples.append((
            time.monotonic(),
            self._read("PowerUsage"),
            self._read("Temperature", 0),
            (mem_end.used / (1024 ** 2)) if mem_end else None,
        ))

        def peak(idx: int):
            vals = [s[idx] for s in samples if s[idx] is not None]
            return round(max(vals), 2) if vals else None

        joules = watts = None
        if len(samples) >= 2 and all(s[1] is not None for s in samples):
            # PowerUsage is in milliwatts -> divide by 2000 for trapezoidal Joules
            joules = sum((b[0] - a[0]) * (a[1] + b[1]) / 2000.0 for a, b in zip(samples, samples[1:]))
            dt = max(1e-6, samples[-1][0] - samples[0][0])
            watts = joules / dt

        torch_peak = (
            round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
            if torch.cuda.is_available()
            else None
        )
        rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2), 1)
        telemetry = {
            "infer_s": round(elapsed, 4),
            "joules": round(joules, 3) if joules is not None else None,
            "watts": round(watts, 2) if watts is not None else None,
            "peak_device_vram_mib": peak(3),
            "peak_torch_vram_mib": torch_peak,
            "peak_temp_c": peak(2),
            "rss_mb": rss_mb,
        }
        return result, telemetry


def load_wav_16k(path: str) -> tuple[np.ndarray, float]:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    assert sr == SR, f"Expected 16 kHz audio, got {sr}"
    return wav, len(wav) / SR


def silence_aware_chunks(wav: np.ndarray, min_s: float = 16.0, max_s: float = 26.0) -> list[tuple[float, float, np.ndarray]]:
    """Split long audio at low-energy silence valleys between min_s and max_s."""
    n = len(wav)
    if n <= int(max_s * SR):
        return [(0.0, n / SR, wav)]
    win = int(0.25 * SR)
    hop = int(0.05 * SR)
    chunks: list[tuple[float, float, np.ndarray]] = []
    pos = 0
    while pos < n:
        rem = n - pos
        if rem <= int(max_s * SR):
            chunks.append((pos / SR, n / SR, wav[pos:n]))
            break
        lo = pos + int(min_s * SR)
        hi = min(n - win, pos + int(max_s * SR))
        best_cut = hi
        best_e = float("inf")
        for idx in range(lo, hi, hop):
            seg = wav[idx : idx + win]
            e = float(np.mean(seg * seg))
            if e < best_e:
                best_e = e
                best_cut = idx + win // 2
        chunks.append((pos / SR, best_cut / SR, wav[pos:best_cut]))
        pos = best_cut
    return chunks


# ---------------------------------------------------------------------------
# Backend wrappers
# ---------------------------------------------------------------------------

class WhisperTurboPTBackend:
    name = "whisper_v3_turbo_pt"
    model_id = "openai/whisper-large-v3-turbo"
    is_english_only = False

    def __init__(self) -> None:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_id,
            dtype=torch.float16,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        ).to("cuda")
        self.model.eval()
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model,
            tokenizer=self.processor.tokenizer,
            feature_extractor=self.processor.feature_extractor,
            dtype=torch.float16,
            device="cuda:0",
        )

    def transcribe(self, wav_path: str) -> dict[str, Any]:
        wav, dur = load_wav_16k(wav_path)
        kwargs: dict[str, Any] = {"return_timestamps": True}
        if not self.is_english_only:
            kwargs["generate_kwargs"] = {"language": "english", "task": "transcribe"}
        if dur > 29.0:
            kwargs["chunk_length_s"] = 30
            kwargs["stride_length_s"] = (4, 2)
            kwargs["batch_size"] = 1
        with torch.inference_mode():
            out = self.pipe({"array": wav, "sampling_rate": SR}, **kwargs)
        segments = []
        for ch in out.get("chunks") or []:
            ts = ch.get("timestamp") or (None, None)
            st = float(ts[0]) if ts[0] is not None else None
            en = float(ts[1]) if ts[1] is not None else dur
            segments.append({"text": (ch.get("text") or "").strip(), "start": st, "end": en})
        return {
            "text": (out.get("text") or "").strip(),
            "words": None,
            "segments": segments or None,
        }


class FasterWhisperTurboBackend:
    name = "faster_whisper_v3_turbo"
    model_id = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"

    def __init__(self) -> None:
        from faster_whisper import WhisperModel

        self.model = WhisperModel(
            self.model_id,
            device="cuda",
            compute_type="int8_float16",
        )

    def transcribe(self, wav_path: str) -> dict[str, Any]:
        wav, _dur = load_wav_16k(wav_path)
        seg_iter, _info = self.model.transcribe(
            wav,
            language="en",
            beam_size=1,
            word_timestamps=True,
            vad_filter=False,
            condition_on_previous_text=True,
        )
        texts = []
        segments = []
        words = []
        for seg in seg_iter:
            t = seg.text.strip()
            if t:
                texts.append(t)
            segments.append({"text": t, "start": round(float(seg.start), 4), "end": round(float(seg.end), 4)})
            if seg.words:
                for w in seg.words:
                    words.append({
                        "word": w.word.strip(),
                        "start": round(float(w.start), 4),
                        "end": round(float(w.end), 4),
                    })
        return {
            "text": " ".join(texts).strip(),
            "words": words or None,
            "segments": segments or None,
        }


class ParakeetTDTBackend:
    name = "parakeet_tdt_06b_v3"
    model_id = "nemo-parakeet-tdt-0.6b-v3"
    hf_repo = "istupakov/parakeet-tdt-0.6b-v3-onnx"
    local_subdir = "models/parakeet-tdt-0.6b-v3"
    allow_patterns = [
        "config.json",
        "vocab.txt",
        "nemo128.onnx",
        "encoder-model.onnx",
        "encoder-model.onnx.data",
        "decoder_joint-model.onnx",
        "model.onnx",
        "model.onnx.data",
    ]

    def __init__(self) -> None:
        import onnx_asr
        import onnxruntime as ort
        from huggingface_hub import snapshot_download

        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError(f"CUDAExecutionProvider unavailable: {ort.get_available_providers()}")
        # Materialize HF cache snapshot as same-dir hardlinks so ORT >=1.24 accepts
        # external .onnx.data weights despite HF Hub 2.7's sharded blobs/XX/ dirs.
        local_dir = Path(self.local_subdir)
        if not ((local_dir / "encoder-model.onnx").exists() or (local_dir / "model.onnx").exists()):
            snap = Path(snapshot_download(self.hf_repo, allow_patterns=self.allow_patterns))
            local_dir.mkdir(parents=True, exist_ok=True)
            for src in snap.iterdir():
                dst = local_dir / src.name
                if src.is_file() and not dst.exists():
                    real = src.resolve()
                    try:
                        os.link(real, dst)
                    except OSError:
                        import shutil
                        shutil.copy2(real, dst)
        self.model = onnx_asr.load_model(
            self.model_id,
            path=str(local_dir),
            providers=["CUDAExecutionProvider"],
        ).with_timestamps()
        # Verify CUDA EP is actually bound on the encoder session
        inner = getattr(self.model, "asr", self.model)
        sessions = []
        for attr in ("_encoder", "_decoder_joint", "_model"):
            s = getattr(inner, attr, None)
            if s is not None and hasattr(s, "get_providers"):
                sessions.append((attr, s.get_providers()))
        if sessions and not any("CUDAExecutionProvider" in p for _, p in sessions):
            raise RuntimeError(f"{self.name} fell back off CUDA: {sessions}")

    def _transcribe_chunk(self, wav: np.ndarray, offset_s: float) -> tuple[str, list[dict[str, Any]]]:
        dur = len(wav) / SR
        res = self.model.recognize(wav, sample_rate=SR)
        text = (getattr(res, "text", "") or "").strip()
        tokens = list(getattr(res, "tokens", None) or [])
        ts = list(getattr(res, "timestamps", None) or [])

        # Reconstruct word-level timestamps from SentencePiece subword tokens + start times
        words: list[dict[str, Any]] = []
        if tokens and ts and len(tokens) == len(ts):
            cur_word = ""
            cur_start: float | None = None
            last_t: float | None = None
            for tok, tval in zip(tokens, ts):
                t_sec = float(tval)
                starts_new = tok.startswith(" ") or tok.startswith("\u2581")
                piece = tok.lstrip(" \u2581")
                if not piece:
                    continue
                if starts_new and cur_word:
                    words.append({
                        "word": cur_word,
                        "start": round(offset_s + (cur_start if cur_start is not None else t_sec), 4),
                        "end": round(offset_s + max(t_sec, (last_t or t_sec) + 0.04), 4),
                    })
                    cur_word = piece
                    cur_start = t_sec
                else:
                    if not cur_word:
                        cur_start = t_sec
                    cur_word += piece
                last_t = t_sec
            if cur_word and cur_start is not None:
                words.append({
                    "word": cur_word,
                    "start": round(offset_s + cur_start, 4),
                    "end": round(offset_s + min(dur, max((last_t or cur_start) + 0.08, cur_start + 0.08)), 4),
                })
        return text, words

    def transcribe(self, wav_path: str) -> dict[str, Any]:
        wav, dur = load_wav_16k(wav_path)
        if dur <= 30.0:
            text, words = self._transcribe_chunk(wav, 0.0)
            return {"text": text, "words": words or None, "segments": None}
        chunks = silence_aware_chunks(wav, min_s=18.0, max_s=28.0)
        texts: list[str] = []
        all_words: list[dict[str, Any]] = []
        for st, _en, cwav in chunks:
            t, w = self._transcribe_chunk(cwav, st)
            if t:
                texts.append(t)
            all_words.extend(w)
        return {
            "text": " ".join(texts).strip(),
            "words": all_words or None,
            "segments": None,
        }


class MoonshineBaseBackend:
    name = "moonshine_base"
    model_id = "UsefulSensors/moonshine-base"

    def __init__(self) -> None:
        from transformers import AutoProcessor, MoonshineForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = MoonshineForConditionalGeneration.from_pretrained(
            self.model_id,
            dtype=torch.float16,
            low_cpu_mem_usage=True,
        ).to("cuda")
        self.model.eval()

    def _run_chunk(self, chunk: np.ndarray) -> str:
        dur = len(chunk) / SR
        inputs = self.processor(chunk, sampling_rate=SR, return_tensors="pt")
        inputs = {k: v.to("cuda", dtype=torch.float16 if v.is_floating_point() else v.dtype) for k, v in inputs.items()}
        max_tok = max(32, min(448, int(dur * 6.5) + 32))
        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, max_new_tokens=max_tok, do_sample=False)
        return self.processor.decode(out_ids[0], skip_special_tokens=True).strip()

    def transcribe(self, wav_path: str) -> dict[str, Any]:
        wav, _dur = load_wav_16k(wav_path)
        chunks = silence_aware_chunks(wav, min_s=16.0, max_s=26.0)
        texts = []
        segments = []
        for st, en, cwav in chunks:
            t = self._run_chunk(cwav)
            if t:
                texts.append(t)
            segments.append({"text": t, "start": round(st, 4), "end": round(en, 4)})
        return {
            "text": " ".join(texts).strip(),
            "words": None,
            "segments": segments if len(chunks) > 1 else None,
        }


class Qwen3ASRBackend:
    name = "qwen3_asr_17b"
    model_id = "Qwen/Qwen3-ASR-1.7B"

    @staticmethod
    def _remap_key(k: str) -> str:
        if k.startswith("thinker.audio_tower.proj1."):
            return k.replace("thinker.audio_tower.proj1.", "model.multi_modal_projector.linear_1.", 1)
        if k.startswith("thinker.audio_tower.proj2."):
            return k.replace("thinker.audio_tower.proj2.", "model.multi_modal_projector.linear_2.", 1)
        if k.startswith("thinker.audio_tower."):
            return k.replace("thinker.audio_tower.", "model.audio_tower.", 1)
        if k.startswith("thinker.model."):
            return k.replace("thinker.model.", "model.language_model.", 1)
        if k == "thinker.lm_head.weight":
            return "lm_head.weight"
        return k

    def __init__(self) -> None:
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        from transformers import AutoProcessor, Qwen3ASRConfig, Qwen3ASRForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        cfg_path = Path(hf_hub_download(self.model_id, "config.json"))
        snap = cfg_path.parent
        raw_cfg = json.loads(cfg_path.read_text())
        tc = raw_cfg["thinker_config"]
        ac = dict(tc["audio_config"])
        ac["model_type"] = "qwen3_asr_encoder"
        txc = dict(tc["text_config"])
        txc["model_type"] = "qwen3"
        cfg = Qwen3ASRConfig(
            audio_config=ac,
            text_config=txc,
            audio_token_id=tc.get("audio_token_id", 151676),
        )
        cfg._attn_implementation = "sdpa"
        # Ensure safetensors shards exist in cache
        idx_path = snap / "model.safetensors.index.json"
        if idx_path.exists():
            shards = sorted(set(json.loads(idx_path.read_text())["weight_map"].values()))
            shard_paths = [Path(hf_hub_download(self.model_id, s)) for s in shards]
        else:
            shard_paths = [Path(hf_hub_download(self.model_id, "model.safetensors"))]

        state_dict: dict[str, torch.Tensor] = {}
        for sp in shard_paths:
            with safe_open(sp, framework="pt", device="cpu") as f:
                for k in f.keys():
                    state_dict[self._remap_key(k)] = f.get_tensor(k).to(torch.bfloat16)

        self.model = Qwen3ASRForConditionalGeneration(cfg).to(dtype=torch.bfloat16)
        missing, unexpected = self.model.load_state_dict(state_dict, strict=True)
        assert not missing and not unexpected, f"Load mismatch: {missing} / {unexpected}"
        self.model = self.model.to("cuda")
        self.model.eval()
        self.chunk_len = int(cfg.audio_config.n_window) * 2

    @staticmethod
    def _clean_qwen_output(raw: str) -> str:
        # Qwen3-ASR emits e.g. "language English<asr_text>Actual transcript..."
        if "<asr_text>" in raw:
            return raw.split("<asr_text>", 1)[1].strip()
        s = re.sub(r"^\s*language\s+[A-Za-z]+\s*", "", raw, flags=re.I)
        return s.strip()

    def _run_chunk(self, chunk: np.ndarray) -> str:
        dur = len(chunk) / SR
        messages = [{"role": "user", "content": [{"type": "audio", "audio": chunk}]}]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        # transformers 5.27 Qwen3ASREncoder requires padded_feature_length % (n_window*2) == 0
        if "input_features" in inputs and "input_features_mask" in inputs:
            cur_len = inputs["input_features"].shape[-1]
            rem = (self.chunk_len - (cur_len % self.chunk_len)) % self.chunk_len
            if rem:
                inputs["input_features"] = torch.nn.functional.pad(inputs["input_features"], (0, rem), value=0.0)
                inputs["input_features_mask"] = torch.nn.functional.pad(inputs["input_features_mask"], (0, rem), value=0)
        inputs = {
            k: v.to("cuda", dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
        }
        prompt_len = inputs["input_ids"].shape[1]
        max_tok = max(64, min(1024, int(dur * 7.0) + 64))
        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, max_new_tokens=max_tok, do_sample=False)
        gen = self.processor.batch_decode(out_ids[:, prompt_len:], skip_special_tokens=True)[0]
        return self._clean_qwen_output(gen)

    def transcribe(self, wav_path: str) -> dict[str, Any]:
        wav, dur = load_wav_16k(wav_path)
        # Keep peak VRAM safely under 6 GB by chunking >35s clips at silence valleys
        if dur <= 35.0:
            txt = self._run_chunk(wav)
            return {"text": txt, "words": None, "segments": None}
        chunks = silence_aware_chunks(wav, min_s=18.0, max_s=28.0)
        texts = []
        segments = []
        for st, en, cwav in chunks:
            t = self._run_chunk(cwav)
            if t:
                texts.append(t)
            segments.append({"text": t, "start": round(st, 4), "end": round(en, 4)})
        return {
            "text": " ".join(texts).strip(),
            "words": None,
            "segments": segments,
        }


class WhisperLargeV3PTBackend(WhisperTurboPTBackend):
    name = "whisper_large_v3_pt"
    model_id = "openai/whisper-large-v3"


class DistilWhisperV35Backend(WhisperTurboPTBackend):
    name = "distil_whisper_v3_5"
    model_id = "distil-whisper/distil-large-v3.5"


class Qwen3ASR06BBackend(Qwen3ASRBackend):
    name = "qwen3_asr_06b"
    model_id = "Qwen/Qwen3-ASR-0.6B"


class Canary1Bv2Backend:
    name = "canary_1b_v2"
    model_id = "nemo-canary-1b-v2"

    def __init__(self) -> None:
        import onnx_asr
        import onnxruntime as ort
        from huggingface_hub import snapshot_download

        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError(f"CUDAExecutionProvider unavailable: {ort.get_available_providers()}")
        local_dir = Path("models/canary-1b-v2")
        if not (local_dir / "encoder-model.onnx").exists():
            snap = Path(
                snapshot_download(
                    "istupakov/canary-1b-v2-onnx",
                    allow_patterns=[
                        "config.json",
                        "vocab.txt",
                        "encoder-model.onnx",
                        "encoder-model.onnx.data",
                        "decoder-model.onnx",
                        "nemo128.onnx",
                    ],
                )
            )
            local_dir.mkdir(parents=True, exist_ok=True)
            for src in snap.iterdir():
                dst = local_dir / src.name
                if src.is_file() and not dst.exists():
                    real = src.resolve()
                    try:
                        os.link(real, dst)
                    except OSError:
                        import shutil
                        shutil.copy2(real, dst)
        self.model = onnx_asr.load_model(
            self.model_id,
            path=str(local_dir),
            providers=["CUDAExecutionProvider"],
        )
        inner = getattr(self.model, "asr", self.model)
        sessions = []
        for attr in ("_encoder", "_decoder"):
            s = getattr(inner, attr, None)
            if s is not None and hasattr(s, "get_providers"):
                sessions.append((attr, s.get_providers()))
        if sessions and not any("CUDAExecutionProvider" in p for _, p in sessions):
            raise RuntimeError(f"Canary fell back off CUDA: {sessions}")

    def transcribe(self, wav_path: str) -> dict[str, Any]:
        wav, dur = load_wav_16k(wav_path)
        if dur <= 30.0:
            res = self.model.recognize(wav, sample_rate=SR, language="en")
            txt = (res if isinstance(res, str) else getattr(res, "text", "") or "").strip()
            return {"text": txt, "words": None, "segments": None}
        chunks = silence_aware_chunks(wav, min_s=18.0, max_s=28.0)
        texts: list[str] = []
        segments: list[dict[str, Any]] = []
        for st, en, cwav in chunks:
            res = self.model.recognize(cwav, sample_rate=SR, language="en")
            t = (res if isinstance(res, str) else getattr(res, "text", "") or "").strip()
            if t:
                texts.append(t)
            segments.append({"text": t, "start": round(st, 4), "end": round(en, 4)})
        return {"text": " ".join(texts).strip(), "words": None, "segments": segments}


class Wav2Vec2LargeCTCBackend:
    name = "wav2vec2_large_960h"
    model_id = "facebook/wav2vec2-large-960h-lv60-self"

    def __init__(self) -> None:
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        self.processor = Wav2Vec2Processor.from_pretrained(self.model_id)
        self.model = Wav2Vec2ForCTC.from_pretrained(
            self.model_id,
            dtype=torch.float16,
            low_cpu_mem_usage=True,
        ).to("cuda")
        self.model.eval()
        self.blank_id = self.processor.tokenizer.pad_token_id
        self.delim_id = self.processor.tokenizer.word_delimiter_token_id

    def _run_chunk(self, wav: np.ndarray, offset_s: float) -> tuple[str, list[dict[str, Any]]]:
        dur = len(wav) / SR
        inputs = self.processor(wav, sampling_rate=SR, return_tensors="pt", padding=False)
        inp = inputs.input_values.to("cuda", dtype=torch.float16)
        with torch.inference_mode():
            logits = self.model(inp).logits[0]
        pred_ids = torch.argmax(logits, dim=-1).cpu().tolist()
        text = self.processor.decode(pred_ids, skip_special_tokens=True).strip()

        # Frame-level CTC greedy alignment -> word-level timestamps
        n_frames = max(1, len(pred_ids))
        sec_per_frame = dur / n_frames
        words: list[dict[str, Any]] = []
        cur_chars: list[str] = []
        w_start: float | None = None
        w_end: float | None = None
        prev_id = -1
        vocab = self.processor.tokenizer.convert_ids_to_tokens
        for f_idx, tid in enumerate(pred_ids):
            if tid == prev_id:
                if tid != self.blank_id and tid != self.delim_id and cur_chars:
                    w_end = (f_idx + 1) * sec_per_frame
                continue
            prev_id = tid
            if tid == self.blank_id:
                continue
            if tid == self.delim_id:
                if cur_chars and w_start is not None:
                    words.append({
                        "word": "".join(cur_chars),
                        "start": round(offset_s + w_start, 4),
                        "end": round(offset_s + (w_end if w_end is not None else f_idx * sec_per_frame), 4),
                    })
                    cur_chars = []
                    w_start = w_end = None
                continue
            tok = vocab(tid)
            if tok and not tok.startswith("<"):
                if not cur_chars:
                    w_start = f_idx * sec_per_frame
                cur_chars.append(tok)
                w_end = (f_idx + 1) * sec_per_frame
        if cur_chars and w_start is not None:
            words.append({
                "word": "".join(cur_chars),
                "start": round(offset_s + w_start, 4),
                "end": round(offset_s + (w_end if w_end is not None else dur), 4),
            })
        return text, words

    def transcribe(self, wav_path: str) -> dict[str, Any]:
        wav, dur = load_wav_16k(wav_path)
        if dur <= 30.0:
            text, words = self._run_chunk(wav, 0.0)
            return {"text": text, "words": words or None, "segments": None}
        chunks = silence_aware_chunks(wav, min_s=18.0, max_s=28.0)
        texts: list[str] = []
        all_words: list[dict[str, Any]] = []
        for st, _en, cwav in chunks:
            t, w = self._run_chunk(cwav, st)
            if t:
                texts.append(t)
            all_words.extend(w)
        return {"text": " ".join(texts).strip(), "words": all_words or None, "segments": None}


class ParakeetCTC06BBackend(ParakeetTDTBackend):
    name = "parakeet_ctc_06b"
    model_id = "nemo-parakeet-ctc-0.6b"
    hf_repo = "istupakov/parakeet-ctc-0.6b-onnx"
    local_subdir = "models/parakeet-ctc-0.6b"


class ParakeetRNNT06BBackend(ParakeetTDTBackend):
    name = "parakeet_rnnt_06b"
    model_id = "nemo-parakeet-rnnt-0.6b"
    hf_repo = "istupakov/parakeet-rnnt-0.6b-onnx"
    local_subdir = "models/parakeet-rnnt-0.6b"


class ParakeetTDT06Bv2Backend(ParakeetTDTBackend):
    name = "parakeet_tdt_06b_v2"
    model_id = "nemo-parakeet-tdt-0.6b-v2"
    hf_repo = "istupakov/parakeet-tdt-0.6b-v2-onnx"
    local_subdir = "models/parakeet-tdt-0.6b-v2"


class MoonshineTinyBackend(MoonshineBaseBackend):
    name = "moonshine_tiny"
    model_id = "UsefulSensors/moonshine-tiny"


class GraniteSpeech2BBackend:
    name = "granite_speech_33_2b"
    model_id = "ibm-granite/granite-speech-3.3-2b"

    def __init__(self) -> None:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, BitsAndBytesConfig

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["lm_head", "audio_encoder", "encoder", "projector"],
        )
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_id,
            quantization_config=bnb_cfg,
            dtype=torch.bfloat16,
            device_map={"": 0},
        )
        self.model.eval()
        chat = [{"role": "user", "content": "<|audio|>can you transcribe the speech into a written format?"}]
        self.prompt = self.processor.tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True
        )

    def _run_chunk(self, chunk: np.ndarray) -> str:
        dur = len(chunk) / SR
        wav_t = torch.from_numpy(chunk).unsqueeze(0)
        inputs = self.processor(self.prompt, wav_t, device="cuda", return_tensors="pt")
        inputs = {
            k: v.to("cuda", dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
        }
        prompt_len = inputs["input_ids"].shape[1]
        # Voxtral Realtime emits 12.5 Hz frame-synchronous streaming tokens (~12.5 tok/s)
        max_tok = max(128, min(1024, int(dur * 15.0) + 128))
        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, max_new_tokens=max_tok, do_sample=False, num_beams=1)
        return self.processor.tokenizer.decode(out_ids[0, prompt_len:], skip_special_tokens=True).strip()

    def transcribe(self, wav_path: str) -> dict[str, Any]:
        wav, dur = load_wav_16k(wav_path)
        if dur <= 35.0:
            return {"text": self._run_chunk(wav), "words": None, "segments": None}
        chunks = silence_aware_chunks(wav, min_s=18.0, max_s=28.0)
        texts: list[str] = []
        segments: list[dict[str, Any]] = []
        for st, en, cwav in chunks:
            t = self._run_chunk(cwav)
            if t:
                texts.append(t)
            segments.append({"text": t, "start": round(st, 4), "end": round(en, 4)})
        return {"text": " ".join(texts).strip(), "words": None, "segments": segments}


class FasterWhisperTurboVADBackend(FasterWhisperTurboBackend):
    """Controlled deterministic production ablation: Silero VAD + temperature=0.0."""
    name = "faster_whisper_v3_turbo_vad"
    model_id = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"

    def transcribe(self, wav_path: str) -> dict[str, Any]:
        wav, _dur = load_wav_16k(wav_path)
        seg_iter, _info = self.model.transcribe(
            wav,
            language="en",
            beam_size=1,
            temperature=0.0,
            word_timestamps=True,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        texts = []
        segments = []
        words = []
        for seg in seg_iter:
            t = seg.text.strip()
            if t:
                texts.append(t)
            segments.append({"text": t, "start": round(float(seg.start), 4), "end": round(float(seg.end), 4)})
            if seg.words:
                for w in seg.words:
                    words.append({
                        "word": w.word.strip(),
                        "start": round(float(w.start), 4),
                        "end": round(float(w.end), 4),
                    })
        return {
            "text": " ".join(texts).strip(),
            "words": words or None,
            "segments": segments or None,
        }


class WhisperMediumPTBackend(WhisperTurboPTBackend):
    name = "whisper_medium_pt"
    model_id = "openai/whisper-medium"


class HubertLargeCTCBackend(Wav2Vec2LargeCTCBackend):
    name = "hubert_large_960h"
    model_id = "facebook/hubert-large-ls960-ft"

    def __init__(self) -> None:
        from transformers import AutoProcessor, HubertForCTC

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = HubertForCTC.from_pretrained(
            self.model_id,
            dtype=torch.float16,
            low_cpu_mem_usage=True,
        ).to("cuda")
        self.model.eval()
        self.blank_id = self.processor.tokenizer.pad_token_id
        self.delim_id = self.processor.tokenizer.word_delimiter_token_id


class Wav2Vec2ConformerRoPECTCBackend(Wav2Vec2LargeCTCBackend):
    name = "wav2vec2_conformer_rope"
    model_id = "facebook/wav2vec2-conformer-rope-large-960h-ft"

    def __init__(self) -> None:
        from transformers import AutoProcessor, Wav2Vec2ConformerForCTC

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = Wav2Vec2ConformerForCTC.from_pretrained(
            self.model_id,
            dtype=torch.float16,
            low_cpu_mem_usage=True,
        ).to("cuda")
        self.model.eval()
        self.blank_id = self.processor.tokenizer.pad_token_id
        self.delim_id = self.processor.tokenizer.word_delimiter_token_id


class VoxtralMini3BBackend:
    name = "voxtral_mini_3b"
    model_id = "mistralai/Voxtral-Mini-3B-2507"

    def __init__(self) -> None:
        from transformers import AutoProcessor, BitsAndBytesConfig, VoxtralForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        self.model = VoxtralForConditionalGeneration.from_pretrained(
            self.model_id,
            quantization_config=bnb_cfg,
            dtype=torch.bfloat16,
            device_map={"": 0},
        )
        self.model.eval()

    def _run_wav_file(self, wav_file: str, dur: float) -> str:
        inputs = self.processor.apply_transcription_request(
            language="en",
            audio=wav_file,
            format="wav",
            model_id=self.model_id,
        )
        inputs = inputs.to("cuda", dtype=torch.bfloat16)
        prompt_len = inputs["input_ids"].shape[1]
        # Voxtral Realtime emits 12.5 Hz frame-synchronous streaming tokens (~12.5 tok/s)
        max_tok = max(128, min(1024, int(dur * 15.0) + 128))
        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, max_new_tokens=max_tok, do_sample=False)
        return self.processor.batch_decode(out_ids[:, prompt_len:], skip_special_tokens=True)[0].strip()

    def transcribe(self, wav_path: str) -> dict[str, Any]:
        import tempfile
        wav, dur = load_wav_16k(wav_path)
        if dur <= 35.0:
            return {"text": self._run_wav_file(wav_path, dur), "words": None, "segments": None}
        chunks = silence_aware_chunks(wav, min_s=18.0, max_s=28.0)
        texts: list[str] = []
        segments: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory() as tmp:
            for idx, (st, en, cwav) in enumerate(chunks):
                cpath = str(Path(tmp) / f"c{idx}.wav")
                sf.write(cpath, cwav, SR, subtype="PCM_16")
                t = self._run_wav_file(cpath, en - st)
                if t:
                    texts.append(t)
                segments.append({"text": t, "start": round(st, 4), "end": round(en, 4)})
        return {"text": " ".join(texts).strip(), "words": None, "segments": segments}


class FasterWhisperLargeV3VADBackend(FasterWhisperTurboVADBackend):
    name = "faster_whisper_large_v3_vad"
    model_id = "Systran/faster-whisper-large-v3"


class DistilWhisperMediumEnBackend(WhisperTurboPTBackend):
    name = "distil_whisper_medium_en"
    model_id = "distil-whisper/distil-medium.en"
    is_english_only = True


class WhisperSmallPTBackend(WhisperTurboPTBackend):
    name = "whisper_small_pt"
    model_id = "openai/whisper-small"


class WhisperBasePTBackend(WhisperTurboPTBackend):
    name = "whisper_base_pt"
    model_id = "openai/whisper-base"


class SeamlessM4Tv2LargeBackend:
    name = "seamless_m4t_v2_large"
    model_id = "facebook/seamless-m4t-v2-large"

    def __init__(self) -> None:
        from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToText

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = SeamlessM4Tv2ForSpeechToText.from_pretrained(
            self.model_id,
            dtype=torch.float16,
            low_cpu_mem_usage=True,
        ).to("cuda")
        self.model.eval()

    def _run_chunk(self, chunk: np.ndarray) -> str:
        dur = len(chunk) / SR
        inputs = self.processor(audio=chunk, sampling_rate=SR, return_tensors="pt")
        inputs = {
            k: v.to("cuda", dtype=torch.float16 if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
        }
        max_tok = max(64, min(512, int(dur * 7.0) + 64))
        with torch.inference_mode():
            out_ids = self.model.generate(
                **inputs,
                tgt_lang="eng",
                num_beams=1,
                do_sample=False,
                max_new_tokens=max_tok,
            )
        return self.processor.decode(out_ids[0], skip_special_tokens=True).strip()

    def transcribe(self, wav_path: str) -> dict[str, Any]:
        wav, dur = load_wav_16k(wav_path)
        if dur <= 30.0:
            return {"text": self._run_chunk(wav), "words": None, "segments": None}
        chunks = silence_aware_chunks(wav, min_s=18.0, max_s=28.0)
        texts: list[str] = []
        segments: list[dict[str, Any]] = []
        for st, en, cwav in chunks:
            t = self._run_chunk(cwav)
            if t:
                texts.append(t)
            segments.append({"text": t, "start": round(st, 4), "end": round(en, 4)})
        return {"text": " ".join(texts).strip(), "words": None, "segments": segments}


class WhisperTinyPTBackend(WhisperTurboPTBackend):
    name = "whisper_tiny_pt"
    model_id = "openai/whisper-tiny"


class Wav2Vec2BaseCTCBackend(Wav2Vec2LargeCTCBackend):
    name = "wav2vec2_base_960h"
    model_id = "facebook/wav2vec2-base-960h"


class MMS1BAllCTCBackend(Wav2Vec2LargeCTCBackend):
    name = "mms_1b_all"
    model_id = "facebook/mms-1b-all"

    def __init__(self) -> None:
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        self.processor = AutoProcessor.from_pretrained(self.model_id, target_lang="eng")
        self.model = Wav2Vec2ForCTC.from_pretrained(
            self.model_id,
            target_lang="eng",
            ignore_mismatched_sizes=True,
            dtype=torch.float16,
            low_cpu_mem_usage=True,
        ).to("cuda")
        self.model.eval()
        self.blank_id = self.processor.tokenizer.pad_token_id
        self.delim_id = self.processor.tokenizer.word_delimiter_token_id


class FunASRNanoBackend:
    name = "fun_asr_nano_2512"
    model_id = "FunAudioLLM/Fun-ASR-Nano-2512-hf"

    def __init__(self) -> None:
        from transformers import AutoProcessor, FunAsrNanoForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = FunAsrNanoForConditionalGeneration.from_pretrained(
            self.model_id,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        ).to("cuda")
        self.model.eval()

    def _run_chunk(self, chunk: np.ndarray) -> str:
        dur = len(chunk) / SR
        messages = [{"role": "user", "content": [{"type": "audio", "audio": chunk}]}]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = {
            k: v.to("cuda", dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
        }
        prompt_len = inputs["input_ids"].shape[1]
        # Voxtral Realtime emits 12.5 Hz frame-synchronous streaming tokens (~12.5 tok/s)
        max_tok = max(128, min(1024, int(dur * 15.0) + 128))
        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, max_new_tokens=max_tok, do_sample=False)
        return self.processor.batch_decode(out_ids[:, prompt_len:], skip_special_tokens=True)[0].strip()

    def transcribe(self, wav_path: str) -> dict[str, Any]:
        wav, dur = load_wav_16k(wav_path)
        if dur <= 35.0:
            return {"text": self._run_chunk(wav), "words": None, "segments": None}
        chunks = silence_aware_chunks(wav, min_s=18.0, max_s=28.0)
        texts: list[str] = []
        segments: list[dict[str, Any]] = []
        for st, en, cwav in chunks:
            t = self._run_chunk(cwav)
            if t:
                texts.append(t)
            segments.append({"text": t, "start": round(st, 4), "end": round(en, 4)})
        return {"text": " ".join(texts).strip(), "words": None, "segments": segments}


class VoxtralMini4BRealtimeBackend:
    name = "voxtral_mini_4b_rt"
    model_id = "mistralai/Voxtral-Mini-4B-Realtime-2602"

    def __init__(self) -> None:
        from transformers import AutoProcessor, BitsAndBytesConfig, VoxtralRealtimeForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        self.model = VoxtralRealtimeForConditionalGeneration.from_pretrained(
            self.model_id,
            quantization_config=bnb_cfg,
            dtype=torch.bfloat16,
            device_map={"": 0},
        )
        self.model.eval()

    def _run_chunk(self, chunk: np.ndarray) -> str:
        dur = len(chunk) / SR
        inputs = self.processor(audio=chunk, return_tensors="pt")
        inputs = {
            k: v.to("cuda", dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
        }
        # Voxtral Realtime emits 12.5 Hz frame-synchronous streaming tokens (~12.5 tok/s)
        max_tok = max(128, min(1024, int(dur * 15.0) + 128))
        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, max_new_tokens=max_tok, do_sample=False)
        prompt_len = inputs["input_ids"].shape[1] if "input_ids" in inputs else 0
        gen_ids = out_ids[:, prompt_len:] if out_ids.shape[1] > prompt_len else out_ids
        return self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()

    def transcribe(self, wav_path: str) -> dict[str, Any]:
        wav, dur = load_wav_16k(wav_path)
        if dur <= 35.0:
            return {"text": self._run_chunk(wav), "words": None, "segments": None}
        chunks = silence_aware_chunks(wav, min_s=18.0, max_s=28.0)
        texts: list[str] = []
        segments: list[dict[str, Any]] = []
        for st, en, cwav in chunks:
            t = self._run_chunk(cwav)
            if t:
                texts.append(t)
            segments.append({"text": t, "start": round(st, 4), "end": round(en, 4)})
        return {"text": " ".join(texts).strip(), "words": None, "segments": segments}


BACKENDS = {
    "whisper_v3_turbo_pt": WhisperTurboPTBackend,
    "faster_whisper_v3_turbo": FasterWhisperTurboBackend,
    "faster_whisper_v3_turbo_vad": FasterWhisperTurboVADBackend,
    "faster_whisper_large_v3_vad": FasterWhisperLargeV3VADBackend,
    "parakeet_tdt_06b_v3": ParakeetTDTBackend,
    "moonshine_base": MoonshineBaseBackend,
    "qwen3_asr_17b": Qwen3ASRBackend,
    "whisper_large_v3_pt": WhisperLargeV3PTBackend,
    "whisper_medium_pt": WhisperMediumPTBackend,
    "whisper_small_pt": WhisperSmallPTBackend,
    "whisper_base_pt": WhisperBasePTBackend,
    "whisper_tiny_pt": WhisperTinyPTBackend,
    "distil_whisper_v3_5": DistilWhisperV35Backend,
    "distil_whisper_medium_en": DistilWhisperMediumEnBackend,
    "qwen3_asr_06b": Qwen3ASR06BBackend,
    "canary_1b_v2": Canary1Bv2Backend,
    "wav2vec2_large_960h": Wav2Vec2LargeCTCBackend,
    "wav2vec2_base_960h": Wav2Vec2BaseCTCBackend,
    "mms_1b_all": MMS1BAllCTCBackend,
    "hubert_large_960h": HubertLargeCTCBackend,
    "wav2vec2_conformer_rope": Wav2Vec2ConformerRoPECTCBackend,
    "parakeet_ctc_06b": ParakeetCTC06BBackend,
    "parakeet_rnnt_06b": ParakeetRNNT06BBackend,
    "parakeet_tdt_06b_v2": ParakeetTDT06Bv2Backend,
    "moonshine_tiny": MoonshineTinyBackend,
    "granite_speech_33_2b": GraniteSpeech2BBackend,
    "voxtral_mini_3b": VoxtralMini3BBackend,
    "voxtral_mini_4b_rt": VoxtralMini4BRealtimeBackend,
    "fun_asr_nano_2512": FunASRNanoBackend,
    "seamless_m4t_v2_large": SeamlessM4Tv2LargeBackend,
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", required=True, choices=list(BACKENDS))
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--single", type=str, help="Single WAV path (cold mode)")
    p.add_argument("--batch-manifest", type=str, help="JSON list of {id, file, repeat} jobs (warm mode)")
    p.add_argument("--out", required=True, type=str, help="Output JSON (single) or JSONL (batch)")
    args = p.parse_args()

    sampler = NVMLSampler(args.gpu)

    t_load0 = time.perf_counter()
    backend = BACKENDS[args.backend]()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    load_s = round(time.perf_counter() - t_load0, 4)

    if args.single:
        res, tel = sampler.measure(lambda: backend.transcribe(args.single))
        payload = {
            "backend": args.backend,
            "model_id": backend.model_id,
            "load_s": load_s,
            **tel,
            **res,
        }
        Path(args.out).write_text(json.dumps(payload, indent=2))
        return

    jobs = json.loads(Path(args.batch_manifest).read_text())
    # Single unscored warmup pass on first short clip to compile kernels / cuDNN algos
    warmup_file = jobs[0]["file"]
    _w_res, _w_tel = sampler.measure(lambda: backend.transcribe(warmup_file))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for idx, job in enumerate(jobs, 1):
            try:
                res, tel = sampler.measure(lambda pth=job["file"]: backend.transcribe(pth))
                rec = {
                    "ok": True,
                    "backend": args.backend,
                    "model_id": backend.model_id,
                    "load_s": load_s,
                    "id": job["id"],
                    "category": job["category"],
                    "repeat": job["repeat"],
                    "duration_s": job["duration_s"],
                    **tel,
                    **res,
                }
            except Exception as exc:
                rec = {
                    "ok": False,
                    "backend": args.backend,
                    "model_id": backend.model_id,
                    "load_s": load_s,
                    "id": job["id"],
                    "category": job["category"],
                    "repeat": job["repeat"],
                    "duration_s": job["duration_s"],
                    "error": f"{type(exc).__name__}: {exc}",
                }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if idx % 15 == 0 or idx == len(jobs):
                print(
                    f"  [{args.backend}] {idx}/{len(jobs)} ok={rec['ok']} "
                    f"last={job['id']} ({rec.get('infer_s', 0):.2f}s, VRAM={rec.get('peak_device_vram_mib')} MiB)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
