# LegatoServe-Inspired Streaming TTS Scheduling Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/Dependencies-None%20(stdlib)-238636.svg)](#run)
[![Tests](https://img.shields.io/badge/Tests-9%2F9%20passing-238636.svg)](#run)
[![Paper](https://img.shields.io/badge/Inspired%20by-arXiv%3A2612.46294-b31b1b.svg)](https://arxiv.org/abs/2612.46294)

An original, pure-Python **discrete-event simulation** inspired by [*LegatoServe*](https://arxiv.org/abs/2612.46294) exploring streaming text-to-speech (TTS) scheduling: initial latency (TTFA), ongoing playback stall deadlines, batch-size tradeoffs, and when dedicating whole devices to initial vs continuation frames helps or hurts.

> [!NOTE]
> This is a discrete-event simulation — **not** an implementation or GPU benchmark of the LegatoServe runtime. It generates no audio and downloads no model. Do not use these synthetic rates as real GPU capacity estimates.

## Recorded Results (Highest Passing Offered Rate @ ≥ 99% SLO)

Three 30-second Poisson traces (`seeds 42, 43, 44`) drained to completion; SLO requires first playable chunk within the TTFA target (`200 ms` or `120 ms`) and cumulative playback stall `< 10 ms`.

| Configuration | Output Folder | `shared small` (cap 8) | `shared large` (cap 24) | `split` (1 init + N−1 cont) | Key Tradeoff |
| --- | --- | ---: | ---: | ---: | --- |
| **2 GPUs, 200 ms TTFA** | `results/` | `12 req/s` (`6.0`/GPU) | **`14 req/s`** (`7.0`/GPU) | `6 req/s` (`3.0`/GPU) | Dedicating 1 of 2 devices starves continuation |
| **2 GPUs, 120 ms TTFA** | `results-small-tight/` | **`8 req/s`** (`4.0`/GPU) | **`8 req/s`** (`4.0`/GPU) | `6 req/s` (`3.0`/GPU) | Shared still wins at small cluster size |
| **8 GPUs, 200 ms TTFA** | `results-large/` | `48 req/s` (`6.0`/GPU) | **`56 req/s`** (`7.0`/GPU) | **`56 req/s`** (`7.0`/GPU) | Split matches shared large at relaxed SLO |
| **8 GPUs, 120 ms TTFA** | `results-tight/` | `32 req/s` (`4.0`/GPU) | `32 req/s` (`4.0`/GPU) | **`56 req/s`** (`7.0`/GPU) | **1.75×** shared throughput (`mean batch 7.04` vs `2.41`) |

## Run

Python 3.10+; standard library only.

```bash
python3 simulate.py
python3 simulate.py --gpus 2 --ttfa-ms 120 --out results-small-tight
python3 simulate.py --gpus 8 --ttfa-ms 200 --out results-large
python3 simulate.py --gpus 8 --ttfa-ms 120 --out results-tight
python3 -m unittest -v
```

## Model and Assumptions

- Each identical simulated device executes one nonpreemptible frame-decoding step at a time with an invented profile of `6 + 1.4 × batch_size` ms (not measured GPU timing).
- Prefill is a fixed `25 ms` delay outside the decode pools; detokenization is a fixed `12 ms` delay without queueing. Each frame represents `40 ms` of audio; each chunk is 4 frames (`160 ms`) and begins playback upon delivery, setting deadlines for subsequent chunks.
- Requests arrive via a seeded Poisson process with audio lengths of `8 / 20 / 50` chunks (`60% / 30% / 10%`). No memory limit, packet jitter, GPU transfers (beyond the modeled `8 ms` split handoff), separate prefill/vocoder contention, or cancellations are modeled.
- **Shared policies** run all devices as independent replicas (batch cap `8` or `24`), routing arrivals by remaining frame count with initial frames prioritized and continuations scheduled by earliest playback deadline.
- **Split policy** reserves 1 device for the first 4 frames (cap `8`), assigns the remaining devices to continuation (cap `24`), and models an `8 ms` handoff using true remaining length (an idealized oracle, not a learned duration predictor). This isolates initial/continuation disaggregation rather than full P-I-C-D.
- The reported rate is the highest tested offered rate in the finite sweep achieving ≥ 99% pooled SLO satisfaction, not an exact saturation point or confidence interval.

## References

- Paper: https://arxiv.org/abs/2612.46294
- Project: https://github.com/Open-Interaction-Lab/LegatoServe
