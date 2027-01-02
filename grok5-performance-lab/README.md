# Memory-Traffic Lab: Two Passes vs Kernel Fusion

[![C++17](https://img.shields.io/badge/Language-C%2B%2B17-00599C.svg)](#build-and-run)
[![Dependencies](https://img.shields.io/badge/Dependencies-None%20(stdlib)-238636.svg)](#build-and-run)
[![Verification](https://img.shields.io/badge/Max%20Abs%20Error-0.0%20(exact)-238636.svg)](#recorded-results)

A self-contained C++17 CPU microbenchmark illustrating one of the core systems principles behind high-throughput inference (as discussed in the Grok 5 release): **eliminating avoidable intermediate memory traffic via operator fusion**.

> [!NOTE]
> This is a CPU memory-traffic microbenchmark — it does **not** run Grok 5, implement its kernels, or benchmark a GPU.

## Recorded Results (`N = 16,777,216` floats = `64 MiB` / array, `15` alternating repeats)

Both the two-pass baseline (`a → tmp → out`, `16 B/elem` logical traffic) and the fused pass (`a → out`, `8 B/elem` logical traffic) execute identical arithmetic (`(a[i] * 1.25f + 0.125f) * 0.75f - 0.25f`) with `-ffp-contract=off`, achieving exact bit-for-bit output agreement (`max_abs_error = 0`).

| Environment | Baseline 2-Pass | Fused 1-Pass | Copy Reference | Fusion Speedup | Logical Bandwidth (Base / Fused / Copy) | Max Abs Error |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| **Included `results.json`** *(authoring env)* | `8.537 ms` | **`4.664 ms`** | `5.060 ms` | **`1.83×`** | `31.44` / `28.77` / `26.52 GB/s` | `0` |
| **Apple M5 Pro** *(arm64, 64 GB, Clang `-O3`)* | `2.378 ms` | **`1.249 ms`** | `1.195 ms` | **`1.90×`** | `112.89` / `107.44` / `112.27 GB/s` | `0` |

## Build and Run

Requires GCC or Clang on Linux or macOS:

```sh
c++ -O3 -march=native -ffp-contract=off -std=c++17 benchmark.cpp -o bench
./bench 16777216 15
```

## Methodology & Caveats

- A warm-up pass and full element-wise verification (`max_abs_error == 0`) precede timing; medians exclude allocation and initialization.
- Baseline and fused variants alternate execution order (`j % 2`) to mitigate thermal/frequency drift; a `copy_reference` pass provides a local bandwidth reference rather than a hardware peak.
- Reported `GB/s` reflects logical reads and writes (`16*N` bytes baseline vs `8*N` bytes fused/copy), not hardware PMU counters. Cache hierarchy, write allocation, OS scheduling, and CPU frequency all influence absolute timings — choose `N` larger than your last-level cache and repeat on your own hardware.

## Files

- `benchmark.cpp` — two-pass, fused, and copy kernels with exact verification and JSON output.
- `results.json` — recorded baseline run (`N = 16,777,216`, `15` repeats).
