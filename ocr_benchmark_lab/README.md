# CPU vs GPU document parsing lab
Linux assumed. Run after the research-agent benchmark, not concurrently. Stop Ollama and other GPU workloads. Python 3.10/3.11 recommended.

## Setup
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install 'liteparse>=2.23'
lit models pull ocria-nano
lit parse --help
python generate.py
```
Confirm the CLI selects OCRia (not Tesseract) and Markdown output; see https://developers.llamaindex.ai/liteparse/guides/ocria-nano/ . Inspect the installed CLI help and adapt the command in bench.py if needed. Record model versions and license. 

Separate Paddle environment (CUDA 12.6 example; check driver compatibility):
```
python3 -m venv .venv-paddle
.venv-paddle/bin/pip install paddlepaddle-gpu==3.2.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
.venv-paddle/bin/pip install 'paddleocr[doc-parser]>=3.8.0,<3.9.0'
```
Official guide: https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/pipeline_usage/PaddleOCR-VL.en.md
Install libgl1 and libgomp1 on Ubuntu if needed. First run downloads models. Verify actual GPU usage and pipeline version.

## Smoke test
```
python bench.py --backend native --limit 3 --repeats 1
python bench.py --backend ocria --limit 3 --repeats 1
python bench.py --backend paddle --limit 3 --repeats 1
python summarize.py
```
Inspect raw Markdown, errors and OCR backend selection. After successful smoke test rename results to smoke_results before full runs.
```
mv results smoke_results
python bench.py --backend native
python bench.py --backend ocria
python bench.py --backend paddle
python summarize.py | tee results/summary.txt
nvidia-smi > results/gpu.txt
lscpu > results/cpu.txt
pip freeze > results/cpu_packages.txt
.venv-paddle/bin/pip freeze > results/gpu_packages.txt
```

## Methodology
30 one-page synthetic invoice PDFs (10 independent templates, each in digital, clean scan and degraded scan variants). Three repeats. This measures end-to-end single-document process latency including startup/model loading; not warm persistent throughput. Exclude initial downloads by smoke testing first. RSS is sampled sum across child processes (shared memory may be counted twice); GPU memory is sampled device-wide, not process-only. Native RSS is not measured. CER is whitespace/case/Markdown-marker normalized and includes reading order errors; field recall is exact normalized substring matching, not full table reconstruction. Inspect table row associations manually. Repeated runs are timing replicates, not independent accuracy samples. No real-world generalization or math claims from this synthetic set. Add manually transcribed real documents for publication. Do not compare directly to vendor parallel throughput. Results append; use fresh output directories for reruns. No model inference was tested by the author of this scaffold.
