# Small agent learning lab

A small, original experiment inspired by Sirisilp Kongsilp (2026), https://arxiv.org/abs/2612.28037. It is not a reproduction of BFCL or the paper's model scores.

## What changes

The same frozen instruction-tuned checkpoint is loaded afresh for each arm. All environments are simulated inventory records, never real files or APIs.

| Arm | Feedback and behavior |
|---|---|
| frozen | No persistent learning |
| retry | One additional full attempt after a failed task, with previous attempt and binary failure feedback. State resets before retry. |
| notes | Model writes short lessons from its own attempt and gold calls. Six lessons retained. |
| retrieve_teach | Jaccard retrieval of prior verified reference trajectories, top two within a character budget |
| retrieve_judge | Retrieval only from the model's own successful trajectories |
| lora_teach | Continual rank-8 LoRA on gold calls, with replay |
| lora_judge | Same LoRA, using only the model's successful attempts |
| lora_balanced | Gold LoRA, replacing about a quarter of turn examples with no-tool examples from a separate training pool |

The model sees one user request at a time. It must carry a returned ID into the next turn, and every expected tool call, returned value and complete simulated state is checked. It is also penalized for malformed JSON. Abstention requires the explicit no-tool JSON object. A malformed response is not counted as correct abstention. Retrying uses an outcome oracle, not independent self-judgment. Memory and adapters are frozen during evaluation. Retrieval uses lexical set overlap, not the source paper's embedding model. This is intentionally affordable.

## Setup on Linux RTX 3060

Use Python 3.11+ in a fresh virtual environment. Install a CUDA-capable torch and matching torchvision build appropriate to your driver from https://pytorch.org/get-started/locally/ (do not replace a working GPU stack unnecessarily). Install dependencies:

```bash
python -m pip install -r requirements.txt
python -c "import torch, transformers, peft; print(torch.__version__, torch.cuda.is_available(), transformers.__version__, peft.__version__)"
python -m unittest -v tests test_runner
```

The loader needs a Transformers version with LFM2 and Qwen3.5 conditional generation classes. The scripts use BF16, batch size 1, short prompts and gradient checkpointing; the 6 GB card is a target, not a measured fit guarantee. Base weights alone need about 2.18 GiB (LFM) and 1.62 GiB (Qwen total 0.87B) at BF16. Qwen includes a vision branch, but the lab uses text only. Prompt length, logits, activations and optimizer states can add substantial memory. If memory is tight, close other GPU processes and try `--max-prompt 1536` where all prompts fit, or reduce rank. The code fails on OOM or overlong prompts instead of silently skipping examples. It does not implement QLoRA.

### Quick hardware check (one model, two arms)

```bash
python run.py --models lfm --arms frozen lora_teach --practice 8 --test 4 --update-every 4 --eval-every 8 --output pilot
python summarize.py pilot
```

### Full pilot

```bash
python run.py --models lfm qwen --practice 24 --test 12 --update-every 8 --eval-every 24 --output results
python summarize.py results
```

For a longer study with more statistical power (expect many hours; timing depends on machine):

```bash
for seed in 42 43 44; do
  python run.py --models lfm qwen --practice 80 --test 40 --update-every 10 --eval-every 40 --seed "$seed" --output full
done
python summarize.py full
```

The program loads one model/arm at a time and writes completed results independently. To run an unfinished arm after failure, use a new output directory, as the program intentionally refuses to overwrite existing runs. You can use `--offline` for cached checkpoints. For reproducibility run each model at its specific Hugging Face commit using `--revision SHA` (one model at a time). The run metadata records checkpoint commit if exposed by Transformers, versions, device and rank.

## Results

- tasks-seed*.json: fixed practice, probe, transfer, abstain and separate abstain-training tasks.
- per_task.jsonl: prompts reconstructed from task + history, model responses, tool results, pass/fail and token/latency metrics.
- per_task.csv: task-level outcomes including initial versus retry success.
- updates.json: lesson and training update costs.
- memory.json / adapter: final state.
- metadata.json: environment and CUDA allocator peak (allocated memory, not nvidia-smi).
- summary.csv: paired changes against the frozen model on the same seed, subset and task IDs, with exploratory bootstrap intervals. No multiple-comparison correction; report sample counts. Separate training and inference costs.

Probe holds out entities while preserving task structure. Transfer changes wording and introduces a new three-turn composition of previously seen APIs. Abstain tests unsupported requests using templates different from the abstention-training set. This is a narrow synthetic environment; success does not guarantee general tool-use competence or safety.

Only deterministic simulator, parsing, retrieval and dataset tests were executed in the author's available CPU workspace. The GPU model runs remain to be executed on the target laptop. No fabricated scores.
