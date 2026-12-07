# Forecasting the concert rush

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./lab.py)
[![Tests](https://img.shields.io/badge/Tests-4%2F4%20passing-2ea44f?style=flat-square)](./test_lab.py)
[![Chronos-3](https://img.shields.io/badge/Chronos--3-Tiny%203.0.0-FF9900?style=flat-square)](./example-chronos-output/run.json)

Compare the same restaurant history under three event notes. Run the transparent reference model first. Then run the same experiment using Amazon Chronos-3.

> See the parent [README.md](../README.md) for full 12-fold benchmark tables and [the-forecast-was-missing-one-sentence.md](../the-forecast-was-missing-one-sentence.md) for the complete walkthrough.

![Reference fold-0 comparison](./example-output/forecast-comparison.png)
![Chronos-3 Tiny fold-0 comparison](./example-chronos-output/forecast-comparison.png)

## 1. Run the reference on any CPU

Python 3.10 or later is recommended. On Windows, activate the virtual environment with `.venv\Scripts\activate` in Command Prompt.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python lab.py --output output/reference
```

After installing dependencies, this mode runs offline. It generates the data from a fixed seed. A regression with seven weekday indicators and a concert indicator learns a historical lift. Each run compares no note, a correct as-of calendar note, and a stale or spurious note. A seasonal-naive benchmark repeats last week's orders. The last 12 weeks form successive seven-day test windows with expanding histories.

## 2. Run the actual Chronos-3 checkpoint

```bash
python -m pip install -r requirements-chronos.txt
python lab.py --engine chronos --folds 1 --output output/chronos-smoke
python lab.py --engine chronos --output output/chronos
```

This CPU route downloads the public Chronos-3 Tiny checkpoint and its separate Qwen3 embedding model on first use. Allow several gigabytes of disk and RAM for dependencies, weights, and inference. CPU runtime depends on your machine. The `--folds 1` command is a quick run after setup. Use a CUDA build of PyTorch and `--device cuda` if you have a compatible GPU. The package API is pinned to 3.0.0. Pass `--revision <commit>` to pin the forecasting checkpoint. This flag does not pin the separately loaded embedding checkpoint. For exact long-term replay, retain both model snapshots and a dependency lock.

The script translates one deliberately narrow calendar sentence using a deterministic parser and the published `ForecastTexts` schema. It doesn't use a hosted LLM or require AWS credentials. The magnitude hint is fitted from past data at each cutoff, and the correct and wrong note share that hint. See Amazon's [text notebook](https://github.com/amazon-science/chronos-forecasting/blob/main/notebooks/chronos-3-text.ipynb) to swap in Bedrock for free-form notes. Bedrock requires credentials, model access and may incur charges. Treat translation failures as a distinct condition in any evaluation.

## 3. Read your results

- `notes.csv` shows the text, zero-based event offset and historical estimate in each arm.
- `forecasts.csv` shows P10, P50 and P90 plus the realized synthetic orders joined only for scoring.
- `metrics.csv` reports MAE, signed bias (prediction minus actual), mean pinball loss, 80% coverage and width for all days, concert days and ordinary days.
- `fold_metrics.csv` exposes per-week MAE so a single week cannot hide behind the average.
- `forecast-comparison.png` shows the first cutoff and its seven-day forecast.
- `fold-*-translation.json` records the exact Chronos statement for each nonempty note.
- `orders_synthetic.csv`, `event_calendar.csv` and `run.json` record the inputs and run settings.

The seasonal-naive intervals use historical seven-day differences. The regression intervals use historical residual quantiles. These are simple diagnostics. For deployment, estimate interval corrections out of sample and measure calibration on fresh cutoffs. `example-output/` contains an executed synthetic reference run, with seed 42. The folder `example-chronos-output/` contains the executed 12-fold CPU run, including the model and embedding snapshots observed in the cache. The synthetic data is designed around a weekday pattern plus an event uplift. A good score here shows the measurement and conditioning work under that setup.

## 4. Try these changes

1. Change the stale note in `notes_for_window` from one day late to one day early. Check which errors move with it.
2. Change the generated event effect or make it vary by weekday. Re-run the experiment and inspect event-day error and interval coverage.
3. Give some concerts a later `known_at` date. Confirm that a forecaster only sees what the schedule said at cutoff time.
4. When testing real notes, compare deterministic calendar fields, structured translation and the raw-text pipeline on the same cutoffs. Include quiet weeks and corrected or canceled notices.

The generated orders are fictional. No restaurant, venue, or customer data is included.
