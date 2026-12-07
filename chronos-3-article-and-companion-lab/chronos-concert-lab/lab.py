"""Forecast seven days of demand under competing event notes."""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HORIZON = 7
TRAIN_WEEKS = 26
MAX_FOLDS = 12
ITEM = "restaurant"
ARMS = ("no_note", "correct_note", "wrong_note")
QUANTILES = (0.1, 0.5, 0.9)
COLORS = {"no_note": "#6258a5", "correct_note": "#097765", "wrong_note": "#bd4b35"}


@dataclass(frozen=True)
class Event:
    date: pd.Timestamp
    known_at: pd.Timestamp


def synthetic_data(seed: int) -> tuple[pd.DataFrame, list[Event]]:
    """Calendar first, then outcomes. Every concert is announced ten days before it occurs."""
    dates = pd.date_range("2026-01-05", periods=7 * (TRAIN_WEEKS + MAX_FOLDS))
    event_days = [3, 4, 5, 4, 5, 3, 4]
    concert_weeks = [1, 3, 6, 9, 11, 14, 18, 20, 23, 25, 26, 28, 31, 33, 35, 37]
    events = []
    for i, week in enumerate(concert_weeks):
        day = dates[week * 7 + event_days[i % len(event_days)]]
        events.append(Event(day, day - pd.Timedelta(days=10)))
    event_dates = {event.date for event in events}
    rng = np.random.default_rng(seed)
    weekday_mean = np.array([72, 77, 81, 89, 112, 127, 94])
    uplift = np.array([rng.normal(35, 5) if day in event_dates else 0 for day in dates])
    orders = np.maximum(0, np.rint(weekday_mean[dates.dayofweek] + uplift + rng.normal(0, 7, len(dates))))
    return pd.DataFrame({"item_id": ITEM, "timestamp": dates, "target": orders}), events


def notes_for_window(events: list[Event], cutoff: pd.Timestamp, dates: pd.DatetimeIndex) -> dict[str, str]:
    scheduled = [e.date for e in events if e.known_at <= cutoff and e.date in dates]
    if len(scheduled) > 1:
        raise ValueError("This tutorial's parser expects at most one event in each horizon.")
    # An adversarial calendar entry is dated one day later, or Friday in a quiet week.
    stale = scheduled[0] + pd.Timedelta(days=1) if scheduled else dates[4]
    correct = f"Concert across the street on {scheduled[0]:%Y-%m-%d}." if scheduled else ""
    return {
        "no_note": "",
        "correct_note": correct,
        "wrong_note": f"Concert across the street on {stale:%Y-%m-%d}.",
    }


def note_offset(note: str, dates: pd.DatetimeIndex) -> int | None:
    if not note:
        return None
    match = re.fullmatch(r"Concert across the street on (\d{4}-\d{2}-\d{2})\.", note)
    if match is None:
        raise ValueError(f"Unsupported calendar note: {note!r}")
    date = pd.Timestamp(match.group(1))
    if date not in dates:
        raise ValueError(f"Concert date {date.date()} lies outside the forecast.")
    return int(dates.get_loc(date))


def design_matrix(dates: pd.DatetimeIndex, event_mask: np.ndarray) -> np.ndarray:
    weekday_indicators = np.eye(7)[dates.dayofweek]
    return np.column_stack((weekday_indicators, event_mask))


def fit_reference(history: pd.DataFrame, events: list[Event], cutoff: pd.Timestamp):
    # Learn the uplift from earlier concerts and compare each day against its own weekday.
    known_dates = {e.date for e in events if e.date <= cutoff and e.known_at <= cutoff}
    dates = pd.DatetimeIndex(history["timestamp"])
    x = design_matrix(dates, dates.isin(known_dates))
    y = history["target"].to_numpy()
    coefficients, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != x.shape[1]:
        raise ValueError("The history needs all weekdays and examples with and without a concert.")
    residual_quantiles = np.quantile(y - x @ coefficients, QUANTILES)
    return coefficients, residual_quantiles


def reference_predict(dates, offset, coefficients, residual_quantiles):
    event_mask = np.arange(len(dates)) == offset if offset is not None else np.zeros(len(dates), dtype=bool)
    point = design_matrix(dates, event_mask) @ coefficients
    return np.maximum(0, point[:, None] + residual_quantiles)


def chronos_predict(pipeline, history, dates, offset, uplift, output_path):
    from chronos.chronos3.text import ForecastTexts, ItemTranslation, Statement

    cutoff = history["timestamp"].iloc[-1]
    text = None
    if offset is not None:
        recent_level = history["target"].tail(28).mean()
        height_pct = round(100 * abs(uplift) / max(recent_level, 1))
        direction = "positive" if uplift >= 0 else "negative"
        sentence = (
            f"a temporary {direction} level shift, occurring at {offset} steps into the forecast window, "
            f"returning to the previous baseline {offset + 1} steps into the forecast window, "
            f"with a height about {height_pct}% of its recent level."
        )
        text_config = pipeline.model.text_config
        if text_config is None:
            raise ValueError("Choose a Chronos-3 checkpoint with text support.")
        text = ForecastTexts(
            freq="D", prediction_length=HORIZON, text_version=text_config.text_version,
            items={ITEM: ItemTranslation(cutoff=cutoff, statements=(
                Statement(sentence=sentence, type="level_shift", episodes=((offset, offset),)),
            ))},
        )
        text.save(output_path)
    forecast = pipeline.predict_df(
        history, prediction_length=HORIZON, freq="D", quantile_levels=list(QUANTILES),
        cross_learning=False, text=text,
    ).sort_values("timestamp")
    if not pd.DatetimeIndex(forecast["timestamp"]).equals(dates):
        raise ValueError("Chronos output timestamps do not match the requested horizon.")
    return np.maximum(0, forecast[["0.1", "0.5", "0.9"]].to_numpy())


def score(rows: pd.DataFrame) -> pd.DataFrame:
    summaries = []
    for group, subset in (
        ("all", rows), ("concert_day", rows[rows["actual_concert"]]),
        ("ordinary_day", rows[~rows["actual_concert"]]),
    ):
        for arm, part in subset.groupby("arm", sort=False):
            y = part["actual"].to_numpy()
            q = part[["p10", "p50", "p90"]].to_numpy()
            error = y[:, None] - q
            pinball = np.maximum(error * QUANTILES, error * (np.array(QUANTILES) - 1))
            summaries.append({
                "slice": group, "arm": arm, "n_days": len(part),
                "mae": np.abs(error[:, 1]).mean(), "bias": -error[:, 1].mean(),
                "mean_pinball": pinball.mean(),
                "coverage_80": np.mean((q[:, 0] <= y) & (y <= q[:, 2])),
                "interval_width": np.mean(q[:, 2] - q[:, 0]),
            })
    return pd.DataFrame(summaries)


def plot_first_fold(dataset, rows, out):
    first = rows[rows["fold"] == 0]
    dates = first[first["arm"] == "no_note"]["timestamp"]
    history = dataset[dataset["timestamp"] < dates.iloc[0]].tail(17)
    fig, ax = plt.subplots(figsize=(10.8, 5.3), layout="constrained")
    ax.plot(history["timestamp"], history["target"], color="#7e8991", label="History")
    ax.axvline(dates.iloc[0] - pd.Timedelta(hours=12), color="#aab4ba", ls=":")
    ax.plot(dates, first[first["arm"] == "no_note"]["actual"], color="#162837",
            linewidth=2.6, marker="o", label="Observed (synthetic)")
    for arm in ARMS:
        part = first[first["arm"] == arm]
        ax.plot(part["timestamp"], part["p50"], color=COLORS[arm], linestyle="--",
                marker="o", markersize=4, label=arm.replace("_", " ").capitalize())
        if arm == "correct_note":
            ax.fill_between(part["timestamp"], part["p10"], part["p90"], color=COLORS[arm],
                            alpha=.12, label="Correct note P10–P90")
    ax.set(title="Same order history, three different event notes", ylabel="Orders per day")
    ax.title.set_fontweight("bold")
    ax.grid(axis="y", alpha=.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=3, frameon=False, loc="upper left")
    fig.autofmt_xdate()
    fig.savefig(out, dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["reference", "chronos"], default="reference")
    parser.add_argument("--model", default="amazon/chronos-3-tiny")
    parser.add_argument("--revision", default="main", help="Hugging Face model commit or revision")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--folds", type=int, choices=range(1, MAX_FOLDS + 1), default=MAX_FOLDS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pipeline = None
    if args.engine == "chronos":
        from chronos import Chronos3Pipeline
        pipeline = Chronos3Pipeline.from_pretrained(
            args.model, device_map=args.device, dtype="float32", revision=args.revision,
        )
        if pipeline.model.text_config is None:
            raise ValueError("The selected checkpoint does not support text.")
    dataset, events = synthetic_data(args.seed)
    dataset.to_csv(args.output / "orders_synthetic.csv", index=False)
    pd.DataFrame([vars(e) for e in events]).to_csv(args.output / "event_calendar.csv", index=False)
    observed_event_dates = {e.date for e in events}
    results = []
    notes_log = []
    for fold in range(args.folds):
        split = (TRAIN_WEEKS + fold) * HORIZON
        history = dataset.iloc[:split].copy()
        cutoff = history["timestamp"].iloc[-1]
        dates = pd.date_range(cutoff + pd.Timedelta(days=1), periods=HORIZON)
        coefficients, residual_quantiles = fit_reference(history, events, cutoff)
        for arm, note in notes_for_window(events, cutoff, dates).items():
            offset = note_offset(note, dates)
            notes_log.append({
                "fold": fold, "cutoff": cutoff, "arm": arm,
                "note": note, "event_offset": offset, "past_fitted_uplift": coefficients[-1],
            })
            if pipeline is None:
                q = reference_predict(dates, offset, coefficients, residual_quantiles)
            else:
                q = chronos_predict(pipeline, history, dates, offset, coefficients[-1],
                                    args.output / f"fold-{fold:02d}-{arm}-translation.json")
            if q.shape != (HORIZON, len(QUANTILES)) or not np.isfinite(q).all():
                raise ValueError(f"Invalid quantiles for fold {fold}, arm {arm}.")
            forecast = pd.DataFrame(q, columns=["p10", "p50", "p90"])
            forecast["timestamp"], forecast["fold"], forecast["arm"] = dates, fold, arm
            results.append(forecast)
        if pipeline is None:
            previous_week = history["target"].tail(HORIZON).to_numpy()
            lag_errors = history["target"].diff(HORIZON).dropna().to_numpy()
            naive = np.maximum(0, previous_week[:, None] + np.quantile(lag_errors, QUANTILES))
            forecast = pd.DataFrame(naive, columns=["p10", "p50", "p90"])
            forecast["timestamp"], forecast["fold"], forecast["arm"] = dates, fold, "seasonal_naive"
            results.append(forecast)
    # Reveal actual future orders only after all forecasts have been made.
    rows = pd.concat(results, ignore_index=True).merge(
        dataset[["timestamp", "target"]].rename(columns={"target": "actual"}),
        on="timestamp", how="left", validate="many_to_one",
    )
    rows["actual_concert"] = rows["timestamp"].isin(observed_event_dates)
    rows.to_csv(args.output / "forecasts.csv", index=False)
    pd.DataFrame(notes_log).to_csv(args.output / "notes.csv", index=False)
    summary = score(rows)
    summary.to_csv(args.output / "metrics.csv", index=False)
    fold_scores = rows.assign(abs_error=lambda x: (x.p50 - x.actual).abs()).groupby(
        ["fold", "arm"], as_index=False
    )["abs_error"].mean().rename(columns={"abs_error": "mae"})
    fold_scores.to_csv(args.output / "fold_metrics.csv", index=False)
    plot_first_fold(dataset, rows, args.output / "forecast-comparison.png")
    metadata = {"engine": args.engine, "synthetic": True, "seed": args.seed, "folds": args.folds,
                "horizon": HORIZON, "numpy": np.__version__, "pandas": pd.__version__}
    if pipeline is not None:
        metadata.update(model=args.model, revision=args.revision, device=args.device,
                        resolved_commit=getattr(pipeline.model.config, "_commit_hash", None),
                        chronos_version=version("chronos-forecasting"))
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
