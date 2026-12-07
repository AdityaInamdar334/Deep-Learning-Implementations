# The Forecast Had Every Number. It Was Missing One Sentence.

*There’s a concert across the street on Friday. We’ll teach a forecasting model what to do with that note, then move the concert to the wrong day and measure the damage.*

![From a restaurant counter, takeaway bags frame the view of concertgoers lining up across the street.](chronos-restaurant-cover.png)

At 4 p.m. on Sunday, a restaurant owner sits down to plan next week’s prep. The last six months of orders suggest about **112 for Friday**. Then the manager adds one line to the schedule.

> There’s a concert across the street on Friday.

In the small model we’ll build, that sentence moves Friday’s forecast from **112 to 146 orders**. Change one word in the schedule from Friday to Saturday and the bump moves with it. The model underestimates Friday’s rush and predicts about **160 orders on Saturday**, which turns out to be an ordinary day. The historical orders were identical in all three runs.

Those are results from a synthetic restaurant in this tutorial. The Friday rush was deliberately simulated so we can study a question that gets messy fast in the real world. **When a forecast changes because of something someone wrote, how do we know the note helped?**

Amazon’s Chronos-3 gives us an actual foundation model that can use such notes. We’ll build the smallest useful version of the idea first, run it over twelve held-out weeks, and then replace the simple forecaster with Chronos-3. By the end, you’ll have forecasts, translation logs, and enough diagnostics to tell apart a bad forecast, an incorrectly dated event, and an interval that sounds more confident than it should.

## What we’ll build

1. Generate order history and a separate calendar of what was known when.
2. Fit a weekday baseline and learn an event effect from earlier concerts.
3. Run no-note, correct-note and wrong-note forecasts at the same cutoffs.
4. Score typical days and concert days separately, including uncertainty.
5. Repeat the comparison with the real Chronos-3 model and inspect the structured note it received.

### Run it now

Unzip the companion lab and run these commands inside `chronos-concert-lab`. You’ll need Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python lab.py --output output/reference
```

On Windows Command Prompt, activate with `.venv\Scripts\activate`. Once the base dependencies are installed, this path runs locally without model downloads or credentials. Start with `output/reference/notes.csv`, then open `forecast-comparison.png` and `metrics.csv`.

## 1. A time series only knows what you give it

If Friday is busy most weeks, a model can learn Friday’s rhythm from the numbers alone. If a concert is announced for a particular Friday, the information comes from somewhere else. In forecasting, an extra variable available for the time you want to predict is often called a **known future covariate**. Tomorrow’s planned opening hours are a candidate. Tomorrow’s realized orders belong on the other side of the experiment (Hyndman & Athanasopoulos, 2021).

A clean calendar might already give you a column called `concert` with a 1 for the concert date. In that case, start with the column. Text becomes useful when the source is a manager’s note, a venue announcement, a revised shift plan, or a status message from the operations team. Each one says something that could change what happens, when it happens, or how long it lasts.

To understand what the new piece is doing, keep four things separate in your data:

- **Historical orders.** What actually happened through the last complete reporting period.
- **Event date.** The day the note says demand might change.
- **Known-at date.** The time the business could first have used that note or revision.
- **Future actual orders.** The observations you reveal after generating the forecast, for scoring.

In the lab, the first cutoff is Sunday, July 5, 2026. Its horizon runs July 6–12. The scheduled concert is Friday, July 10, and the synthetic calendar records it as known ten days beforehand. The wrong arm receives a controlled one-day error and says July 11. Later quiet weeks get a spurious Friday concert in the wrong arm. Every arm is evaluated against the same realized outcomes.

The important line in the code is the calendar filter:

```python
scheduled = [
    event.date for event in events
    if event.known_at <= cutoff and event.date in forecast_dates
]
```

A concert held on Friday can be perfectly relevant to Friday demand and still be unavailable to someone forecasting the previous Sunday. If you join a calendar using only the event date, you can accidentally use schedule changes made after the forecast was issued. Saving a separate `known_at` field makes the backtest answer the same question the live system faces.

## 2. Build a forecaster you can explain on paper

Our reference is a regression with seven weekday indicators and one event indicator. There is no separate intercept because the seven weekday columns already account for the baseline. The fitted form is simple:

```text
predicted orders = fitted weekday level + historical concert lift × event flag
```

The code builds one row per date and solves for the coefficients using ordinary least squares. A concert last Saturday and an ordinary Monday both inform the fit, but their baseline predictions are allowed to differ. The model learns a single common event lift from the historical contrast between concert and ordinary days after accounting for weekday. It does this again at every cutoff, using only history to that point.

```python
weekday_indicators = np.eye(7)[dates.dayofweek]
features = np.column_stack((weekday_indicators, event_mask))
coefficients, *_ = np.linalg.lstsq(features, historical_orders, rcond=None)
```

This is an intentionally strong reference for the synthetic data, which was generated with a weekday pattern and an additive event effect. The real lesson is the comparison design. On actual restaurant demand, opening hours, holidays, ticket volume, rain, supply constraints and lookalike events could make that simple fit miss important structure. An observed difference between concert nights and ordinary nights can be predictive without being an estimate of what the concert itself caused.

We also run a **seasonal naive** forecast that repeats the observations from seven days earlier. It reveals whether a basic weekly rhythm already explains most of the work. Its prediction interval comes from historical seven-day differences. The regression uses empirical quantiles of its historical residuals. Neither interval construction promises calibrated uncertainty on new concerts, which is precisely why we measure coverage.

### Translate the note before making a prediction

For the lab, we accept one explicit sentence format with an ISO date. Friday, July 10 is offset **4** in a window starting Monday, July 6. Saturday is **5**. Missing notes leave the event flag off. The parser doesn’t infer an event from a future spike or choose which forecast looks most plausible after the returns come in.

That narrow interface pays off when you debug. If the spike moves one day to the right, open `notes.csv`. You can see whether the input contained the wrong date or whether a date was aligned to the wrong forecast step. If the date was right and the lift too big, you have a different problem.

## 3. Score the forecast where it matters

A single Friday is enough to show the failure mode. We use twelve consecutive non-overlapping forecast windows to see whether it persists. The first fit observes 26 weeks. For each new origin, the fitting history expands up to the new cutoff. All three arms use the same data at that cutoff. Then the script reveals actual orders and evaluates them (Hyndman & Athanasopoulos, 2021).

![Three forecasts on the same synthetic order history. The correct note raises the Friday forecast, and the wrong note raises the Saturday forecast instead.](chronos-reference-forecast.png)

*Figure 1. Executed reference forecast for the first test week. The shaded band is the correct-note model’s P10–P90 interval.*

Start with the median forecast, P50. **Mean absolute error**, or MAE, measures how many orders the predictions miss by on an average day. In the reference run, the all-days MAE was **7.85 without a note**, **5.76 with the correct schedule**, and **11.76 with the wrong schedule**. The naive baseline was **11.98**. These are original results from the included synthetic run, scored over 84 days.

Now look only at the six concert days. The no-note arm missed by **38.28 orders** on average. The correct-note arm missed by **8.99**. The wrong-date arm missed the actual concert days by **38.28** and also increased ordinary-day MAE from **5.51 to 9.72**. That’s the practical reason to report both slices. An overall mean hides whether the model missed a rare rush, overstaffed a quiet shift, or did a bit of both.

### Quantiles give you a forecast you can act on

A P90 of 155 orders says that, under a calibrated forecast, the observed count should be at or below 155 on roughly nine out of ten comparable forecasts. We can use P50 for a typical staffing estimate and a higher quantile if running short is particularly expensive. In the simple single-period inventory model, if one unit short costs three times as much as one left over, the cost-minimizing decision is at the **75th percentile** under the model’s assumptions. That follows from balancing the two marginal costs. Serving a real kitchen may also require accounting for prep capacity and spoilage.

The lab scores P10, P50 and P90 using **pinball loss**. At P90, a forecast of 150 against an actual 160 loses 9. A forecast of 150 against an actual 140 loses 1. Both miss by 10. The scoring rule deliberately penalizes an underestimate more at a high quantile. The lab uses the unscaled form of the loss (Hyndman & Athanasopoulos, 2021).

```python
error = observed - forecast_quantile
loss = max(q * error, (q - 1) * error)
```

Read **coverage** and **width** together. The reference model’s nominal 80% interval covered **73.8%** of outcomes with correct notes and **58.3%** with wrong ones. It moved roughly the same interval to the wrong day. A wider interval can always make coverage easier to achieve. Pinball loss, width, and coverage together help explain what you gained in exchange. With only six concert days, event-day coverage is a diagnostic. A single hit moves it by almost 17 percentage points.

## 4. How Chronos-3 reads a note

Amazon describes a two-stage system. A translator first rewrites the original note into a restricted vocabulary of time-series changes such as a temporary shift or a trend. Then a frozen **Qwen3-Embedding-0.6B** encoder embeds those statements. Chronos-3 puts text representations in front of the time-series tokens and uses event markers to link the conditioning to particular steps. The forecasting model produces quantile forecasts from the numeric history and the encoded statement (Chronos team, 2026a).

![A note becomes a dated statement, then text embeddings and event markers. Chronos-3 consumes them alongside historical orders and outputs forecast quantiles.](chronos-conditioning.png)

*Figure 2. There are two places to investigate a bad result. Verify the statement and its dates, then inspect the forecasts that used it.*

A useful detail is how Amazon got training examples. Its team describes injecting synthetic changes into time series and writing templated descriptions from the generator’s event records. That gives it a signal with reliable alignment between the perturbation and the words describing it. At inference time, a free-form note has to be translated back into that kind of description. “Concert on Friday” names an event and a date. Treating it as an upward, one-day demand change is an assumption about the business. In this lab, the estimated direction and magnitude come from past concerts, where we have examples (Chronos team, 2026a).

Amazon reports approximately **30% average improvement in forecast error** from text on **fev-text**, a benchmark containing real and simulated scenarios, including cases where irrelevant text should be ignored. Its chart expresses skill against a reference using quantile loss. That result is different from our regression’s MAE reduction on one synthetic restaurant. Compare results within an experiment and preserve the benchmark’s baseline, metric, and sampling scheme when you quote it (Chronos team, 2026a; AutoGluon, 2026).

## 5. Run the same test with Chronos-3 Tiny

Install the optional requirements, then start with one forecast window.

```bash
python -m pip install -r requirements-chronos.txt
python lab.py --engine chronos --folds 1 --output output/chronos-smoke
python lab.py --engine chronos --output output/chronos
```

The first run downloads Chronos-3 Tiny and its separate text encoder from Hugging Face. The bundled command runs on CPU by default. The script uses `chronos-forecasting==3.0.0`; you can pass a forecasting checkpoint revision through `--revision`. A separate embedding checkpoint is still loaded by the library. Real deployments should record both resolved weight versions (Chronos team, 2026b, 2026c).

The local lab takes the place of the translator so we can control what the model sees. It emits a `Statement` with a type, a templated sentence, and an inclusive event window. For a one-day event on step 4, the event episode is `((4, 4),)`, and the following day is the first day back at the old level. The date and size hint are visible in the saved translation JSON. Here is the shape of the call, with the exact formatting and validation in `lab.py`.

```python
from chronos.chronos3.text import ForecastTexts, ItemTranslation, Statement

statement = Statement(
    sentence=templated_note,
    type="level_shift",
    episodes=((event_offset, event_offset),),
)
text = ForecastTexts(
    freq="D",
    prediction_length=7,
    text_version=pipeline.model.text_config.text_version,
    items={"restaurant": ItemTranslation(cutoff=cutoff, statements=(statement,))},
)
forecast = pipeline.predict_df(
    history, prediction_length=7, freq="D",
    quantile_levels=[0.1, 0.5, 0.9], text=text,
)
```

For the no-note arm, pass `text=None`. `history` contains only `item_id`, `timestamp` and `target`, ending at the cutoff. Chronos ties `ForecastTexts` to the frequency, prediction length and cutoff. Translating a note relative to one Monday and reusing that translation a week later could move the event to the wrong day. The toolkit checks window compatibility, and the lab also checks that returned forecast timestamps match the intended scoring dates (Chronos team, 2026b).

### Where a free-form translator fits

The lab's parser accepts one sentence format. For free-form notes, Amazon’s notebook uses a translator backed by an LLM on Bedrock. Install `chronos-forecasting[text]==3.0.0` and use an inference profile your AWS account is authorized to call. This path can incur charges.

```python
from chronos.chronos3.text import BedrockTranslator

translator = BedrockTranslator(
    "us.anthropic.claude-opus-5-5",
    region_name="us-east-1",
    context_length=pipeline.model_context_length,
)
texts = translator.translate_df(
    history,
    text={"restaurant": "The venue confirmed a concert on July 10, 2026."},
    prediction_length=7,
    freq="D",
    strict=True,
)
texts.save("translation.json")
forecast = pipeline.predict_df(
    history, prediction_length=7, freq="D",
    quantile_levels=[0.1, 0.5, 0.9], text=texts,
)
```

Here `strict=True` makes a translation failure visible as an error. In a production service you might route that request to a numeric forecast and log the fallback. That introduces a step you should evaluate on its own. Save the original note, the translation and any failures. Check whether the translator used the correct event date, direction and duration. Then check whether the numeric forecast reacted appropriately. A strong forecaster can still produce a poor prediction when handed the wrong event (Chronos team, 2026b).

### What happened when we ran it

The companion includes an actual CPU run of Chronos-3 Tiny across all 12 cutoffs, using the local deterministic translation. In the first week, the model forecast **114 orders for Friday** without a note, **145** with the correct note, and **113** when told the concert was Saturday. In that last arm, Saturday’s median jumped from **130 to 161**. The realized synthetic counts were **152 on Friday** and **132 on Saturday**.

![Chronos-3 Tiny forecasts for the first synthetic test week. The Friday note moves the forecast toward the actual Friday peak. The wrong note raises the Saturday forecast.](chronos-tiny-forecast.png)

*Figure 3. Actual Chronos-3 Tiny output on synthetic data. See the companion’s example-chronos-output folder for the per-day forecasts and the exact statements.*

Across all 84 days, Chronos-3 Tiny’s MAE was **8.35 with no note**, **6.69 with the correct note**, and **11.74 with the wrong note**. Correct context reduced MAE by about **20%** in this setup. On the six concert days, MAE fell from **35.67 to 10.50**. On ordinary days it rose slightly, from **6.24 to 6.40**. The model could change a nearby forecast even when that day had no event marker. The reference model, by construction, changed only the point whose binary flag changed.

The simple event regression had the lower all-days MAE when it got the correct note, **5.76 versus 6.69**. That’s a result worth keeping. We generated the orders with almost exactly the structure the regression assumes, and we gave both models an effect estimate drawn from the same historical fit. This setup shows that Chronos-3 reacts to the event’s date and can use that signal. It gives us no basis for claiming that a pretrained model beats a well-specified local baseline on restaurant data, or that a free-form translator would have chosen the same assumptions.

## 6. Take this from a toy restaurant to a real service

Start with the calendar you trust. If you know an event’s start, finish and ticketed attendance, put those in structured fields and compare them with a text-based approach on the same historical origins. Use text where it gives you information the table lacks, such as “the headliner canceled, but the venue will still host the opening act.” Preserve revisions. If the cancellation arrived on Thursday, a Sunday forecast should never get credit for knowing it.

Keep a few classes of failure in the evaluation. A note can point at the wrong time. It can apply to the wrong store. It can name a real event whose effect on your business is unknown. It can also be correct but irrelevant to this horizon. Report what happens when the system receives each kind of input. If the event’s status is uncertain, show a scenario range or separately scored forecasts for “event on” and “event off.” Choosing between scenarios requires a probability or a decision rule of its own.

If you plan in totals, remember that daily quantiles do not generally add into the quantile of a weekly total. They describe separate marginal distributions. For weekly purchasing, evaluate aggregate forecasts directly or use joint scenarios and sum each scenario before taking the desired quantile. If you use Chronos-3’s direct aggregate API, check compatibility with your inputs. Version 3.0.0’s pipeline documents its direct aggregation argument as unsupported together with text (Chronos team, 2026b).

Finally, ask what sales hide. If you sold out at 8 p.m., the order count may understate how much demand existed. Build your target with the business in mind, keep the cutoff honest, and report uncertainty near the decision you need to make.

The sentence in the opening helps because it has a date the manager could know and an effect we can estimate from earlier nights. The forecast is accountable when you can point to both. When next Friday goes badly, you want to be able to answer three questions with the logs in front of you. What did we know, what did the model assume, and which part turned out to be wrong?

## References

- AutoGluon. (2026). *fev-text benchmark*. [Benchmark files](https://github.com/autogluon/fev/tree/main/benchmarks/fev_text).
- Chronos team. (2026a). *Introducing Chronos-3: Steering forecasts with natural language*. [Amazon Science](https://www.amazon.science/blog/introducing-chronos-3-steering-forecasts-with-natural-language).
- Chronos team. (2026b). *Chronos Forecasting 3.0.0*. [Package](https://pypi.org/project/chronos-forecasting/3.0.0/) · [Official text tutorial](https://github.com/amazon-science/chronos-forecasting/blob/main/notebooks/chronos-3-text.ipynb).
- Chronos team. (2026c). *Chronos-3 model card*. [Hugging Face](https://huggingface.co/amazon/chronos-3-base).
- Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). [Time series cross-validation](https://otexts.com/fpp3/tscv.html) · [Distributional forecast accuracy](https://otexts.com/fpp3/distaccuracy.html).
