# Roadmap

What the project set out to do, the stages it went through, and where it stands. The decisions are
in [DECISIONS.md](DECISIONS.md), the step guide with the literature in [STEPS.md](STEPS.md), how the
methods changed in [HISTORY.md](HISTORY.md), and the final figures in [../RESULTS.md](../RESULTS.md).

## The task

From 27 days of 5-minute data from 50 city cameras (27 Sep to 23 Oct 2026), build one model of how
traffic evolves over the network that can:

1. **fill in space:** speed (and volume if possible) where there is no working camera, including
   cameras that are temporarily offline;
2. **look ahead in time:** camera-level and network-level traffic 1 to 6 hours ahead, with
   uncertainty.

Then show how both are evaluated without truth on unobserved roads, where the model beats the
brief's baselines (last value, same slot last week, interpolation along road legs) and where it
does not, and how it notices drift and keeps learning. Deliverables: code that runs on new data in
the same format, a 2-4 page write-up, evaluation results with breakdowns, a note on how to run it,
and where AI was used.

## Stages

| Stage | What | Outcome |
|---|---|---|
| 0. Setup | Environment, data, reader check | `load.py`, `tests/check_reader.py` |
| 1. Understand the data | What the counts measure, dusk, predictability, space, what cameras share, the network index, other signals | `analysis/step1_data/`; departures are shared little and fade within hours |
| 2. Cleaning rules | Holidays, the dropout, unusable speeds, gaps, blind cameras, low volume | `clean.py`, D9-D16 |
| 3. Evaluation design | The final week held out; the backtest; the baselines; the network number | `evaluate.py`, D17-D19 |
| 4. Model | Pattern plus levels, each piece kept only if the backtest shows it helps | `model.py`, D20-D21 |
| 5. Filling in | Hidden cameras against the leg baseline; hidden stretches; the fill-in command | `fill.py`, D25 |
| 6. Uncertainty and drift | 80% intervals with a correction from the last seven days; drift responded to | `step6_intervals.py`, D22-D23 |
| 7. Final test and results | The final week on frozen code; results against the baselines, by camera | `analysis/step7_results/`, `RESULTS.md` |
| 8. Package and write | `forecast.py`, `reproduce.py`, the write-up, the README | Handed in |

Reviews ran alongside: Pat's own review of the code throughout, including running it himself on his
machine with pyarrow and the other libraries installed; a review of the whole code on the training
weeks; then two independent audits (a separate Claude check and ChatGPT), each followed by fixes and
a rerun (HISTORY.md).

## Where it stands

Handed in. The final week (17-23 Oct): volume model 7.9 / 11.0 / 11.8% at 1, 3, 6
hours against the pattern's 12.1 / 12.1 / 12.2%; speed 6.6 / 9.4 / 10.5% against 11.3 / 11.3 / 11.4%.
The 80% intervals covered 70-76% of hourly means in that week.

## What is open

- **Detecting drift:** a monitor on each camera's forecast errors and interval coverage.
- **Intervals that react faster,** also for the network index.
- **A level over several days,** so that a week-long shift reaches the forecasts three to six hours
  ahead.
- **More history,** and **speeds on one scale** for roads without a camera.
- The comparison with the two earlier attempts on the same footing was not made; the README describes
  them.
