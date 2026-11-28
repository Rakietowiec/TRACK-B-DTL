# History

How the methods and the code changed on the way to the final version: what each version did, what
was found wrong or tried next, and what replaced it. Decisions are in [DECISIONS.md](DECISIONS.md);
retired code is in `../archive/`.

## Reading the data

- The first scan used a hand-written Parquet reader, checked against the file's own footer
  statistics. It was replaced by pandas with pyarrow (D3); `tests/check_reader.py` confirms the two
  read exactly the same values, so the first scan's figures stand.
- Duplicate rows (the same camera, bin and class) are dropped on loading, keeping the last.

## Cleaning rules (`clean.py`)

- **Dropout.** The first rule (a three-hour window) fired on noise; later versions tightened the
  thresholds, shortened the window to two hours and stopped taking a blind camera for a dropout. A
  review found that a chance dip on a camera without the dropout switched it on once the family's
  shared dips were there; the dropout is now on only after three flagged bins in the last two hours,
  which removes most of those false switch-ons. The dropout factor first came from the median over
  all history; it now comes from the last three days, because the share a dropout bin reads crept up
  through the period (D10).
- **Unusable speed.** First thresholds of 50% and 50%; moved to 30% of readings under 1 km/h and 10%
  of busy bins without a speed, which picks the same six cameras with wide margins (D11).
- **Blind cameras.** The first rule needed 6 of 9 bins in a window and missed the start of a blind
  spell (a blind camera sends few rows); it now needs 4 of 9, switches off at the first bin that sees
  traffic, and requires the window to expect at least 100 vehicles; a wide range of floors flags the same
  spells (D12).
- **Bins next to gaps.** The first version masked every bin next to a gap, the newest bin included and
  much of a quiet camera's data; live, only the bin after a gap can be known, and only where enough
  traffic is expected (D13).
- **Low volume** was added after the blind rule, for long stretches at a fraction of the pattern (D14).

## The pattern

- Step 1 used three day types. A continuous weekly curve (penalised least squares over the week's
  2,016 slots) then looked better, mostly on Saturdays, and was kept for speed for a while. On the
  13-day backtest it was level with the day types, so both variables went back to day types (D20).
- Holidays were first a Sunday, then the average of Saturday and Sunday, after the check of 2 Oct;
  an early version of that check included the six unusable-speed cameras and pointed the wrong way
  (D9).

## The model (`model.py`, `analysis/step4_model/step4_levels.py`)

- The first comparison of levels on the backtest was plain least squares with a hand-written
  per-camera solve. The second used scikit-learn (Huber's cost, a penalised per-camera fit), scored
  the same pieces and showed which to keep: the 1-hour and 24-hour levels, weights per camera, no
  family term, no 3- or 12-hour levels; boosted trees no better (D21).
- Fitting crashed on a camera with a median of 0 and on a variable with no usable rows; both now
  fall back to the common weights or the pattern.

## The backtest and the results (`evaluate.py`, `analysis/step7_results/`)

- `test_backtest.py` first passed even with the answers planted in the day before; it now also
  rebuilds forecasts from a table cut off at the origin and checks they equal the backtest's.
- The results script took each method's hourly mean over its own 5-minute bins and matched the
  hours afterwards; every comparison now uses one mask of bins. The backtest moved by 0.1 point in
  some cells.
- A row labelled for the cameras without the dropout was computed over all cameras; fixed.
- The cache key held only the first and last time and the total of vehicles; it is now a hash of
  every data table.

## Intervals (`step6_intervals.py`)

- Seven versions were compared (one for all, per camera, per camera and time of day, normal, and
  three with a conformal correction). The chosen one is per camera and time of day with a correction
  per camera from the last seven days (D23).
- Interval ends could cross after the correction, and the upper end could fall below zero; both are
  prevented. The intervals were first built around a reported volume with the backtest's own dropout
  factor instead of the model's; now the same as the model.

## The network index (D24)

- The index was first defined over every camera, with a missing camera at its estimate, and scored
  over the cameras reporting at the target time; `forecast.py` therefore wrote a number that was not
  the one scored (both audits). It is now over the cameras that reported in the hour before the
  forecast and were first seen at least a day before, in the file, the backtest score and the
  intervals alike; `test_forecast.py` checks the written index is the scored one.

## Filling in (`fill.py`, `analysis/step5_fill_in/`)

- `fill.py` was built after the first final-week run. A one-hour column of its test used fewer
  cameras than the others (fixed: 6.3% and 5.3%, not 5.8% and 5.0%); bins without a row were
  labelled as dropout bins; a single missing bin is now taken from the readings within 10 minutes.
- The straight-line baseline of the gap test assumed the two readings were next to the gap; it now
  uses their real times.
- `step5_leakage.py` measures the two ways the gap test lets in what a real gap would not have (the
  hidden readings in other days' patterns; the test days in the patterns used for fitting): no
  change in pooled volume errors, at most 0.09 points in speed.

## The command for new data (`forecast.py`)

- At a midnight origin it used hindsight dropout flags; it now always uses the live rules.
- Hourly values blanked an hour if any of its 12 bins had no forecast; now the mean over 6 or more,
  as the backtest scores an hour.
- A camera first seen the day before got a forecast in 2 of 72 bins and no flag; the fallback (the
  network's shape at the camera's own level, flagged `no_history`, without intervals) now fills
  every bin it lacks.
- An empty data set stops with a message.

## Reviews and audits

- A review of the whole code on the training weeks, by several independent reviewers, led to the
  dropout, crash, interval, duplicate-row, holiday-file and fill-in fixes above.
- Then two independent audits of the frozen code: a separate Claude check and ChatGPT. Both
  reproduced every results table and found no look-ahead; their findings led to the scoring, network
  index, `forecast.py` and wording fixes above. A second ChatGPT audit checked those fixes.
- Pat reviewed the code independently throughout: he read every script and ran the code himself on
  his own machine (Windows, with pyarrow, pandas and the other libraries installed from
  `requirements.txt`), and the tests and results tables came out identical to the workspace's.
- Each round ended with the final week run again on frozen code (D17).

## The repository

- The step scripts moved into `analysis/step0..step7` and the tests into `tests/`; every output came
  out identical after the move. `results/` and `reproduce.py` were added, and a per-camera table
  (D26).
