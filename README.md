# DTL Phase 2, Track B: filling in and forecasting a city's traffic

Track B of the Digital Talent Lab phase-2 problems: a model of how traffic evolves over a network
of 50 city cameras, which fills in places and times with no working camera and forecasts camera-
and network-level traffic 1 to 6 hours ahead with uncertainty.

**Status:** handed in.

## Start here

| Read | What it is |
|---|---|
| [WRITEUP.md](WRITEUP.md) ([PDF](TrackB-writeup.pdf)) | The write-up (4 pages): approach, evaluation, results against the baselines, where it fails, how it keeps learning, use of AI |
| [RESULTS.md](RESULTS.md) | Every results table, as the scripts printed them, with a short guide |
| [results/](results/) | The same outputs, one file per script; readable without the data |
| [analysis/](analysis/) | The analysis step by step, one folder per step |
| [notes/](notes/) | The working record: [decisions](notes/DECISIONS.md) with their options and evidence, [history](notes/HISTORY.md) of how methods and code changed, the [roadmap](notes/ROADMAP.md) and the [step guide](notes/STEPS.md) with the literature. Their older figures are of their day; RESULTS.md has the final ones |

## Two earlier attempts

This repository is the third attempt at the problem. The first two were built and scored before
it, and what they showed shaped this one. Their figures come from their own runs, with their own
metrics, and are not reproduced by the code here.

### 1. A model inspired by fractal mathematics

**The idea.** Traffic looked to me like something built in layers, the way a fractal or the
Weierstrass function is: single variables combine into dependent groups, groups into larger
phenomena, up to the city as a whole. In time, that becomes a "ladder" of rungs: slow processes
(the day, the week) and fast ones (a queue, a signal cycle), each a fading process with its own
timescale, with a fractal rule tying the rungs together (each rung's timescale a fixed multiple of
the one before, its size set by a single roughness number, the Hurst exponent). The tie means the
whole ladder is described by four numbers instead of two per rung, which matters with only 27 days.

**What was built.**
- The forecasting problem written as one optimisation: an inner part (the rung states, each
  camera's bias, sparse events) solved exactly by Kalman smoothing, and an outer part (the four
  ladder numbers) chosen by maximum likelihood.
- A formula for how much of two neighbouring rungs the data can tell apart, the same at every
  scale of the ladder, checked against numerical integration and a Kalman smoother.
- On the data: a loader and the brief's baselines; a model with a hidden "mood" state, shared
  between the city, each site and each camera; speed calibration from free-flow night speeds,
  with the cameras that have a calibration factor as anchors; filling in cameras that went dark
  and roads with no camera; fault and drift detection; error bars by time of day; a second test
  week.
- A comparison with other kinds of method: per-camera autoregression, pooled ridge regression, a
  regression on neighbouring cameras (standing in for a graph network), boosted trees, kriging
  and inverse-distance weighting.

**Results.** It beat the brief's baselines at every horizon; it was competitive with the other
methods on forecasting and clearly the best at filling in a camera that went dark; its fault
detection found the every-third-bin dropout on 20 cameras.

**Issues.**
- Fitting the layers one after another lets errors leak from one layer into the next (by how
  much they overlap), so the layers have to be fitted jointly, not in sequence.
- The data put the rungs almost on top of each other (Hurst exponent about 0.05), so the ladder
  added only about 3% to 1-hour speed forecasts; a simpler joint model did most of the work.
- The shared city state helped in the week around Dussehra and cost a little in a calm week.
- Neighbouring cameras added almost nothing to any method, which is evidence against needing a
  graph neural network.

### 2. A three-level space-time model

**The idea.** If traffic is built in layers, groups of cameras that move together should grow with
the timescale: a junction over minutes, a neighbourhood over an hour, the city over the day.

**What was built.**
- A test of that idea: each camera's departures from its usual pattern split into timescale bands
  (wavelets), and the distance over which cameras agree measured in each band.
- The result: groups do grow, but in three steps, not along one smooth power law: the junction, a
  neighbourhood of about 2 km, and the whole city from about 160 minutes. The network is too
  small to pin down a single growth exponent.
- A model that shares departures at those three levels (a Kalman filter whose rungs run from 5
  minutes to about 21 hours, each shared between camera, site, neighbourhood and city), scored on
  15-minute to 6-hour forecasts against the usual pattern, last value, last week and a per-camera
  ladder.
- A review of its code and choices, which found two faults (filling in the start of long gaps
  wrongly; a network score that left out a strong baseline and mixed camera sets between methods)
  and settled several design choices, such as the day types and how intervals widen.

**Results.** It barely improved single-camera forecasts (a tie with the per-camera ladder), but its
network-level forecast was much better calibrated, and it was better at filling in a site with no
data for a week.

**Issues.**
- Free timescale sizes per camera fitted the data better than the fractal rule, so the fractal tie
  did not earn its place. The spectrum looks like 1/f noise because many fading processes add up,
  not because the mechanism is fractal.
- Its usual pattern knew only weekdays and weekends, so holidays looked like anomalies and the
  intervals were too narrow around them.
- One set of sharing weights for every site made some sites worse when hidden, and filling a
  silent camera from other sites misled it.
- Nothing adapted after training, and some choices were checked on the week they were scored on.

### What the third attempt kept

The third attempt starts again from the data (D2). It keeps what held up: camera-level patterns
with recent levels, the dropout built into the forecast, holidays as weekend days, intervals
corrected as data arrives, a test week kept apart from every choice. It drops what did not: the
fractal tie, and sharing between cameras, which the data here also shows to carry little.

## Quick start

On any system with Python 3.11 or later, from the repository folder:

```bash
python3 -m venv .venv
source .venv/bin/activate              # Windows PowerShell: .venv\Scripts\activate
pip install -r requirements.txt        # numpy, pandas, pyarrow, scipy, scikit-learn
```

The data is not in this repository (see below). Unzip the organisers' data pack so that
`data/DTL_phase2_data/track_b/camera_traffic_5m.parquet` exists. Then:

```bash
D=data/DTL_phase2_data/track_b                 # PowerShell: $D = "data\DTL_phase2_data\track_b"

python reproduce.py $D                          # every test and every result, checked against results/ (about 25 min)
python forecast.py $D --out out                 # forecast the six hours after the data ends
python fill.py $D --out out                     # fill in every bin without a working reading
```

`reproduce.py` runs the four tests and every results script, writes their output to `reproduced/`
and says, for each, whether it is identical to the file in `results/`. It loads the final week
(17–23 Oct) for the final-week tables.

## What is where

```
forecast.py, fill.py      the two commands for new data
load.py, tables.py        reading the data; camera x 5-minute tables, day types, daily profiles, holidays
clean.py                  the cleaning rules: dropout, unusable speed, blind cameras, partial bins, low volume
evaluate.py               the backtest bench: forecasts at every full hour, refitted before each scored day
model.py                  the forecast model: pattern x two levels, weights per camera
step6_intervals.py        the 80% intervals (Step 6); in the top folder because forecast.py uses them
holidays.txt              public holidays, an input
reproduce.py              reruns everything and checks it against results/
analysis/step0..step7/    the analysis, one folder per step (analysis/README.md)
tests/                    the tests and the reader check
results/                  every results output, one file per script
notes/                    decisions, history, roadmap, step guide
archive/                  retired code, kept for the record
```

## Forecasting on new data

```bash
python forecast.py <folder with camera_traffic_5m.parquet> --out out
python forecast.py <new folder> --history data/DTL_phase2_data/track_b --out out     # new folder holds later days only
python forecast.py <folder> --origin "2026-10-16 12:00" --until 2026-10-17 --score   # a past moment, scored against what happened
```

It forecasts the six hours after the data ends (or after `--origin`), per camera and 5-minute bin.
It needs at least 8 days of data before the day of the forecast and takes about a minute. Public
holidays of the days being forecast go into `holidays.txt` first. It writes three files to `out/`:

| File | One row per | Columns |
|---|---|---|
| `forecast_5min.csv` | camera and 5-minute bin (72 bins) | `volume`, `speed`: the underlying traffic. `volume_reported`, `speed_reported`: what the camera will report (differs in a dropout bin). `volume_reported_low`/`_high`, `speed_reported_low`/`_high`: the 80% interval of what the camera will report. `dropout_bin`, `speed_unusable`, `no_history`: flags. `volume_median`, `speed_median`: the camera's median, the scale of the network index; `in_volume_index`, `in_speed_index`: whether the camera counts in that bin's index. |
| `forecast_hourly.csv` | camera and hour ahead (1 to 6) | `volume_reported`, `speed_reported`: the hour's mean over its bins with a forecast (empty if fewer than 6), with `_low` and `_high` (empty unless all 12 bins have a forecast). |
| `forecast_network.csv` | 5-minute bin | `volume_index`, `speed_index` (1 = the cameras' usual level), with `_low` and `_high`. |

The intervals belong to the reported values, not to `volume` and `speed`.

The network index of a bin is the average of `volume / volume_median` (or speed) over the cameras
with `in_volume_index` true in that bin: those that reported in the hour before the forecast, were
first seen at least a day before the day of the forecast, and have a forecast in the bin (for speed,
not the six cameras whose speed is unusable). The backtest scores this index against the readings
of those of its cameras that report at the target time (decision D24; "model alone" in
`results/backtest.txt`); its comparison table restricts it further to cameras where every baseline
has a forecast. With the medians, the index can be rebuilt over any other set of cameras.

A camera first seen (volume) less than a day before the day of the forecast has no pattern of its
own for most of the day and is not in the network index. If it has 12 or more volume readings so
far it is flagged `no_history`: where it has no forecast it gets the network's shape at its own level
(underlying and reported), which is biased if it has been seen for part of a day only, and its
intervals are left empty. The test looks at the first reading only: a camera seen once long ago and
back an hour before the forecast is not flagged. A camera that has sent nothing at all is not in the
files. The forecast starts after the last 5-minute bin in the data, whichever camera sent it.

## Filling in where no camera was working

```bash
python fill.py <folder> --out out                          # every bin without a trusted reading
python fill.py <folder> --from 2026-10-15 --to 2026-10-17 --legs --until 2026-10-17
```

For every camera and 5-minute bin with no row, a dropout bin, a blind spell or a partial bin, it
writes an estimate with an 80% interval and the reason (`out/filled_volume.csv`,
`out/filled_speed.csv`; columns `volume` or `speed`, `_low`, `_high`, `why`,
`hours_since_last_reading`, `hours_to_next_reading`). It uses the camera's pattern and its readings
on both sides of the gap. Speed is filled only where it is missing, and not for the six cameras
whose speed is unusable. `--legs` adds the brief's interpolation baseline for the road legs
(`filled_legs_baseline.csv`); it needs `camera_routing_legs.geojson` and `static/cameras.csv` in the
data folder. It approximates the brief's drive-time position by straight-line distance to the two
end cameras; it is not validated, and hidden cameras show it is far off.

## Tests

```bash
python tests/test_clean.py           # the cleaning rules on made-up data with planted faults (no data needed)
python tests/test_fill.py            # fill.py on made-up data (no data needed)
python tests/test_forecast.py $D     # forecast.py gives the backtest's forecasts and network index, and uses nothing after the origin
python tests/test_backtest.py $D     # the backtest is a real forecast test: four checks
python tests/check_reader.py $D      # pyarrow reads exactly the values the first, hand-written reader read
```

## Running one step

Every script runs from the top folder, for example
`python analysis/step7_results/step7_results.py $D` (add `--final` for the final week).
`analysis/README.md` says what each step folder holds and the decisions each step led to are in
`notes/DECISIONS.md`. Only the `--final` commands load the final week, apart from the first,
descriptive scans in `analysis/step0_scan/` and the reader check, which look at all 27 days without
fitting anything, and `forecast.py` and `fill.py` when run on the pack without `--until`. The
backtest's cache in `cache/` is keyed on the code and a hash of the data, so it is rebuilt by itself
when either changes.

## The data is not in this repository

The data pack's terms say not to redistribute it and to delete it when the process ends. No data
from the pack is committed, and no table or file computed from it (caches, `out/`, `reproduced/`);
`.gitignore` keeps them out. Only summary results are committed (`results/`, `RESULTS.md`).

## On Windows

The commands run in PowerShell with `.venv\Scripts\python` in place of `python`, without activating
anything; the tests and the backtest tables were run that way with Python 3.15, pandas
3.1.1, numpy 2.5.5, pyarrow 26.0.1, scipy 1.18.1 and scikit-learn 1.9.1, with the same output as
in RESULTS.md. The project itself was built in WSL (Ubuntu): `setup_wsl.sh` installs the tools, a
virtual environment at `~/.venvs/dtl`, the libraries and the data, and runs the reader check:

```bash
cd /mnt/c/Users/<you>/Documents/GitHub/DTL-Main-Task
bash setup_wsl.sh                                    # finds the zip in your Windows Downloads folder
bash setup_wsl.sh /path/to/DTL_phase2_problems_data.zip
source ~/.venvs/dtl/bin/activate                     # in every new terminal
```

If git is used from WSL on the same folder, run once inside it: `git config core.fileMode false`.

## Use of AI assistants

The brief asks for this to be stated. The write-up was written by Claude (Anthropic) in conjunction
with me. The code was written by Claude, and I checked it and ran it myself on my own machine. The
models used were Claude Opus 5.5 (reasoning effort medium to extra high) and Claude Fable 5.2 (medium
to high). I directed the work and made the decisions. The work was also audited by separate Claude chats and by ChatGPT (OpenAI; Plus plan, high reasoning, in a ChatGPT
project); their findings led to the final version. What each audit found and what was changed is
in [notes/HISTORY.md](notes/HISTORY.md); the decisions, with the options considered, are in
[notes/DECISIONS.md](notes/DECISIONS.md).
