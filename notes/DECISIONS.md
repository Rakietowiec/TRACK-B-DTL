# Decisions

The decisions that shaped the project, by topic: the question, the options, the evidence, what was
decided and by whom. "Pat" means Pat decided; "on the evidence" means Pat left the choice to the
evidence and Claude made it, open to Pat's overturning. Figures are printed by the script named
next to them; the final results are in [../RESULTS.md](../RESULTS.md). How the methods and code
changed on the way is in [HISTORY.md](HISTORY.md).

## A. Approach

### D1: Treat it as an estimation problem, start from the literature and the data, no neural network
- **Question:** what kind of problem is this, and what kind of model?
- **Options:** an optimisation framing; whatever the literature favours; a graph neural network.
- **Evidence:** the strong methods for this kind of estimation are optimisations in practice (Kalman
  smoothing, regularised regression, low-rank completion). Published graph-network benchmarks use
  hundreds of sensors over months; here there are 50 cameras, 20 training days (two or three of
  each day type), and departures that cameras share little (`step1_space.py`, `step1_remainder.py`).
- **Decision:** frame the model as an optimisation, provided that stays among the best methods; see
  how the problem is handled in research and industry and scan the data before defining anything;
  no neural network. Boosted trees are run as an outside check (D21).
- **By:** Pat.

### D2: Start again from scratch
- **Question:** build on the two earlier attempts (README, "Two earlier attempts") or start again?
- **Decision:** start again; their code and ideas are not reused while building, so that they do not
  bias the decisions. What they showed is described in the README.
- **By:** Pat.

### D3: Standard libraries
- **Decision:** use the libraries one would use without an AI assistant: pandas with pyarrow for the
  data, scipy, scikit-learn for the model's robust and penalised fits and the boosted-trees check.
  The hand-written Parquet reader of the first scan is retired (`archive/`); `tests/check_reader.py`
  confirms that pyarrow reads exactly the same values.
- **By:** Pat.

### D4: How the work is done
- **Decision:** Pat makes the decisions; Claude proposes options with evidence. Work in WSL on
  Windows, on one `main` branch, each change its own commit.
- **By:** Pat.

### D5: Terms the brief leaves open
- **Question:** the brief does not define "network-level traffic", the forecast resolution or the
  score. Ask the organisers or choose?
- **Decision:** choose a reasonable option for each and say so in the write-up (D8, D18, D24).
- **By:** Pat.

## B. What the data means

### D6: Volume means vehicles, not pedestrians
- **Evidence:** the brief speaks of traffic and "vehicle counts by class" and never of pedestrians;
  the data counts `person` among the classes.
- **Decision:** volume is the sum over car, motorcycle, rickshaw, bus, truck, minivan, bicycle and
  others; pedestrians are left out. The write-up states the definition.
- **By:** Pat.

### D7: Each camera relative to itself
- **Options:** each camera relative to its own typical value; km/h with the calibration factors;
  each camera's scale as an unknown of the model.
- **Evidence:** camera speeds sit on very different scales (medians 0.5 to 56.5 km/h,
  `scan_traffic.py`); only 13 of the 229 listed cameras have a calibration factor
  (`scan_static.py`); `vehicles` counts tracked objects at different rates per camera
  (`step1_counts.py`).
- **Decision:** forecasting works in each camera's own units, scored as a share of its median.
- **By:** Pat.

### D8: Forecast what each camera will report, and the traffic underneath
- **Evidence:** the organisers will compare forecasts with what the cameras report on later days.
  Twenty cameras report about 5% of their traffic in every third bin (D10).
- **Decision:** two outputs per camera: what the camera will report (the scored target), and the
  underlying traffic (for the network level and filling in).
- **By:** Pat.

### D9: Public holidays follow the weekend pattern; the list is the central government's
- **Evidence (`step2_calendar.py`):** on 2 Oct (a Friday holiday) the distance from each pattern,
  speed / volume: weekday 14.7% / 17.3%, Saturday 12.8% / 15.2%, Sunday 11.7% / 11.8%, the average of
  Saturday and Sunday 10.8% / 11.6%. Ordinary Fridays are closest to the weekday pattern, so the
  check tells days apart. One holiday is thin evidence, and Sunday alone does almost as well.
- **Decision:** a holiday takes the weekend pattern (the average of Saturday and Sunday) and is left
  out of pattern fitting. `holidays.txt` holds the central government's compulsory holidays from
  October 2026 (2 Oct, 20 Oct, 8 Nov, 24 Nov, 25 Dec); state holidays are not added.
- **By:** Pat.

## C. Cleaning: what to trust

### D10: The dropout is detected automatically and built into the forecast
- **Evidence (`step2_dropout.py`):** the live rule flags all 20 affected cameras, a median of 1.2
  hours after the onset (at most 1.5), with 34 camera-hours of false alarms, all on CAM-127. Dropout
  bins read a median of 4.9% of the two bins before.
- **Decision:** a rule finds the affected cameras and the onset from the data alone; the dropout is
  on for a camera once three of the bins in its last two hours are flagged. The cameras with the
  dropout form a "family", recorded for every breakdown. What the camera will report in a dropout
  bin is the forecast times the camera's dropout factor: the median over its flagged bins of the
  last three days (else the cameras' median, else 5%), because the share crept up through the period.
- **By:** Pat (detect it, model it, use it as the example of a sensor change); thresholds on the evidence.

### D11: Six cameras' speed is not traffic speed
- **Evidence (`step2_speed.py`):** CAM-088, 150, 089 and 226 read under 1 km/h in 55-81% of their
  readings; CAM-144 and 080 carry no speed in 34-69% of bins with 20 or more vehicles. The next
  cameras are far below either line.
- **Decision:** `clean.unusable_speed` (over 30% of readings under 1 km/h, or over 10% of busy bins
  without a speed), judged on two weeks or more. Those cameras' speed is not used as evidence (not in
  patterns of others, the speed index or fill-in) but is still forecast and reported apart.
- **By:** Pat.

### D12: A camera that reports while seeing almost nothing is treated as not reporting
- **Evidence (`step2_blind.py`):** blind cameras read under 1% of expected volume; thresholds of 2% and
  5% flag the same four spells (14.2 camera-hours); 10% starts flagging partial losses.
- **Decision:** `clean.detect_blind`: on when the last 45 minutes hold under 5% of the expected
  volume, off at the first bin that clearly sees traffic; flagged bins count as not reported.
- **By:** Pat (a rule, with the threshold set from the data).

### D13: Gaps stay gaps; the bins next to them are partial
- **Evidence (`step2_gaps.py`):** the bin before a gap holds about 70% of the usual volume and the one
  after about 80-90%; two bins away it is back to normal.
- **Decision:** nothing is filled in cleaning; bins right before and after a gap are masked for
  volume where enough traffic is expected (live, only the bin after).
- **By:** on the evidence.

### D14: Sustained low volume is flagged and left out of pattern fitting
- **Evidence (`step2_low.py`):** windows under half the pattern are far more common than windows over
  double it; patterns fitted without them are better for several cameras. They are not one kind of
  event (camera type, roadworks, real low traffic).
- **Decision:** `clean.detect_low` flags a camera under 0.5 of its pattern over 45 minutes; flagged
  bins are left out when patterns are fitted and kept everywhere else.
- **By:** Pat (direction); threshold on the evidence.

### D15: No spike rule; a robust cost
- **Evidence:** spikes are rare and mostly on the cameras of D11; what remains has heavy tails
  (`step1_remainder.py`).
- **Decision:** no spike rule. The model's fits use Huber's cost, and intervals come from observed
  error quantiles, not a normal distribution.
- **By:** on the evidence.

### D16: The past is cleaned with hindsight; the latest bins only with live rules
- **Decision:** patterns and fits use the hindsight flags; at the moment of a forecast the newest
  bins carry only what the live rules can know, and the backtest reproduces exactly that.
- **By:** on the evidence.

## D. Evaluation

### D17: The last week is the final test, scored with frozen code
- **Decision:** train and backtest on 27 Sep-16 Oct; score 17-23 Oct only with frozen code. Only the
  first descriptive scans and the reader check looked at those days before. Nothing is tuned on it.
- **What happened:** the final week was run three times, each time with the code frozen: first; then
  after a review of the whole code on the training weeks found faults; then after two independent
  audits (a separate Claude check and ChatGPT) found faults in the outputs and the scoring. No fix
  came from the final week; between the second and third runs the model's forecasts are identical.
  The model's volume error at 1, 3, 6 hours moved from 7.9 / 11.1 / 11.8% to 7.8 / 11.0 / 11.7% and
  7.9 / 11.0 / 11.8%; speed from 6.6 / 9.5 / 10.5% to 6.6 / 9.4 / 10.5% in the third (`RESULTS.md`).
- **By:** Pat.

### D18: The backtest
- **Decision:** a forecast at every full hour of 4-16 Oct (13 days, 312 origins) for the next six hours;
  everything refitted before each scored day on earlier days only; the scored day cleaned with live
  rules and shown only up to the forecast (`evaluate.py`, checked by `tests/test_backtest.py`). Each
  hour ahead is scored on its own, on the hour's mean of what the camera reports, as mean absolute
  error over the camera's first-week median, averaged over cameras, every method on the same
  5-minute bins. Differences between methods are judged day by day with their standard error.
- **By:** Pat.

### D19: What the results report
- **Decision:** `step7_results.py` gives the headline: model, pattern, last week and last value (as
  reported and cleaned) on the same targets; mean over cameras, median camera and pooled; cameras
  with few scored hours and the D11 cameras apart; speed also without CAM-125; network level.
  `step7_cameras.py` gives every camera.
- **By:** Pat.

## E. The model

### D20: The pattern is three day types
- **Options:** three day types (Mon-Fri, Sat, Sun); seven days; one pattern; a continuous weekly curve.
- **Evidence:** on 13 scored days the weekly curve and the day types are level for speed (8.1% on
  hourly means; `step3_baselines.py`); the curve's earlier lead was all on Saturday, where the history
  holds one or two days, and for volume the curve was fragile (`step2_weekly.py`).
- **Decision:** three day types for both variables, each an average per 5-minute slot smoothed over
  15 minutes; holidays as weekend days (D9). The evening speed step sits inside the profile; no
  separate dusk term.
- **By:** Pat.

### D21: The forecast: pattern times two levels, weights per camera
- **Options:** levels over the last 1, 3, 12 and 24 hours; a shared term per family; common, family or
  per-camera weights; least squares, Huber or median fit; boosted trees.
- **Evidence (`step4_levels.py`, hourly means of what cameras report):** the 1-hour and 24-hour levels
  help; the family term and the 3- and 12-hour levels add next to nothing; weights per camera beat
  common ones, more for speed; Huber's cost helps a little; boosted trees on the same inputs are no
  better.
- **Decision:** forecast = pattern x (1 + shift + b x (1-hour level - 1) + c x (24-hour level - 1)),
  per hour ahead. Shift, b and c are fitted on the history (every past full hour treated as if a
  forecast had been made there), first common to all cameras, then a correction per camera held
  close to the common values, with Huber's cost.
- **By:** Pat ("try camera specific").

### D22: Drift is responded to, not detected
- **Question:** CAM-125's speed changed regime partway through. Add a rule for drifting cameras?
- **Decision:** no new rule. The daily refit, the 24-hour level, the three-day dropout factor and the
  seven-day interval correction follow a change; the dropout is the one change detected as such. A
  monitor on forecast errors and interval coverage is named as the next step and was not built.
- **By:** Pat.

## F. Uncertainty

### D23: 80% intervals from past errors, corrected as data arrives
- **Evidence (`step6_intervals.py`, backtest):** ends from past errors per camera and time of day cover
  74% of hourly means; with the correction from the last seven days, 78-80%.
- **Decision:** ends are the 10th and 90th percentiles of the model's past errors relative to the
  forecast, per camera, hour ahead and six-hour block; dropout bins and the D11 cameras in groups of
  their own; one correction per camera and hour ahead from what the last seven days' intervals missed
  by; 0 <= low <= high. The network index has intervals from its own past errors.
- **By:** Pat asked for it to be checked; confirmed on the evidence.

## G. Network level

### D24: The network index: cameras that reported in the hour before the forecast
- **Evidence:** `step3_index.py` compared definitions of a network number. Both audits found that an
  index over every camera with a forecast (dark ones included) was not the number that was scored.
- **Decision:** the average of underlying forecast / camera median over the cameras that reported in
  the hour before the forecast and were first seen at least a day before the forecast day (for speed,
  not the D11 cameras). `forecast.py` writes exactly this index with each camera's median, and the
  backtest scores it against the readings of those of its cameras that report at the target time.
- **By:** Pat (option 1 of three).

## H. Filling in

### D25: Fill in from the camera's own pattern and its readings on both sides of the gap
- **Evidence (`step5_fillin.py`, `step5_gaps.py`):** hiding a camera for a day, the brief's leg
  interpolation is 52% off and the camera's own pattern 12%; other cameras add 0.1-0.2 points at most.
  For hidden stretches, the estimate from both sides beats the pattern, the side before only and a
  straight line in time (`results/fill_gaps.txt`). `step5_leakage.py` finds the test does not flatter it.
- **Decision:** `fill.py` estimates every bin without a trusted reading as pattern x (1 + wb x (level
  before - 1) + wa x (level after - 1)), with weights by the hours to the readings on each side, fitted
  on gaps made in the data. For roads that never had a camera, only the brief's baseline is given
  (approximated by straight-line distance), labelled as not validated; nothing tested does better.
- **By:** Pat; design on the evidence.

## I. The hand-in

### D26: How the hand-in is organised
- **Decision:** code in `analysis/step0..step7` and `tests/`, the shared code and the two commands in
  the top folder; `results/` (one file per script) and `reproduce.py`, which reruns everything and
  checks it; a per-camera table; the notes in `notes/`; the write-up as a PDF; the forecast files stay
  out (computed from the data).
- **By:** Pat.
