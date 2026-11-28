# Track B: filling in and forecasting city traffic from 50 cameras

Digital Talent Lab, phase 2. Written by Claude (Anthropic) in conjunction with Pat.

Every modelling choice was made on the training weeks (27 Sep–16 Oct) with a backtest. The final
week (17–23 Oct) was looked at only by the first descriptive scans of all 27 days, and was scored
with frozen code (section 6). Every number is printed by a script in the repository, named in
brackets; the full tables are in `RESULTS.md` and `results/`.

## 1. What the data is, and what had to be settled before modelling

Fifty cameras report vehicles and average speed every 5 minutes. Four things about the data
shaped everything after:

- **Speed is on a different scale at every camera** (raw camera speed; camera medians from 0.5
  to 56.5 km/h over the 27 days, `scan_traffic.py`). We work relative to each camera's own usual
  value. A camera's speed is the mean of its vehicle classes' speeds, weighted by each class's
  vehicle count. Six cameras' speed does not behave like traffic speed at all; it is still
  forecast, but kept out of the speed tables and the speed index.
- **From 5 Oct, 20 cameras report about 5% of their traffic in every third bin** (a "dropout").
  We forecast two things per camera: the underlying traffic, and what the camera will report
  (our target, since the brief does not say what is scored).
- **A missing row is not zero traffic, and a camera can report while seeing almost nothing.**
  Automatic rules flag dropout bins, blind spells, partial bins next to gaps and sustained low
  volume, each in a form that uses only the past (for the latest bins) and a form with
  hindsight (for history); `test_clean.py` tests them on planted faults.
- **Cameras agree weakly, and by camera family (with or without the dropout).** What cameras
  share is 3–5% of a camera's variance and, on ordinary weekdays, is gone within three hours;
  on our road graph we found little further link with distance (`step1_remainder.py`,
  `step1_space.py`).

## 2. The model

For each camera and each of the six hours ahead, the underlying forecast (before the dropout
adjustment below) is:

    forecast = pattern × (1 + shift + b × (level of the last hour − 1) + c × (level of the last day − 1))

- **Pattern:** the camera's usual value for that 5-minute slot on that kind of day (Mon–Fri,
  Sat, Sun; public holidays as weekend days), refitted every day.
- **Levels:** the camera's readings over the last hour and the last 24 hours, divided by its
  pattern over the same bins.
- **Weights (shift, b, c):** fitted per hour ahead on the history, treating every past full hour
  as if a forecast had been made there; first common to all cameras, then a correction per camera
  held close to the common values, with a robust cost.
- **What the camera will report:** the forecast times the camera's dropout factor in the bins
  where its dropout falls, if its dropout is on when the forecast is made.
- **Uncertainty:** an 80% interval from the residuals of that fit, per camera, hour ahead and time
  of day, corrected by how the model's actual forecasts missed over the last seven days.
- **Network level:** the average of underlying forecast / camera median over the cameras that
  reported in the hour before the forecast (and were first seen at least a day before), with
  intervals from that number's own residuals. The full index is never observed, so the backtest
  scores it against the clean readings of those of its cameras that report at the target time;
  comparisons with the baselines also keep only cameras that every method forecasts
  (`test_forecast.py` checks that the command writes the index the backtest scores).
- **Filling in:** a bin without a working reading is estimated as the pattern times the
  camera's levels on both sides of the gap, each weighted by how many hours away its readings
  are; far from any reading it is the pattern alone. A single missing bin between two readings
  is the pattern times the level of the readings within 10 minutes.

Each piece was kept only if it helped in the backtest (`step4_levels.py`). Left out: a term
shared by the camera family, levels over 3 and 12 hours (under 0.1 point for speed) and a
continuous weekly curve in place of day types. Boosted trees on the same inputs did not beat
the formula.

## 3. How it was evaluated

The backtest simulates the organisers' test as we read the brief, which does not give the
scoring (`evaluate.py`): a forecast at every full hour of 4–16 Oct (13 days, 312 origins) for the
next six hours. Before each scored day everything is refitted on earlier days only; the scored
day is cleaned with the past-only rules and shown to the model only up to the moment of the
forecast. `test_backtest.py` checks that nothing later gets in: a forecast rebuilt from a table
cut off at the origin equals the backtest's. Error is the mean absolute error of the hour's mean,
as a share of the camera's median, averaged over cameras; within an hour every method is averaged
over the same 5-minute bins. The model's pieces were chosen on these same 13 days, so the
backtest flatters it somewhat; the final week is the fair number.

## 4. Results on the backtest

Hourly means of what the cameras report, error in % (`step7_results.py`; 44 cameras for volume,
39 for speed, the same targets for every row):

| | Volume 1 h | 3 h | 6 h | Speed 1 h | 3 h | 6 h |
|---|---|---|---|---|---|---|
| Last value, as reported | 28.0 | 39.5 | 52.6 | 12.4 | 21.9 | 34.2 |
| Last value, cleaned | 12.4 | 28.1 | 45.6 | 12.4 | 21.9 | 34.2 |
| Same slot last week | 14.5 | 14.6 | 14.6 | 9.7 | 9.7 | 9.6 |
| Pattern | 8.1 | 8.1 | 8.2 | 8.1 | 8.0 | 8.0 |
| **Model** | **6.5** | **7.8** | **8.1** | **5.8** | **6.9** | **7.2** |

"Cleaned" takes the latest reading that is not a faulty bin. "Last week" is hurt by the dropout
starting inside the period; on the cameras without it, it is 9.7% against the pattern's 7.7%
(volume).

- **Where it beats the baselines:** at every hour against last value and last week; against the
  pattern one hour ahead (above). For speed the lead lasts six hours, but beyond two hours it is
  mostly one camera: without CAM-125, 6.8% to 6.4% at three hours and 6.6% at six.
- **Where it doesn't:** for volume beyond three hours the model offers little over the pattern
  (8.1% against 8.2% at six hours), and at three hours it is better than the pattern by 0.1 point or more on
  only 23 of 44 cameras. On cameras where every method has a forecast, the volume index gains
  at one and two hours (3.3% to 2.7%, 3.4% to 3.2%), the speed index at every hour (3.4% to 2.2%,
  3.2% at six). The written index, over all its cameras: volume 2.6 / 3.2 / 3.2%, speed 2.1 /
  2.8 / 3.1% at 1, 3, 6 hours.
- **By time of day** (volume, one hour ahead): nights 5.0% to 3.4%, afternoons 10.1% to 8.0%.
  **Weekends** are harder (speed, one hour ahead: 6.8% against 5.5% on weekdays).
- **By camera:** the median camera is at 4.6% (volume) and 5.2% (speed) one hour ahead; every
  camera is in `step7_cameras.py` (RESULTS.md section 6).
- **Intervals** (`step6_intervals.py`): 78–80% of readings fall inside the 80% intervals, and
  eight cameras in ten are covered between 75% and 83% of the time; the network index's intervals hold 76–83%.
- **Filling in, against the brief's baseline** (`step5_fillin.py`): hiding one of the 20 cameras
  that lie on a road leg for a day and estimating its speed, interpolation along the leg is 52%
  off, the camera's own pattern 12%. The brief interpolates by drive time, which the data does
  not give; ours uses straight-line distance to the end cameras.
- **Filling in gaps** (`step5_gaps.py`, hidden stretches of real readings): a hidden hour is
  filled at 6.3% (volume) and 5.3% (speed), against 9.7% and 7.6% for the pattern; six hidden
  hours at 8.3% and 6.5% against 9.6% and 7.6%, where a straight line in time is 20% and 14%
  off. A single missing bin: 9.0–10.5% (volume), 7.8–8.4% (speed). The 80% intervals hold
  79–81% (volume) and 75–77% (speed). Rebuilding the patterns without the hidden readings, or
  fitting without the test days, changed no pooled volume error and speed errors by at most 0.09
  points (`step5_leakage.py`).

## 5. Where it fails, and how it keeps learning

- **A kind of day with almost no history.** The first Sunday and Saturday scored (4 and 10 Oct)
  are the worst days for speed (pattern 10.7% and 11.2% at three hours, 6.9–8.4% on the others)
  and two of the four worst for volume, with 5 Oct, when the dropout began, and 16 Oct, which we
  cannot explain (`step3_baselines.py`). On 4 and 10 Oct the volume intervals cover 59% and 67%.
- **Cameras that come back changed.** Four cameras were silent for about 12 days and returned
  with a dropout they did not have before; on their scored hours the forecast of what they
  report is 12% off one hour ahead and 25% at six hours.
- **A dropout that starts after the forecast is made** cannot be foreseen: on its first day
  only 47% of its bins were forecast as such six hours ahead, and 94–100% on every later day.
- **Roads that never had a camera.** This is a camera-level model. Only the interpolation
  baseline applies there, and where it can be tested it is far off, because camera speeds are on
  different scales. We found nothing testable that does better and do not claim to.
- **Drift: responded to, rarely detected.** Patterns and weights are refitted every day; the
  24-hour level follows a camera whose behaviour shifts; the dropout factor follows the last
  three days and the interval correction the last seven. Only the dropout is detected as such:
  the live rule flagged all 20 cameras, a median of 1.2 hours after the onset, with 34
  camera-hours of false alarms on one camera (`step2_dropout.py`). Nothing detects a camera whose
  level has left its pattern for days, or a week unlike the history.

## 6. The final week (17–23 Oct)

The final week was run three times with frozen code: first; then after a review of the code on
the training weeks; then after two independent audits (D17); no fix was chosen by looking at
it. The second and third runs have identical model forecasts; the scoring and the network index
changed. Model volume error: 7.9 / 11.1 / 11.8%, 7.8 / 11.0 / 11.7%, now 7.9 / 11.0 / 11.8%; speed
6.6 / 9.5 / 10.5% twice, now 6.6 / 9.4 / 10.5%. The fill-in command was built after the first run and tested on training weeks.

Hourly means of what the cameras report, error in % (`step7_results.py --final`,
`step6_intervals.py --final`; 43 cameras for volume, 37 for speed):

| | Volume 1 h | 3 h | 6 h | Speed 1 h | 3 h | 6 h |
|---|---|---|---|---|---|---|
| Last value, as reported | 28.8 | 38.8 | 50.0 | 11.4 | 19.9 | 30.9 |
| Last value, cleaned | 11.9 | 26.3 | 42.0 | 11.4 | 19.9 | 30.9 |
| Same slot last week | 14.4 | 14.4 | 14.5 | 12.4 | 12.5 | 12.6 |
| Pattern | 12.1 | 12.1 | 12.2 | 11.3 | 11.3 | 11.4 |
| **Model** | **7.9** | **11.0** | **11.8** | **6.6** | **9.4** | **10.5** |

On all cameras with 72 or more scored hours (47 for volume, 42 with usable speed), the model is
at 8.1 / 11.5 / 12.4% (volume) and 7.2 / 10.0 / 11.0% (speed).

- **The week was unlike the training weeks.** The pattern alone is half as far off again as on
  the backtest (volume 8.1% to 12.1%), on weekdays above all (volume 7.6% to 12.5%, speed 7.4%
  to 12.4%), and its error on the network index was about 8% where it had been 3%. The week holds
  Dussehra (20 Oct); we have not shown that the festival is the cause.
- **The model kept its lead on the mean over cameras at every hour**; one hour ahead its error
  rose from 6.5% on the backtest to 7.9% (volume) and from 5.8% to 6.6% (speed). Three hours ahead it beat
  the pattern by 0.1 point or more on 41 of 47 cameras for volume and 41 of 42 for speed. On the
  holiday: 7.8% against the pattern's 13.6% one hour ahead (volume).
- **Beyond four hours the volume advantage largely disappears.** At six hours the model beats the pattern on 22
  of 47 cameras and loses on 18 (`step7_cameras.py --final`); the median camera loses at five and
  six hours (10.3%, 10.8% against 10.0%, 10.1%); on the volume index the two are level (7.9%). The
  written index: volume 5.3 / 7.9 / 8.5%, speed 3.1 / 5.4 / 6.3% at 1, 3, 6 hours.
- **The intervals were too narrow for this week**: the 80% intervals covered 70–76% of hourly
  means and 75–78% of 5-minute readings; without the correction from the last seven days,
  61–71%. The correction caught up over the week (60% on 18 Oct, 77% on 22 Oct, 93% on 23 Oct)
  but always some days behind. The network index's intervals, which have no such correction,
  covered 50–54% (volume) and 56–63% (speed) of hourly means.

## 7. What we would do next

- **Notice drift:** watch each camera's forecast errors and interval coverage, and say when a
  camera or the whole network has left its pattern.
- **Intervals that react faster:** a correction that follows the last day or two, also for the
  network index.
- **A level over several days**, so that a week-long shift reaches the forecasts three to six
  hours ahead; to be tested on new data, not on this final week.
- **More history** (two or three examples of each kind of day; festival weeks need a year), and
  **speeds on one scale**, which roads without a camera need: only 13 of the 229 listed cameras
  have a calibration factor (`scan_static.py`).

## 8. Use of AI

This write-up was written by Claude (Anthropic) in conjunction with me. The code was written by
Claude, and I checked it and ran it myself on my own machine. The models used were Claude Opus 5.5
(reasoning effort medium to extra high) and Claude Fable 5.2 (medium to high). I directed the work
and made the decisions, some by leaving the choice to the evidence (`notes/DECISIONS.md`). The work
was also audited by separate Claude chats and by ChatGPT (OpenAI; Plus plan, high reasoning, in a
ChatGPT project); their findings led to the final version (`notes/HISTORY.md`).
