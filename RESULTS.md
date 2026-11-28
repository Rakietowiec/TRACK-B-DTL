# Results

Every table below is the printed output of a script in this repository, pasted without editing,
from the code as handed in. The same outputs are in `results/`, one
file per script; `python reproduce.py data/DTL_phase2_data/track_b` reruns them all and checks them.
Errors are mean absolute errors as a share of the camera's median, in %, unless a table says
otherwise; "1 h" to "6 h" are hours ahead.

| Section | What it shows | Script |
|---|---|---|
| 1 | Forecasts on the backtest (4-16 Oct): model against last value, last week and the pattern, with breakdowns | `analysis/step7_results/step7_results.py` |
| 2 | The same on the final week (17-23 Oct), scored only with frozen code; before that, seen only by the first descriptive scans | `step7_results.py --final` |
| 3 | The 80% intervals: coverage and width, backtest and final week | `step6_intervals.py`, `--final` |
| 4 | Filling in: hidden stretches and single bins; whether that test lets information in; hidden cameras against the brief's leg baseline | `analysis/step5_fill_in/`: `step5_gaps.py`, `step5_leakage.py`, `step5_fillin.py` |
| 5 | The baselines in detail, and how often the dropout forecast is right | `analysis/step3_evaluation/step3_baselines.py` |
| 6 | Every camera: pattern and model at 1, 3, 6 hours, backtest and final week | `analysis/step7_results/step7_cameras.py`, `--final` |

How to read the tables: "reported" is what the camera sends, dropout bins included; cameras that
report nothing on the scored days, or only a few hours, are named and shown apart; speed tables
leave out the cameras whose speed is unusable (D11) unless they say otherwise.

The final week was run three times, each time on frozen code: first; then after a review of the
whole code on the training weeks; then after two independent audits. Their fixes are listed in
`notes/HISTORY.md` (D17 in `notes/DECISIONS.md`); none was chosen by looking at the final week.
The tables in sections 2 and 3 are from the third run, printed again after the network score of the
model alone was added and after the code was organised in folders, with identical output apart from
those network rows. The model's point forecasts for the final week are the same in the second and
third runs; what changed is how the tables are computed (each method averaged over the same
5-minute bins within an hour) and the network index (over the cameras that reported in the hour
before the forecast, D24). The model's volume error was 7.9 / 11.1 / 11.8% (1, 3, 6 hours) in the
first run, 7.8 / 11.0 / 11.7% in the second, and is 7.9 / 11.0 / 11.8% in the third; speed was
6.6 / 9.5 / 10.5% in the first two and is 6.6 / 9.4 / 10.5%.

## 1. Forecasts on the backtest, 4-16 Oct

```text
scored days 04 Oct to 16 Oct, forecasts at every full hour (312). Hourly means of what the cameras report; error = mean absolute error / camera median, %.


########## volume
cameras: 50 in the group; 2 report nothing on the scored days (CAM-143, CAM-144); 4 have fewer than 72 scored hours (CAM-170 34, CAM-172 34, CAM-174 34, CAM-175 34) and are shown apart; 44 in the tables below (median 310 scored hours).

=== 1. All five on the same targets (76435 camera-hours, 44 cameras; 96% of the model's targets on these cameras)

mean over cameras
                  1 h   2 h   3 h   4 h   5 h   6 h
last value, raw  28.0  33.9  39.5  44.6  48.9  52.6
last value       12.4  20.6  28.1  35.0  40.8  45.6
last week, raw   14.5  14.5  14.6  14.6  14.6  14.6
pattern           8.1   8.1   8.1   8.1   8.2   8.2
model             6.5   7.4   7.8   7.9   8.0   8.1

median camera
                  1 h   2 h   3 h   4 h   5 h   6 h
last value, raw  14.3  25.0  34.7  44.0  49.8  51.7
last value        9.5  17.7  25.3  32.1  37.5  41.4
last week, raw   13.1  13.1  13.1  13.1  13.1  13.1
pattern           5.9   6.0   6.0   6.0   6.0   6.0
model             4.6   5.5   5.7   5.9   5.9   6.0

all targets pooled
                  1 h   2 h   3 h   4 h   5 h   6 h
last value, raw  26.9  33.0  38.6  43.7  48.2  51.7
last value       12.0  20.2  27.6  34.4  40.2  44.8
last week, raw   14.1  14.1  14.1  14.1  14.1  14.1
pattern           7.8   7.8   7.9   7.9   7.9   8.0
model             6.2   7.1   7.5   7.6   7.7   7.8

=== 2. The model against the pattern on all the model's targets (44 cameras)

pattern and model
                 1 h  2 h  3 h  4 h  5 h  6 h
pattern, mean    8.2  8.2  8.2  8.2  8.3  8.3
model, mean      6.5  7.5  7.8  8.0  8.1  8.1
pattern, median  6.0  6.0  6.0  6.0  6.1  6.2
model, median    4.8  5.5  5.8  5.9  6.0  6.1
pattern, pooled  8.1  8.1  8.1  8.1  8.1  8.2
model, pooled    6.4  7.4  7.7  7.8  7.9  8.0

the 4 cameras with few scored hours, mean over them
          1 h   2 h   3 h   4 h   5 h   6 h
pattern  19.1  20.1  21.2  22.8  24.7  26.4
model    12.1  16.1  18.6  20.9  23.3  24.9

  3 hours ahead, pattern -> model. Easiest cameras: CAM-185 3.1->3.0  CAM-090 3.0->3.0  CAM-227 3.7->3.7  CAM-154 3.9->3.8  CAM-001 4.4->4.2
  hardest: CAM-226 14.2->14.4  CAM-125 17.4->15.6  CAM-150 24.1->21.8  CAM-080 26.4->26.4  CAM-127 27.8->27.3
  the model is better than the pattern by 0.1+ points on 23 of 44 cameras, worse on 5

=== 3. Breakdowns (model against pattern, mean over cameras)

by time of day and day of week of the hour forecast
                   1 h   2 h   3 h   4 h   5 h   6 h
00-06 h: pattern   5.0   4.8   4.7   4.6   4.6   4.6
00-06 h: model     3.4   4.2   4.4   4.5   4.5   4.5
06-12 h: pattern   9.3   9.3   9.3   9.3   9.3   9.3
06-12 h: model     7.9   9.0   9.1   9.2   9.2   9.2
12-18 h: pattern  10.1  10.1  10.1  10.1  10.1  10.1
12-18 h: model     8.0   8.9   9.4   9.6   9.8   9.9
18-24 h: pattern   8.3   8.5   8.7   8.8   8.9   9.0
18-24 h: model     6.6   7.8   8.2   8.5   8.6   8.7
Mon-Fri: pattern   7.6   7.6   7.7   7.7   7.8   7.8
Mon-Fri: model     6.1   7.0   7.3   7.5   7.5   7.6
Sat-Sun: pattern  10.2  10.1  10.0   9.9  10.0  10.0
Sat-Sun: model     7.7   9.1   9.7   9.8   9.9  10.0

by camera family
                                        1 h  2 h  3 h  4 h  5 h  6 h
cameras with the dropout (16): pattern  8.9  9.0  9.0  9.1  9.2  9.3
cameras with the dropout (16): model    6.8  8.0  8.5  8.7  8.8  9.0
cameras without (28): pattern           7.7  7.7  7.7  7.7  7.7  7.8
cameras without (28): model             6.3  7.2  7.4  7.5  7.6  7.7

=== 4. Last week against the pattern, where the dropout does not decide it

mean over cameras
                                             1 h  2 h  3 h   4 h   5 h   6 h
cameras without the dropout: last week, raw  9.7  9.7  9.7   9.7   9.7   9.7
cameras without the dropout: pattern         7.7  7.7  7.7   7.8   7.8   7.8
13-16 Oct, the same cameras: last week, raw  9.8  9.9  9.9  10.0  10.1  10.2
13-16 Oct, the same cameras: pattern         7.8  7.8  7.9   8.0   8.0   8.1

=== 5. The dropout factor: first rule (median over all history) against the last three days (model.dropout_factor)

pattern, cameras with the dropout, mean over cameras
                 1 h  2 h  3 h  4 h  5 h  6 h
first rule       9.0  9.1  9.1  9.2  9.2  9.3
last three days  8.9  9.0  9.0  9.1  9.2  9.3

the same on 4-5 Oct
                  1 h   2 h   3 h   4 h   5 h   6 h
first rule       14.5  14.8  15.0  15.2  15.5  15.8
last three days  14.1  14.4  14.6  14.9  15.3  15.7


########## speed, cameras with usable speed (D11)
cameras: 44 in the group; 1 report nothing on the scored days (CAM-143); 4 have fewer than 72 scored hours (CAM-170 34, CAM-172 33, CAM-174 34, CAM-175 34) and are shown apart; 39 in the tables below (median 310 scored hours).

=== 1. All five on the same targets (67097 camera-hours, 39 cameras; 96% of the model's targets on these cameras)

mean over cameras
                  1 h   2 h   3 h   4 h   5 h   6 h
last value, raw  12.4  17.1  21.9  26.3  30.4  34.2
last value       12.4  17.1  21.9  26.3  30.4  34.2
last week, raw    9.7   9.7   9.7   9.7   9.7   9.6
pattern           8.1   8.0   8.0   8.0   8.0   8.0
model             5.8   6.6   6.9   7.1   7.1   7.2

median camera
                  1 h   2 h   3 h   4 h   5 h   6 h
last value, raw  11.4  16.3  21.2  25.2  30.8  33.4
last value       11.4  16.3  21.2  25.2  30.8  33.4
last week, raw    7.6   7.4   7.4   7.4   7.4   7.4
pattern           6.7   6.7   6.7   6.7   6.7   6.7
model             5.2   5.7   5.8   6.0   6.0   5.9

all targets pooled
                  1 h   2 h   3 h   4 h   5 h   6 h
last value, raw  12.0  16.8  21.7  26.2  30.4  34.3
last value       12.0  16.8  21.7  26.2  30.4  34.3
last week, raw    9.6   9.6   9.6   9.6   9.6   9.6
pattern           8.0   8.0   8.0   8.0   8.0   8.0
model             5.7   6.5   6.8   7.0   7.1   7.1

=== 2. The model against the pattern on all the model's targets (39 cameras)

pattern and model
                               1 h  2 h  3 h  4 h  5 h  6 h
pattern, mean                  8.0  8.0  8.1  8.1  8.1  8.1
model, mean                    5.8  6.6  6.9  7.1  7.2  7.3
pattern, median                6.6  6.6  6.6  6.6  6.6  6.6
model, median                  5.2  5.7  5.9  5.9  6.0  5.9
pattern, pooled                8.0  8.0  8.0  8.0  8.0  8.1
model, pooled                  5.7  6.5  6.9  7.1  7.2  7.2
pattern, mean without CAM-125  6.8  6.8  6.8  6.8  6.8  6.8
model, mean without CAM-125    5.6  6.3  6.4  6.5  6.6  6.6

the 4 cameras with few scored hours, mean over them
          1 h   2 h   3 h   4 h   5 h   6 h
pattern  10.4  10.4  10.4  10.4  10.4  10.4
model     9.8   9.5  10.2  10.6  10.7  10.6

  3 hours ahead, pattern -> model. Easiest cameras: CAM-185 3.2->3.2  CAM-154 3.3->3.2  CAM-016 4.0->3.8  CAM-165 4.2->4.2  CAM-151 4.4->4.3
  hardest: CAM-194 9.7->9.4  CAM-002 10.4->10.1  CAM-027 10.7->10.8  CAM-127 11.9->12.3  CAM-125 56.3->26.8
  the model is better than the pattern by 0.1+ points on 26 of 39 cameras, worse on 4

=== 3. Breakdowns (model against pattern, mean over cameras)

by time of day and day of week of the hour forecast
                   1 h   2 h   3 h   4 h   5 h   6 h
00-06 h: pattern   8.9   8.9   9.0   9.1   9.1   9.2
00-06 h: model     6.1   6.9   7.4   7.8   8.0   8.1
06-12 h: pattern   8.2   8.2   8.2   8.2   8.2   8.2
06-12 h: model     6.2   7.2   7.3   7.4   7.4   7.4
12-18 h: pattern   7.8   7.8   7.8   7.8   7.8   7.8
12-18 h: model     5.4   6.2   6.6   6.9   7.0   7.1
18-24 h: pattern   7.2   7.2   7.2   7.2   7.2   7.2
18-24 h: model     5.5   6.1   6.3   6.4   6.5   6.5
Mon-Fri: pattern   7.4   7.4   7.4   7.5   7.5   7.5
Mon-Fri: model     5.5   6.2   6.5   6.6   6.7   6.8
Sat-Sun: pattern  10.0  10.1  10.2  10.2  10.2  10.3
Sat-Sun: model     6.8   8.0   8.5   8.8   9.0   9.1

by camera family
                                        1 h  2 h  3 h  4 h  5 h  6 h
cameras with the dropout (15): pattern  7.6  7.6  7.7  7.7  7.7  7.7
cameras with the dropout (15): model    6.3  6.9  7.1  7.2  7.2  7.3
cameras without (24): pattern           8.3  8.3  8.3  8.3  8.3  8.3
cameras without (24): model             5.5  6.4  6.8  7.1  7.2  7.3

=== 4. Last week against the pattern, where the dropout does not decide it

mean over cameras
                                             1 h  2 h  3 h  4 h  5 h  6 h
cameras without the dropout: last week, raw  9.9  9.9  9.9  9.9  9.9  9.9
cameras without the dropout: pattern         8.3  8.3  8.3  8.4  8.4  8.4
13-16 Oct, the same cameras: last week, raw  8.7  8.6  8.6  8.6  8.6  8.5
13-16 Oct, the same cameras: pattern         7.7  7.7  7.7  7.7  7.7  7.6


########## network level (D24): error as % of the index, hourly means. The table: every method on the cameras where all
of them have a forecast. 'model alone': the index forecast.py writes, over all the cameras where the model has one.

volume index
            1 h   2 h   3 h   4 h   5 h   6 h
last value  9.1  21.8  34.5  46.1  57.1  65.1
last week   4.2   4.2   4.2   4.3   4.3   4.3
pattern     3.3   3.4   3.4   3.4   3.5   3.5
model       2.7   3.2   3.4   3.4   3.5   3.5
model alone  1 h 2.6  2 h 3.1  3 h 3.2  4 h 3.2  5 h 3.2  6 h 3.2
  model minus pattern, day by day: 1 h -0.83 ± 0.27  2 h -0.30 ± 0.15  3 h -0.12 ± 0.10  4 h -0.07 ± 0.09  5 h -0.07 ± 0.07  6 h -0.04 ± 0.06

speed index
            1 h  2 h   3 h   4 h   5 h   6 h
last value  4.3  8.4  12.8  17.0  20.8  24.5
last week   4.4  4.4   4.4   4.4   4.3   4.3
pattern     3.4  3.4   3.4   3.4   3.4   3.4
model       2.2  2.7   2.9   3.1   3.2   3.2
model alone  1 h 2.1  2 h 2.6  3 h 2.8  4 h 3.0  5 h 3.1  6 h 3.1
  model minus pattern, day by day: 1 h -1.17 ± 0.19  2 h -0.67 ± 0.14  3 h -0.43 ± 0.15  4 h -0.26 ± 0.12  5 h -0.14 ± 0.11  6 h -0.11 ± 0.10
```

## 2. Forecasts on the final week, 17-23 Oct

```text
scored days 17 Oct to 23 Oct, forecasts at every full hour (168). Hourly means of what the cameras report; error = mean absolute error / camera median, %.


########## volume
cameras: 50 in the group; 2 report nothing on the scored days (CAM-143, CAM-144); 1 have fewer than 72 scored hours (CAM-162 27) and are shown apart; 47 in the tables below (median 168 scored hours).

=== 1. All five on the same targets (38606 camera-hours, 43 cameras; 96% of the model's targets on these cameras)

mean over cameras
                  1 h   2 h   3 h   4 h   5 h   6 h
last value, raw  28.8  33.9  38.8  43.1  46.9  50.0
last value       11.9  19.3  26.3  32.4  37.8  42.0
last week, raw   14.4  14.4  14.4  14.4  14.5  14.5
pattern          12.1  12.1  12.1  12.1  12.2  12.2
model             7.9  10.0  11.0  11.5  11.7  11.8

median camera
                  1 h   2 h   3 h   4 h   5 h   6 h
last value, raw  13.5  23.9  33.0  41.7  47.4  49.3
last value        8.7  17.2  24.1  30.3  35.2  38.9
last week, raw   11.0  10.9  10.7  10.6  10.6  10.6
pattern           9.4   9.4   9.4   9.5   9.5   9.5
model             5.7   7.4   8.3   8.8   9.1   9.4

all targets pooled
                  1 h   2 h   3 h   4 h   5 h   6 h
last value, raw  26.9  32.2  37.4  42.0  46.0  49.3
last value       11.6  19.1  26.2  32.3  37.8  42.2
last week, raw   13.8  13.8  13.8  13.8  13.8  13.8
pattern          11.7  11.7  11.7  11.7  11.7  11.7
model             7.7   9.8  10.7  11.1  11.3  11.4

=== 2. The model against the pattern on all the model's targets (47 cameras)

pattern and model
                  1 h   2 h   3 h   4 h   5 h   6 h
pattern, mean    12.6  12.6  12.6  12.6  12.6  12.7
model, mean       8.1  10.4  11.5  12.0  12.2  12.4
pattern, median  10.1  10.0  10.0  10.0  10.0  10.1
model, median     6.2   8.0   9.3   9.7  10.3  10.8
pattern, pooled  12.4  12.4  12.4  12.4  12.4  12.5
model, pooled     8.0  10.3  11.4  11.9  12.1  12.2

the 1 cameras with few scored hours, mean over them
         1 h  2 h  3 h  4 h  5 h  6 h
pattern  8.4  8.4  8.5  8.3  7.8  7.6
model    6.0  7.9  8.4  8.1  7.9  7.7

  3 hours ahead, pattern -> model. Easiest cameras: CAM-185 4.7->3.5  CAM-090 6.0->3.8  CAM-227 4.8->4.2  CAM-184 5.0->4.6  CAM-001 5.8->5.4
  hardest: CAM-089 22.4->22.1  CAM-172 27.5->23.5  CAM-150 30.8->27.7  CAM-127 36.7->30.9  CAM-080 31.4->31.0
  the model is better than the pattern by 0.1+ points on 41 of 47 cameras, worse on 3

=== 3. Breakdowns (model against pattern, mean over cameras)

by time of day and day of week of the hour forecast
                   1 h   2 h   3 h   4 h   5 h   6 h
00-06 h: pattern  10.7  10.7  10.7  10.7  10.8  10.9
00-06 h: model     6.9   9.1  10.1  10.5  10.7  10.9
06-12 h: pattern  13.6  13.6  13.6  13.6  13.6  13.6
06-12 h: model     9.1  12.0  13.2  13.6  13.6  13.6
12-18 h: pattern  13.5  13.5  13.5  13.5  13.5  13.5
12-18 h: model     7.9   9.8  11.0  11.8  12.2  12.5
18-24 h: pattern  12.1  12.1  12.2  12.1  12.1  12.1
18-24 h: model     8.2  10.4  11.4  11.7  11.9  12.0
Mon-Fri: pattern  12.5  12.6  12.6  12.6  12.6  12.6
Mon-Fri: model     8.1  10.6  11.8  12.3  12.4  12.6
Sat-Sun: pattern  12.1  12.1  12.1  12.1  12.2  12.2
Sat-Sun: model     8.4  10.5  11.2  11.5  11.7  11.8
holiday: pattern  13.6  13.6  13.7  13.6  13.6  13.6
holiday: model     7.8  10.1  11.5  12.2  12.6  12.8

by camera family
                                         1 h   2 h   3 h   4 h   5 h   6 h
cameras with the dropout (20): pattern  14.1  14.1  14.2  14.2  14.3  14.3
cameras with the dropout (20): model     8.4  11.3  12.8  13.5  13.8  14.0
cameras without (27): pattern           11.4  11.4  11.4  11.4  11.4  11.4
cameras without (27): model              7.8   9.7  10.6  10.9  11.0  11.2

=== 4. Last week against the pattern, where the dropout does not decide it

mean over cameras
                                              1 h   2 h   3 h   4 h   5 h   6 h
cameras without the dropout: last week, raw  13.6  13.6  13.5  13.6  13.6  13.6
cameras without the dropout: pattern         11.5  11.5  11.4  11.4  11.4  11.4

=== 5. The dropout factor: first rule (median over all history) against the last three days (model.dropout_factor)

pattern, cameras with the dropout, mean over cameras
                  1 h   2 h   3 h   4 h   5 h   6 h
first rule       14.1  14.1  14.2  14.2  14.2  14.3
last three days  14.1  14.1  14.2  14.2  14.3  14.3


########## speed, cameras with usable speed (D11)
cameras: 44 in the group; 1 report nothing on the scored days (CAM-143); 1 have fewer than 72 scored hours (CAM-162 27) and are shown apart; 42 in the tables below (median 168 scored hours).

=== 1. All five on the same targets (33335 camera-hours, 37 cameras; 96% of the model's targets on these cameras)

mean over cameras
                  1 h   2 h   3 h   4 h   5 h   6 h
last value, raw  11.4  15.6  19.9  23.8  27.6  30.9
last value       11.4  15.6  19.9  23.8  27.6  30.9
last week, raw   12.4  12.4  12.5  12.5  12.5  12.6
pattern          11.3  11.3  11.3  11.3  11.4  11.4
model             6.6   8.4   9.4  10.0  10.3  10.5

median camera
                  1 h   2 h   3 h   4 h   5 h   6 h
last value, raw  10.9  14.9  19.8  23.1  27.5  30.2
last value       10.9  14.9  19.8  23.1  27.5  30.2
last week, raw   11.9  12.0  12.1  12.1  12.1  12.1
pattern           9.9   9.9   9.9   9.9   9.9   9.9
model             6.3   7.9   8.9   9.5   9.8   9.9

all targets pooled
                  1 h   2 h   3 h   4 h   5 h   6 h
last value, raw  11.2  15.6  20.0  24.1  27.9  31.4
last value       11.2  15.6  20.0  24.1  27.9  31.4
last week, raw   12.4  12.4  12.5  12.5  12.5  12.5
pattern          11.3  11.3  11.3  11.3  11.4  11.4
model             6.6   8.4   9.4  10.0  10.3  10.5

=== 2. The model against the pattern on all the model's targets (42 cameras)

pattern and model
                                1 h   2 h   3 h   4 h   5 h   6 h
pattern, mean                  11.7  11.7  11.8  11.8  11.8  11.8
model, mean                     7.2   9.0  10.0  10.5  10.8  11.0
pattern, median                10.1  10.2  10.2  10.2  10.2  10.2
model, median                   6.4   8.0   9.0   9.5   9.9  10.1
pattern, pooled                11.7  11.7  11.7  11.7  11.8  11.8
model, pooled                   7.1   8.9   9.9  10.4  10.7  10.9
pattern, mean without CAM-125  11.0  11.0  11.1  11.1  11.1  11.2
model, mean without CAM-125     7.2   8.9   9.9  10.4  10.7  10.9

the 1 cameras with few scored hours, mean over them
         1 h  2 h  3 h  4 h  5 h  6 h
pattern  8.8  9.0  9.1  9.2  9.0  9.2
model    7.3  8.3  9.0  9.1  9.0  9.4

  3 hours ahead, pattern -> model. Easiest cameras: CAM-185 4.1->3.5  CAM-184 4.0->3.7  CAM-016 5.7->4.5  CAM-201 6.1->5.8  CAM-090 6.4->6.0
  hardest: CAM-221 15.7->14.3  CAM-170 18.9->16.7  CAM-194 19.5->16.8  CAM-166 21.3->18.5  CAM-172 19.8->19.7
  the model is better than the pattern by 0.1+ points on 41 of 42 cameras, worse on 0

=== 3. Breakdowns (model against pattern, mean over cameras)

by time of day and day of week of the hour forecast
                   1 h   2 h   3 h   4 h   5 h   6 h
00-06 h: pattern  12.4  12.5  12.6  12.7  12.8  13.0
00-06 h: model     8.1  10.0  11.3  11.9  12.4  12.7
06-12 h: pattern  12.8  12.8  12.8  12.8  12.8  12.8
06-12 h: model     8.5  10.9  11.8  12.0  12.1  12.1
12-18 h: pattern  10.7  10.7  10.7  10.7  10.7  10.7
12-18 h: model     5.6   7.2   8.2   9.0   9.4   9.8
18-24 h: pattern  10.8  10.8  10.8  10.8  10.8  10.8
18-24 h: model     6.5   7.8   8.7   9.1   9.3   9.4
Mon-Fri: pattern  12.4  12.4  12.4  12.5  12.5  12.5
Mon-Fri: model     7.4   9.5  10.6  11.3  11.6  11.8
Sat-Sun: pattern   9.7   9.8   9.8   9.7   9.8   9.8
Sat-Sun: model     6.8   7.9   8.4   8.6   8.7   8.8
holiday: pattern  12.6  12.6  12.6  12.6  12.6  12.6
holiday: model     7.0   8.9  10.0  10.6  11.0  11.2

by camera family
                                         1 h   2 h   3 h   4 h   5 h   6 h
cameras with the dropout (19): pattern  10.9  10.9  11.0  11.0  11.0  11.0
cameras with the dropout (19): model     7.6   9.1   9.9  10.3  10.7  10.8
cameras without (23): pattern           12.4  12.4  12.4  12.4  12.5  12.5
cameras without (23): model              6.9   8.9  10.0  10.6  10.9  11.1

=== 4. Last week against the pattern, where the dropout does not decide it

mean over cameras
                                              1 h   2 h   3 h   4 h   5 h   6 h
cameras without the dropout: last week, raw  13.1  13.1  13.1  13.2  13.2  13.3
cameras without the dropout: pattern         12.4  12.4  12.4  12.4  12.4  12.5


########## network level (D24): error as % of the index, hourly means. The table: every method on the cameras where all
of them have a forecast. 'model alone': the index forecast.py writes, over all the cameras where the model has one.

volume index
            1 h   2 h   3 h   4 h   5 h   6 h
last value  8.5  19.9  31.2  40.9  49.6  55.1
last week   8.4   8.3   8.3   8.3   8.2   8.2
pattern     8.3   8.3   8.2   8.1   8.0   7.9
model       4.8   6.8   7.7   7.9   7.9   7.9
model alone  1 h 5.3  2 h 7.0  3 h 7.9  4 h 8.3  5 h 8.4  6 h 8.5
  model minus pattern, day by day: 1 h -3.54 ± 1.22  2 h -1.78 ± 0.91  3 h -0.82 ± 0.58  4 h -0.38 ± 0.40  5 h -0.10 ± 0.31  6 h +0.06 ± 0.34

speed index
            1 h  2 h   3 h   4 h   5 h   6 h
last value  3.4  6.9  10.2  13.2  16.1  18.9
last week   8.0  8.0   8.1   8.1   8.2   8.2
pattern     6.7  6.7   6.8   6.8   6.9   6.9
model       3.2  4.7   5.6   6.1   6.4   6.6
model alone  1 h 3.1  2 h 4.6  3 h 5.4  4 h 5.9  5 h 6.2  6 h 6.3
  model minus pattern, day by day: 1 h -3.20 ± 0.48  2 h -1.81 ± 0.27  3 h -1.04 ± 0.26  4 h -0.57 ± 0.28  5 h -0.34 ± 0.29  6 h -0.20 ± 0.25
```

## 3. The 80% intervals

Backtest (4-16 Oct). The version used by `forecast.py` is "+ conformal, per camera".

```text
scored days: 04 Oct to 16 Oct, 312 origins. 80% intervals for what the cameras report.
coverage in % (target 80); width and interval score in % of the camera's median; mean over cameras, by hour ahead.

=== volume, hourly means, the 48 cameras that report on the scored days
  one for all                  coverage  75.7  75.0  74.5  74.3  74.1  73.8   width  17.4  20.0  21.2  21.8  22.1  22.4   score  41.5  49.3  53.3  56.2  58.8  60.5   cameras' coverage, 10th-90th percentile: 44-93
  per camera                   coverage  76.0  75.8  75.6  75.3  75.5  75.5   width  21.9  25.4  27.2  28.0  28.4  28.8   score  36.0  42.5  45.8  48.0  49.5  50.5   cameras' coverage, 10th-90th percentile: 70-81
  per camera and time of day   coverage  74.9  74.4  74.2  73.7  73.8  74.1   width  20.2  23.4  25.0  25.7  25.9  26.3   score  35.6  42.2  45.2  47.2  48.7  49.7   cameras' coverage, 10th-90th percentile: 67-80
  normal                       coverage  80.0  79.4  78.7  78.2  78.2  78.1   width  23.5  26.8  28.2  28.8  29.3  29.7   score  35.9  42.2  45.1  46.8  48.3  49.6   cameras' coverage, 10th-90th percentile: 72-85
  + conformal, all cameras     coverage  80.1  79.8  79.6  79.1  78.5  78.5   width  22.9  27.1  28.8  29.4  29.1  29.4   score  36.1  43.0  46.0  47.7  49.0  50.0   cameras' coverage, 10th-90th percentile: 72-85
  + conformal, per camera      coverage  79.8  79.0  78.8  78.2  77.6  77.7   width  23.0  27.2  28.9  29.4  29.2  29.6   score  36.3  43.3  46.4  48.3  49.6  50.7   cameras' coverage, 10th-90th percentile: 75-82
  + conformal, per camera, each end coverage  79.0  78.5  77.9  77.4  76.8  76.6   width  22.9  27.3  28.8  29.3  29.1  29.4   score  36.4  43.9  46.9  48.7  49.9  51.0   cameras' coverage, 10th-90th percentile: 72-82

=== volume, 5-minute bins, the 48 cameras that report on the scored days
  one for all                  coverage  78.5  77.8  77.4  77.2  77.0  77.0   width  31.3  33.4  34.3  34.8  35.1  35.3   score  63.8  69.5  72.9  75.5  77.6  79.4   cameras' coverage, 10th-90th percentile: 49-93
  per camera                   coverage  78.7  78.1  77.8  77.7  77.7  77.6   width  39.4  41.7  42.8  43.4  43.8  44.3   score  56.6  61.4  64.1  66.1  67.9  69.6   cameras' coverage, 10th-90th percentile: 74-81
  per camera and time of day   coverage  78.5  77.7  77.4  77.4  77.3  77.2   width  35.2  37.4  38.5  39.1  39.5  39.8   score  54.5  59.9  62.8  65.2  67.0  68.5   cameras' coverage, 10th-90th percentile: 74-80
  normal                       coverage  82.2  81.4  81.2  81.0  80.9  80.8   width  39.7  41.8  42.8  43.4  43.8  44.2   score  55.8  60.8  63.6  65.8  67.7  69.3   cameras' coverage, 10th-90th percentile: 77-85
  + conformal, all cameras     coverage  80.6  80.5  80.3  79.9  79.7  79.7   width  36.8  39.9  41.0  41.3  41.7  42.1   score  54.6  60.2  63.0  65.3  67.1  68.6   cameras' coverage, 10th-90th percentile: 76-83
  + conformal, per camera      coverage  80.4  80.2  79.9  79.8  79.6  80.0   width  37.1  40.5  41.8  42.4  43.2  45.2   score  55.0  60.7  63.5  65.8  67.9  70.6   cameras' coverage, 10th-90th percentile: 78-82
  + conformal, per camera, each end coverage  80.1  79.3  78.4  78.1  77.7  77.5   width  37.6  40.9  42.0  44.6  44.7  45.0   score  55.5  61.9  65.6  70.2  72.2  74.1   cameras' coverage, 10th-90th percentile: 77-81

=== speed, hourly means, the 43 cameras with usable speed that report on the scored days
  one for all                  coverage  79.2  80.1  80.2  79.7  79.8  79.7   width  18.7  21.1  22.3  22.9  23.2  23.4   score  32.7  37.6  40.6  42.3  43.0  43.4   cameras' coverage, 10th-90th percentile: 67-92
  per camera                   coverage  76.0  76.5  76.8  76.0  76.7  76.6   width  17.8  20.8  22.0  22.5  22.8  23.1   score  31.0  35.2  37.6  38.9  39.4  39.7   cameras' coverage, 10th-90th percentile: 69-82
  per camera and time of day   coverage  73.8  74.2  74.1  73.8  74.5  74.1   width  16.7  19.2  20.2  20.8  21.2  21.5   score  29.8  33.7  36.1  37.3  37.9  38.2   cameras' coverage, 10th-90th percentile: 65-80
  normal                       coverage  79.9  79.9  78.9  78.8  78.8  79.0   width  20.0  22.9  24.1  24.7  25.0  25.3   score  29.9  34.4  36.8  38.1  38.6  39.0   cameras' coverage, 10th-90th percentile: 72-85
  + conformal, all cameras     coverage  79.7  79.7  80.0  79.6  79.8  80.2   width  18.9  21.7  22.8  23.5  24.0  24.4   score  29.7  33.6  35.9  37.2  37.8  38.2   cameras' coverage, 10th-90th percentile: 73-86
  + conformal, per camera      coverage  79.1  78.9  79.4  78.9  79.3  79.5   width  19.0  21.8  23.0  23.7  24.2  24.6   score  29.9  33.9  36.3  37.5  38.2  38.5   cameras' coverage, 10th-90th percentile: 76-83
  + conformal, per camera, each end coverage  78.2  78.2  78.1  77.7  77.9  77.4   width  19.0  21.8  23.0  23.7  24.2  24.5   score  30.0  34.3  36.8  38.4  39.0  39.6   cameras' coverage, 10th-90th percentile: 72-81

=== speed, 5-minute bins, the 43 cameras with usable speed that report on the scored days
  one for all                  coverage  81.1  81.2  81.1  80.9  81.0  81.0   width  35.9  37.6  38.4  38.9  39.2  39.2   score  64.6  67.5  69.5  70.6  71.3  71.6   cameras' coverage, 10th-90th percentile: 68-92
  per camera                   coverage  77.0  77.0  76.8  76.8  76.7  76.7   width  32.8  34.7  35.6  36.1  36.4  36.6   score  59.7  62.4  64.0  65.0  65.6  65.8   cameras' coverage, 10th-90th percentile: 71-81
  per camera and time of day   coverage  76.1  75.9  75.9  75.8  75.7  75.7   width  31.8  33.5  34.3  34.8  35.1  35.3   score  57.0  59.5  60.9  61.8  62.3  62.5   cameras' coverage, 10th-90th percentile: 70-80
  normal                       coverage  81.2  80.9  80.7  80.7  80.7  80.7   width  38.0  40.1  41.1  41.7  41.9  42.1   score  58.1  61.1  62.6  63.6  64.0  64.3   cameras' coverage, 10th-90th percentile: 77-86
  + conformal, all cameras     coverage  79.3  79.4  79.5  79.6  79.5  79.6   width  34.2  36.3  37.3  37.9  38.3  38.5   score  56.9  59.5  60.8  61.7  62.2  62.4   cameras' coverage, 10th-90th percentile: 74-85
  + conformal, per camera      coverage  79.9  80.0  79.9  79.9  79.8  79.6   width  35.9  38.2  39.2  40.0  40.5  41.0   score  57.2  60.0  61.3  62.3  63.0  63.5   cameras' coverage, 10th-90th percentile: 78-82
  + conformal, per camera, each end coverage  79.5  79.1  78.8  78.6  78.2  77.9   width  36.1  38.0  39.2  40.0  40.3  40.5   score  57.5  60.5  62.3  63.6  64.3  64.9   cameras' coverage, 10th-90th percentile: 77-81

=== Where does coverage go wrong? Hourly means, coverage in %
  volume, one for all: 00-06 h: 77%  06-12 h: 80%  12-18 h: 80%  18-24 h: 76% | dropout cameras: 76%  others: 80%
      by day (04 to 16 Oct): 68 77 85 87 82 81 69 79 82 83 81 74 75   readings below the interval 10.3%, above 11.2% (10% each if the ends are right)
  volume, per camera and time of day: 00-06 h: 74%  06-12 h: 77%  12-18 h: 77%  18-24 h: 74% | dropout cameras: 74%  others: 76%
      by day (04 to 16 Oct): 59 75 83 84 80 75 63 77 79 81 80 74 73   readings below the interval 10.8%, above 13.7% (10% each if the ends are right)
  volume, + conformal, per camera: 00-06 h: 77%  06-12 h: 82%  12-18 h: 82%  18-24 h: 79% | dropout cameras: 79%  others: 80%
      by day (04 to 16 Oct): 59 88 92 91 85 79 67 82 80 82 82 77 76   readings below the interval 8.5%, above 11.6% (10% each if the ends are right)
  volume, + conformal, per camera, each end: 00-06 h: 77%  06-12 h: 80%  12-18 h: 81%  18-24 h: 77% | dropout cameras: 77%  others: 80%
      by day (04 to 16 Oct): 59 86 92 91 85 78 67 80 78 80 80 77 76   readings below the interval 9.8%, above 11.2% (10% each if the ends are right)
  speed, one for all: 00-06 h: 79%  06-12 h: 85%  12-18 h: 83%  18-24 h: 78% | dropout cameras: 81%  others: 82%
      by day (04 to 16 Oct): 80 80 84 86 81 83 68 83 84 84 86 83 80   readings below the interval 8.4%, above 10.1% (10% each if the ends are right)
  speed, per camera and time of day: 00-06 h: 73%  06-12 h: 76%  12-18 h: 77%  18-24 h: 74% | dropout cameras: 73%  others: 76%
      by day (04 to 16 Oct): 75 71 78 81 74 75 58 76 78 78 83 79 73   readings below the interval 11.3%, above 13.5% (10% each if the ends are right)
  speed, + conformal, per camera: 00-06 h: 80%  06-12 h: 81%  12-18 h: 81%  18-24 h: 78% | dropout cameras: 79%  others: 81%
      by day (04 to 16 Oct): 75 83 86 86 79 79 61 80 84 83 87 83 77   readings below the interval 8.7%, above 11.1% (10% each if the ends are right)
  speed, + conformal, per camera, each end: 00-06 h: 77%  06-12 h: 81%  12-18 h: 81%  18-24 h: 76% | dropout cameras: 78%  others: 79%
      by day (04 to 16 Oct): 75 77 86 86 78 79 60 79 80 83 86 82 76   readings below the interval 11.3%, above 9.8% (10% each if the ends are right)
  volume, 5-minute bins, per camera and time of day: bins forecast as dropout bins 73%, other bins 78%
  speed of the 5 D11 cameras that report on the scored days, hourly means, per camera and time of day: coverage 69 70 71 72 74 73   width 107 107 107 108 110 110

=== Network level (D24): 80% interval for the index, from the index's own residuals of the fit. Coverage %, width as % of the index
  volume index, hourly means: coverage 76 79 81 82 82 83   width 8.1 10.3 11.4 11.9 12.2 12.6
  volume index, 5-minute bins: coverage 77 79 79 80 81 81   width 13.0 14.7 15.6 16.0 16.3 16.6
  speed index, hourly means: coverage 79 79 79 78 79 79   width 6.8 8.2 9.1 9.7 10.3 10.4
  speed index, 5-minute bins: coverage 79 79 79 79 79 80   width 9.7 11.0 11.9 12.5 12.9 13.2
```

Final week (17-23 Oct):

```text
scored days: 17 Oct to 23 Oct, 168 origins. 80% intervals for what the cameras report.
coverage in % (target 80); width and interval score in % of the camera's median; mean over cameras, by hour ahead.

=== volume, hourly means, the 48 cameras that report on the scored days
  one for all                  coverage  68.2  65.2  63.5  62.7  62.7  62.8   width  17.0  20.2  21.5  22.2  22.6  22.8   score  45.9  61.5  67.9  70.6  72.0  73.1   cameras' coverage, 10th-90th percentile: 38-85
  per camera                   coverage  69.0  65.8  64.0  63.6  63.5  63.8   width  21.4  26.1  27.9  28.6  29.3  29.7   score  42.5  56.6  62.8  65.6  67.1  67.8   cameras' coverage, 10th-90th percentile: 53-73
  per camera and time of day   coverage  67.8  63.6  61.2  61.6  60.9  61.4   width  20.1  23.7  25.3  25.9  26.3  26.5   score  41.3  54.9  61.4  64.1  65.6  66.6   cameras' coverage, 10th-90th percentile: 51-72
  normal                       coverage  72.2  68.2  66.2  66.1  65.9  65.9   width  22.6  26.5  28.2  29.2  29.9  30.3   score  41.2  53.7  59.9  62.8  64.6  65.8   cameras' coverage, 10th-90th percentile: 55-76
  + conformal, all cameras     coverage  75.2  73.4  71.7  71.5  71.9  71.7   width  23.5  29.0  31.6  32.6  33.3  33.6   score  40.8  53.8  59.8  62.1  63.5  64.5   cameras' coverage, 10th-90th percentile: 58-82
  + conformal, per camera      coverage  74.8  71.9  70.9  70.8  70.7  70.5   width  24.3  29.9  32.6  33.5  34.2  34.5   score  41.1  54.0  60.2  62.7  64.3  65.2   cameras' coverage, 10th-90th percentile: 61-81
  + conformal, per camera, each end coverage  74.0  70.5  69.2  68.4  68.2  68.1   width  24.3  29.9  32.9  34.1  34.6  35.1   score  41.6  55.3  62.4  65.8  67.6  68.6   cameras' coverage, 10th-90th percentile: 59-79

=== volume, 5-minute bins, the 48 cameras that report on the scored days
  one for all                  coverage  73.6  71.0  69.8  69.3  69.2  69.1   width  30.1  32.4  33.5  34.1  34.5  34.8   score  67.6  78.1  83.4  85.8  87.1  87.9   cameras' coverage, 10th-90th percentile: 45-91
  per camera                   coverage  73.3  70.7  69.4  69.0  69.0  69.0   width  37.4  40.4  41.9  42.5  43.0  43.3   score  59.9  70.0  75.3  77.6  78.8  79.6   cameras' coverage, 10th-90th percentile: 62-77
  per camera and time of day   coverage  73.1  70.0  68.6  68.1  68.1  68.0   width  33.8  36.5  37.8  38.3  38.7  39.0   score  57.8  68.0  73.3  75.6  77.0  77.8   cameras' coverage, 10th-90th percentile: 60-76
  normal                       coverage  77.2  73.9  72.5  72.1  72.0  71.9   width  38.1  40.8  42.3  43.0  43.6  43.9   score  58.2  67.8  72.8  75.2  76.6  77.5   cameras' coverage, 10th-90th percentile: 63-81
  + conformal, all cameras     coverage  76.9  75.3  74.6  74.4  74.4  74.4   width  36.5  40.6  42.8  43.7  44.3  44.7   score  57.6  67.4  72.5  74.7  76.0  76.8   cameras' coverage, 10th-90th percentile: 64-83
  + conformal, per camera      coverage  76.8  75.3  74.7  74.6  74.6  74.6   width  36.8  41.3  43.6  44.7  45.3  45.8   score  57.6  67.4  72.5  74.7  76.0  76.7   cameras' coverage, 10th-90th percentile: 67-81
  + conformal, per camera, each end coverage  76.3  74.5  73.4  73.0  73.1  73.0   width  37.1  41.8  44.2  45.3  46.0  46.4   score  58.4  69.0  74.9  77.6  79.2  80.2   cameras' coverage, 10th-90th percentile: 67-80

=== speed, hourly means, the 43 cameras with usable speed that report on the scored days
  one for all                  coverage  75.7  72.2  71.0  70.0  69.5  69.1   width  18.7  21.7  23.1  23.6  24.0  24.1   score  36.9  47.3  53.2  56.8  59.0  60.3   cameras' coverage, 10th-90th percentile: 53-89
  per camera                   coverage  72.7  68.8  67.0  65.4  64.2  64.2   width  18.2  21.4  22.5  23.2  23.5  23.6   score  36.0  46.2  51.9  55.7  57.9  59.3   cameras' coverage, 10th-90th percentile: 53-78
  per camera and time of day   coverage  70.6  66.9  64.7  63.4  62.8  62.7   width  17.5  20.1  21.2  21.7  21.9  22.0   score  35.7  45.5  51.1  54.6  56.4  57.6   cameras' coverage, 10th-90th percentile: 51-74
  normal                       coverage  76.3  71.9  69.5  68.2  67.6  67.3   width  20.1  22.7  23.8  24.3  24.6  24.7   score  35.0  44.2  49.7  52.9  54.8  56.0   cameras' coverage, 10th-90th percentile: 58-81
  + conformal, all cameras     coverage  76.7  74.5  73.1  72.1  71.6  71.2   width  20.2  23.9  25.8  26.7  27.0  27.2   score  35.2  44.4  49.6  52.7  54.5  55.5   cameras' coverage, 10th-90th percentile: 60-83
  + conformal, per camera      coverage  75.6  73.3  72.0  71.0  70.7  70.2   width  20.2  24.1  26.3  27.3  27.5  27.8   score  35.3  44.5  49.5  52.5  54.2  55.2   cameras' coverage, 10th-90th percentile: 62-79
  + conformal, per camera, each end coverage  74.6  72.3  70.7  70.1  68.8  68.0   width  19.9  23.8  26.0  26.9  27.1  27.3   score  35.7  45.2  50.5  53.8  55.8  57.1   cameras' coverage, 10th-90th percentile: 61-79

=== speed, 5-minute bins, the 43 cameras with usable speed that report on the scored days
  one for all                  coverage  79.6  77.4  76.4  75.8  75.5  75.2   width  36.8  38.9  39.8  40.2  40.4  40.5   score  67.4  73.9  78.1  80.4  81.7  82.4   cameras' coverage, 10th-90th percentile: 57-91
  per camera                   coverage  75.5  73.1  71.6  70.7  70.3  69.9   width  34.3  36.2  36.9  37.4  37.7  37.7   score  62.5  69.3  73.8  76.4  77.8  78.6   cameras' coverage, 10th-90th percentile: 61-78
  per camera and time of day   coverage  75.0  72.5  71.1  70.2  69.8  69.4   width  33.9  35.5  36.1  36.5  36.7  36.7   score  60.6  67.1  71.3  73.6  75.0  75.7   cameras' coverage, 10th-90th percentile: 61-78
  normal                       coverage  80.6  78.2  76.5  75.7  75.3  75.0   width  39.7  41.2  41.8  42.1  42.2  42.3   score  60.7  66.7  70.5  72.7  74.0  74.7   cameras' coverage, 10th-90th percentile: 69-84
  + conformal, all cameras     coverage  78.3  76.9  75.9  75.2  74.8  74.5   width  36.5  39.0  40.2  40.8  41.1  41.1   score  60.3  66.5  70.5  72.6  73.9  74.5   cameras' coverage, 10th-90th percentile: 66-82
  + conformal, per camera      coverage  78.3  76.9  75.8  75.2  74.9  74.6   width  37.3  40.0  41.2  41.8  42.1  42.1   score  60.2  66.3  70.2  72.3  73.6  74.3   cameras' coverage, 10th-90th percentile: 69-81
  + conformal, per camera, each end coverage  78.1  76.5  75.2  74.5  74.1  73.7   width  37.3  39.8  41.1  41.8  42.0  41.9   score  60.4  66.8  70.9  73.2  74.5  75.2   cameras' coverage, 10th-90th percentile: 69-81

=== Where does coverage go wrong? Hourly means, coverage in %
  volume, one for all: 00-06 h: 59%  06-12 h: 61%  12-18 h: 70%  18-24 h: 69% | dropout cameras: 59%  others: 69%
      by day (17 to 23 Oct): 70 59 63 58 60 65 80   readings below the interval 17.1%, above 17.9% (10% each if the ends are right)
  volume, per camera and time of day: 00-06 h: 57%  06-12 h: 59%  12-18 h: 69%  18-24 h: 66% | dropout cameras: 61%  others: 64%
      by day (17 to 23 Oct): 67 57 59 55 57 63 83   readings below the interval 18.1%, above 19.1% (10% each if the ends are right)
  volume, + conformal, per camera: 00-06 h: 62%  06-12 h: 68%  12-18 h: 81%  18-24 h: 76% | dropout cameras: 70%  others: 73%
      by day (17 to 23 Oct): 71 60 66 67 70 77 93   readings below the interval 13.3%, above 14.9% (10% each if the ends are right)
  volume, + conformal, per camera, each end: 00-06 h: 61%  06-12 h: 67%  12-18 h: 78%  18-24 h: 74% | dropout cameras: 69%  others: 71%
      by day (17 to 23 Oct): 70 60 62 63 69 76 92   readings below the interval 15.6%, above 14.3% (10% each if the ends are right)
  speed, one for all: 00-06 h: 67%  06-12 h: 69%  12-18 h: 76%  18-24 h: 70% | dropout cameras: 72%  others: 69%
      by day (17 to 23 Oct): 77 70 66 68 60 68 84   readings below the interval 13.0%, above 16.6% (10% each if the ends are right)
  speed, per camera and time of day: 00-06 h: 64%  06-12 h: 60%  12-18 h: 68%  18-24 h: 66% | dropout cameras: 65%  others: 64%
      by day (17 to 23 Oct): 71 64 59 61 54 63 83   readings below the interval 16.1%, above 19.3% (10% each if the ends are right)
  speed, + conformal, per camera: 00-06 h: 72%  06-12 h: 67%  12-18 h: 76%  18-24 h: 73% | dropout cameras: 73%  others: 71%
      by day (17 to 23 Oct): 75 66 62 69 64 75 93   readings below the interval 12.9%, above 15.3% (10% each if the ends are right)
  speed, + conformal, per camera, each end: 00-06 h: 69%  06-12 h: 66%  12-18 h: 75%  18-24 h: 71% | dropout cameras: 71%  others: 70%
      by day (17 to 23 Oct): 73 66 59 69 64 72 91   readings below the interval 13.8%, above 15.8% (10% each if the ends are right)
  volume, 5-minute bins, per camera and time of day: bins forecast as dropout bins 65%, other bins 70%
  speed of the 5 D11 cameras that report on the scored days, hourly means, per camera and time of day: coverage 76 76 76 76 76 76   width 135 135 135 135 136 136

=== Network level (D24): 80% interval for the index, from the index's own residuals of the fit. Coverage %, width as % of the index
  volume index, hourly means: coverage 54 54 52 51 52 50   width 8.4 10.7 11.9 12.3 12.5 12.6
  volume index, 5-minute bins: coverage 60 57 57 56 56 56   width 13.9 15.6 16.5 16.8 17.0 17.0
  speed index, hourly means: coverage 63 60 56 57 56 56   width 6.6 8.5 9.3 10.1 10.5 10.8
  speed index, 5-minute bins: coverage 69 63 60 59 58 58   width 9.6 11.1 12.0 12.7 13.0 13.3
```

## 4. Filling in

Hidden stretches of real readings, and single hidden bins (`step5_gaps.py`):

```text
fitted on 27 Sep to 06 Oct, tested on 07 Oct to 16 Oct. Error: mean absolute error / camera median, %, mean over cameras.


########## volume
cameras scored: 48 (the same cameras in every column of both tables: 50 or more scored 5-minute bins at every length of gap)

5-minute bins, by length of the hidden stretch
                    1 h gap  3 h gap  6 h gap  12 h gap  24 h gap
time interpolation     12.7     16.0     22.7      34.7      51.1
pattern                13.7     13.7     13.6      13.5      13.5
before only            11.8     12.7     13.1      13.3      13.4
both sides             11.1     11.9     12.6      12.9      13.2

means of whole hidden hours
                    1 h gap  3 h gap  6 h gap  12 h gap  24 h gap
time interpolation      8.8     12.9     20.3      32.9      49.8
pattern                 9.7      9.6      9.6       9.4       9.4
before only             7.4      8.5      8.9       9.2       9.3
both sides              6.3      7.5      8.3       8.8       9.1

share of hidden 5-minute readings inside the 80% interval: 1 h: 81%  3 h: 81%  6 h: 81%  12 h: 80%  24 h: 79%
5-minute error by hours to the nearest reading (all stretches pooled over bins): 1 h: 12.0 -> 10.7  2 h: 12.0 -> 11.4  3 h: 12.0 -> 11.7  4 h: 11.9 -> 11.8  5 h: 11.9 -> 11.8  6 h: 11.9 -> 11.8  none within 6 h: 12.0 -> 12.0   (pattern -> both sides)

single hidden bins: every third bin hidden, each of the three positions in turn. Scored: the hidden clean readings with a clean reading in the bin before and in the bin after (clean: not a dropout bin), the same bins for every method

weights and interval ends from 07 Oct to 16 Oct, holes on 27 Sep to 04 Oct (before the dropout)
                                                           cameras with the dropout other cameras
cameras                                                                          20            30
bins                                                                          36374         63366
pattern                                                                       17.34         12.93
hours on each side (fill.py for longer gaps)                                  11.58         10.18
mean of the two neighbours                                                    10.66         10.40
pattern x mean ratio of the two                                               11.04         10.58
pattern x level within 10 minutes (fill.py)                                   10.51          9.84
inside the 80% interval: hours on each side                                     81%           81%
inside the 80% interval: pattern x level within 10 minutes                      82%           79%
cameras with single-bin interval ends of their own                                0            28

weights and interval ends from 27 Sep to 06 Oct, holes on 07 Oct to 16 Oct (the cameras with the dropout have no such bin on these days)
                                                           cameras with the dropout other cameras
cameras                                                                           0            28
bins                                                                              -         77503
pattern                                                                           -         11.48
hours on each side (fill.py for longer gaps)                                      -          9.27
mean of the two neighbours                                                        -          9.51
pattern x mean ratio of the two                                                   -          9.62
pattern x level within 10 minutes (fill.py)                                       -          9.02
inside the 80% interval: hours on each side                                       -           84%
inside the 80% interval: pattern x level within 10 minutes                        -           81%
cameras with single-bin interval ends of their own                                -            28


########## speed
cameras scored: 43 (the same cameras in every column of both tables: 50 or more scored 5-minute bins at every length of gap)

5-minute bins, by length of the hidden stretch
                    1 h gap  3 h gap  6 h gap  12 h gap  24 h gap
time interpolation     12.5     13.9     16.6      23.1      34.0
pattern                12.1     12.2     12.2      12.2      12.2
before only            10.9     11.4     11.7      12.0      12.1
both sides             10.4     10.8     11.2      11.7      12.0

means of whole hidden hours
                    1 h gap  3 h gap  6 h gap  12 h gap  24 h gap
time interpolation      8.5     10.5     13.6      20.7      31.9
pattern                 7.6      7.6      7.6       7.6       7.6
before only             6.1      6.7      7.0       7.3       7.5
both sides              5.3      5.9      6.5       7.0       7.3

share of hidden 5-minute readings inside the 80% interval: 1 h: 77%  3 h: 77%  6 h: 77%  12 h: 76%  24 h: 75%
5-minute error by hours to the nearest reading (all stretches pooled over bins): 1 h: 11.3 -> 9.9  2 h: 11.3 -> 10.4  3 h: 11.3 -> 10.7  4 h: 11.3 -> 10.9  5 h: 11.2 -> 11.0  6 h: 11.2 -> 11.0  none within 6 h: 11.5 -> 11.5   (pattern -> both sides)

single hidden bins: every third bin hidden, each of the three positions in turn. Scored: the hidden clean readings with a clean reading in the bin before and in the bin after (clean: not a dropout bin), the same bins for every method

weights and interval ends from 07 Oct to 16 Oct, holes on 27 Sep to 04 Oct (before the dropout)
                                                           cameras with the dropout other cameras
cameras                                                                          19            25
bins                                                                          34340         53739
pattern                                                                       12.00         12.11
hours on each side (fill.py for longer gaps)                                   8.71          8.79
mean of the two neighbours                                                     7.57          8.67
pattern x mean ratio of the two                                                7.95          8.79
pattern x level within 10 minutes (fill.py)                                    7.80          8.37
inside the 80% interval: hours on each side                                     90%           82%
inside the 80% interval: pattern x level within 10 minutes                      86%           80%
cameras with single-bin interval ends of their own                                0            24

weights and interval ends from 27 Sep to 06 Oct, holes on 07 Oct to 16 Oct (the cameras with the dropout have no such bin on these days)
                                                           cameras with the dropout other cameras
cameras                                                                           0            24
bins                                                                              -         67146
pattern                                                                           -         11.23
hours on each side (fill.py for longer gaps)                                      -          8.22
mean of the two neighbours                                                        -          8.16
pattern x mean ratio of the two                                                   -          8.26
pattern x level within 10 minutes (fill.py)                                       -          7.88
inside the 80% interval: hours on each side                                       -           83%
inside the 80% interval: pattern x level within 10 minutes                        -           80%
cameras with single-bin interval ends of their own                                -            24
```

Whether the gap test lets in information a real gap would not have (`step5_leakage.py`):

```text
test days 07 Oct to 16 Oct; estimate from both sides of the gap; error = mean absolute error / camera median, %, pooled over the hidden 5-minute bins

########## volume
1. the hidden readings in the patterns of the other days (every 12th hour of the test days)
   1 h hidden, 27 stretches, 12125 bins: pattern with the hidden readings 10.38%, rebuilt without them 10.38%
   6 h hidden, 26 stretches, 70167 bins: pattern with the hidden readings 11.21%, rebuilt without them 11.21%
  24 h hidden, 27 stretches, 290400 bins: pattern with the hidden readings 11.73%, rebuilt without them 11.73%
2. weights and interval ends fitted with or without the test days in the patterns and the cleaning (all stretches)
   1 h hidden: as in step5_gaps.py 10.29%, intervals cover 80.8%;   fitted on a table that stops on 06 Oct 10.29%, intervals cover 81.7%
   6 h hidden: as in step5_gaps.py 11.33%, intervals cover 80.6%;   fitted on a table that stops on 06 Oct 11.33%, intervals cover 82.0%
  24 h hidden: as in step5_gaps.py 11.73%, intervals cover 79.4%;   fitted on a table that stops on 06 Oct 11.73%, intervals cover 81.7%

########## speed
1. the hidden readings in the patterns of the other days (every 12th hour of the test days)
   1 h hidden, 27 stretches, 12255 bins: pattern with the hidden readings 9.13%, rebuilt without them 9.13%
   6 h hidden, 26 stretches, 70524 bins: pattern with the hidden readings 10.37%, rebuilt without them 10.37%
  24 h hidden, 27 stretches, 292004 bins: pattern with the hidden readings 11.05%, rebuilt without them 11.05%
2. weights and interval ends fitted with or without the test days in the patterns and the cleaning (all stretches)
   1 h hidden: as in step5_gaps.py 9.54%, intervals cover 77.2%;   fitted on a table that stops on 06 Oct 9.54%, intervals cover 77.8%
   6 h hidden: as in step5_gaps.py 10.31%, intervals cover 77.1%;   fitted on a table that stops on 06 Oct 10.40%, intervals cover 78.4%
  24 h hidden: as in step5_gaps.py 11.07%, intervals cover 75.2%;   fitted on a table that stops on 06 Oct 11.11%, intervals cover 78.5%
```

Whole cameras hidden for a day, against the brief's interpolation along road legs
(`step5_fillin.py`):

```text
hidden-camera test, speed, 5-minute bins, 04 Oct to 16 Oct. Error: mean absolute error / camera median, %; mean over cameras (median over cameras in brackets).
cameras within 30 m of a leg that has a route past them not ending at them: 27 of 50

=== the camera alone hidden
  where the leg baseline has a value (all methods on the same bins): 20 cameras, 66606 bins
    leg baseline                         52.3  (42.3)
    leg baseline, no D11 ends            52.3  (42.3)
    own pattern                          11.9  (11.6)
    pattern x route ends, in full        18.0  (12.5)
    pattern x route ends, weighted       12.8  (11.8)
    pattern x family, in full            12.2  (11.4)
    pattern x family, weighted           11.8  (11.3)
    pattern x all cameras, in full       12.0  (11.3)
    pattern x all cameras, weighted      11.8  (11.4)
  all cameras with usable speed (methods that need no route): 43 cameras, 140862 bins
    own pattern                          12.7  (10.4)
    pattern x family, in full            12.9  (10.8)
    pattern x family, weighted           12.6  (10.4)
    pattern x all cameras, in full       12.8  (10.9)
    pattern x all cameras, weighted      12.6  (10.5)
    weights used (share of the others' level carried over; first and last scored day with one): route ends 0.47 -> 0.21  family 0.80 -> 0.72  all cameras 0.94 -> 0.84

=== its whole site hidden
  where the leg baseline has a value (all methods on the same bins): 9 cameras, 20297 bins
    leg baseline                         43.6  (39.4)
    leg baseline, no D11 ends            43.6  (39.4)
    own pattern                          12.1  (10.4)
    pattern x route ends, in full        12.9  (10.2)
    pattern x route ends, weighted       11.9  (10.2)
    pattern x family, in full            12.5  (10.7)
    pattern x family, weighted           12.0  (10.2)
    pattern x all cameras, in full       12.3  (10.5)
    pattern x all cameras, weighted      12.0  (10.1)
  all cameras with usable speed (methods that need no route): 43 cameras, 140862 bins
    own pattern                          12.7  (10.4)
    pattern x family, in full            13.0  (10.9)
    pattern x family, weighted           12.5  (10.3)
    pattern x all cameras, in full       12.9  (10.9)
    pattern x all cameras, weighted      12.6  (10.4)
    weights used (share of the others' level carried over; first and last scored day with one): route ends 0.52 -> 0.37  family 0.47 -> 0.56  all cameras 0.78 -> 0.74
```

## 5. The baselines in detail

`step3_baselines.py` is the first comparison made on the backtest; section 1 is the corrected
reporting (the raw last value always reads a dropout bin on the dropout cameras, and "last week"
looks worse here than it is because the dropout began inside the period). Its section G shows
how often the bins a dropout camera will under-report are forecast as such.

```text
scored days: 04 Oct to 16 Oct (13), 312 forecast origins, 50 cameras in the data, 44 of them with a score (a camera has one only if it reports on a scored bin for which every baseline has a forecast). Error: mean absolute error / camera median, %, mean over cameras, by hour ahead.
targets on which all the baselines have a forecast (the scored ones): volume 94.1% of the reported bins, speed 92.6%

=== A. What the cameras report (the test): the reported bins on which every baseline has a forecast (the shares above)

volume, 5-minute bins
                      1 h   2 h   3 h   4 h   5 h   6 h
last value           30.5  35.9  41.3  46.3  50.6  54.1
last week            21.4  21.3  21.3  21.3  21.3  21.3
pattern (day types)  12.3  12.3  12.3  12.3  12.3  12.4

volume, hourly means
                      1 h   2 h   3 h   4 h   5 h   6 h
last value           28.0  33.9  39.5  44.5  48.9  52.6
last week            14.7  14.6  14.6  14.6  14.7  14.7
pattern (day types)   8.2   8.3   8.3   8.3   8.3   8.3

speed, 5-minute bins, the 39 cameras with usable speed that have a score
                      1 h   2 h   3 h   4 h   5 h   6 h
last value           15.1  19.4  23.9  28.2  32.2  35.8
last week            15.2  15.2  15.2  15.2  15.2  15.2
pattern (day types)  12.1  12.1  12.1  12.1  12.1  12.1
weekly curve         11.9  11.9  11.9  11.9  11.9  11.9

speed, hourly means, the 39 cameras with usable speed that have a score
                      1 h   2 h   3 h   4 h   5 h   6 h
last value           12.4  17.1  21.9  26.3  30.4  34.2
last week             9.7   9.7   9.7   9.7   9.7   9.6
pattern (day types)   8.1   8.0   8.0   8.0   8.0   8.0
weekly curve          8.1   8.1   8.1   8.1   8.1   8.1

speed, hourly means, the 5 D11 cameras that have a score
                       1 h    2 h    3 h    4 h    5 h    6 h
last value           103.6  110.6  113.7  123.0  131.8  134.7
last week             52.5   51.4   51.4   51.8   54.4   53.7
pattern (day types)   41.5   40.8   40.7   40.6   43.4   42.4

=== B. The underlying traffic: clean bins only

volume, hourly means
                      1 h   2 h   3 h   4 h   5 h   6 h
last value           13.6  22.6  31.1  38.9  45.3  50.5
last week            11.1  11.1  11.1  11.1  11.1  11.2
pattern (day types)   8.9   8.9   8.8   8.8   8.8   8.8

volume, hourly means, low episodes (D14) left out
                      1 h   2 h   3 h   4 h   5 h   6 h
last value           13.6  22.7  31.1  38.9  45.4  50.6
last week            11.0  11.0  11.0  11.0  11.0  11.0
pattern (day types)   8.7   8.6   8.6   8.6   8.6   8.6

speed, hourly means
                      1 h   2 h   3 h   4 h   5 h   6 h
last value           12.4  17.1  21.9  26.3  30.4  34.1
last week             9.7   9.7   9.7   9.7   9.6   9.6
pattern (day types)   8.0   8.0   8.0   8.0   8.0   8.0
weekly curve          8.1   8.1   8.1   8.1   8.1   8.1

=== C. By camera family: what the cameras report, hourly means

volume, cameras with the dropout
                      1 h   2 h   3 h   4 h   5 h   6 h
last value           54.5  55.3  56.5  57.6  58.3  59.9
last week            23.4  23.3  23.3  23.4  23.4  23.4
pattern (day types)   9.1   9.2   9.2   9.2   9.3   9.4

speed, usable cameras with the dropout
                      1 h   2 h   3 h   4 h   5 h   6 h
last value           15.7  17.8  19.7  21.6  23.2  24.3
last week             9.4   9.3   9.3   9.2   9.2   9.2
pattern (day types)   7.6   7.5   7.5   7.5   7.4   7.4
weekly curve          7.4   7.3   7.3   7.3   7.3   7.3

volume, cameras without
                      1 h   2 h   3 h   4 h   5 h   6 h
last value           12.9  21.7  29.7  37.1  43.5  48.4
last week             9.7   9.7   9.7   9.7   9.7   9.7
pattern (day types)   7.7   7.7   7.7   7.7   7.7   7.7

speed, usable cameras without
                      1 h   2 h   3 h   4 h   5 h   6 h
last value           10.4  16.7  23.2  29.3  35.0  40.4
last week             9.9   9.9   9.9   9.9   9.9   9.9
pattern (day types)   8.3   8.3   8.4   8.4   8.4   8.4
weekly curve          8.5   8.5   8.5   8.5   8.5   8.6

=== D. Network level (D24): error as % of the index

volume index, 5-minute bins
                      1 h   2 h   3 h   4 h   5 h   6 h
last value           10.2  22.9  35.7  47.7  58.7  66.5
last week             5.9   5.9   5.9   5.9   6.0   6.0
pattern (day types)   4.8   4.8   4.8   4.8   4.9   4.9

volume index, hourly means
                     1 h   2 h   3 h   4 h   5 h   6 h
last value           9.1  21.8  34.5  46.1  57.1  65.1
last week            4.2   4.2   4.2   4.3   4.3   4.3
pattern (day types)  3.3   3.4   3.4   3.4   3.5   3.5

speed index, hourly means
                     1 h  2 h   3 h   4 h   5 h   6 h
last value           4.3  8.4  12.8  17.0  20.8  24.5
last week            4.4  4.4   4.4   4.4   4.3   4.3
pattern (day types)  3.4  3.4   3.4   3.4   3.4   3.4
weekly curve         3.6  3.6   3.6   3.6   3.6   3.6

=== E. How small a difference can the bench see? Day-by-day difference between two forecasters,
    hourly means of what the cameras report: mean over the scored days and its standard error (points)
  volume: last week minus pattern (day types): 1 h +6.28 ± 1.15  3 h +6.21 ± 1.16  6 h +6.24 ± 1.16
  speed: last week minus pattern (day types): 1 h +1.69 ± 0.46  3 h +1.67 ± 0.45  6 h +1.61 ± 0.43
  speed: pattern (day types) minus weekly curve: 1 h -0.06 ± 0.28  3 h -0.03 ± 0.28  6 h -0.03 ± 0.28
    the same for the network level:
  volume index: last week minus pattern (day types): 1 h +0.88 ± 0.60  3 h +0.83 ± 0.55  6 h +0.80 ± 0.51
  speed index: last week minus pattern (day types): 1 h +0.99 ± 0.48  3 h +0.97 ± 0.49  6 h +0.94 ± 0.49
  speed index: pattern (day types) minus weekly curve: 1 h -0.32 ± 0.45  3 h -0.26 ± 0.42  6 h -0.25 ± 0.37

=== F. First six scored days (4-9 Oct) against the last seven (10-16 Oct): the pattern, hourly means,
    what the cameras report, mean over the days of the day's score
  volume: 4-9 Oct 1 h 8.4  3 h 8.5  6 h 8.3   10-16 Oct 1 h 8.1  3 h 8.0  6 h 8.0
    by day (3 h): 04: 12.0  05: 10.0  06: 8.3  07: 6.4  08: 6.8  09: 7.2  10: 10.3  11: 7.5  12: 6.6  13: 6.5  14: 6.6  15: 8.1  16: 10.5
  speed: 4-9 Oct 1 h 8.1  3 h 8.2  6 h 8.0   10-16 Oct 1 h 8.2  3 h 8.1  6 h 7.9
    by day (3 h): 04: 10.7  05: 7.7  06: 7.7  07: 7.3  08: 7.9  09: 7.8  10: 11.2  11: 8.4  12: 8.0  13: 7.5  14: 6.9  15: 7.2  16: 7.6

=== G. Is the dropout forecast right? Dropout cameras, the pattern's forecast of what they report:
    share of the true dropout bins (hindsight mask) forecast as dropout bins, and the error in those bins
    1 h: 99.7%, 2.5%   2 h: 99.2%, 3.0%   3 h: 98.8%, 3.6%   4 h: 98.3%, 4.1%   5 h: 97.8%, 4.6%   6 h: 97.3%, 5.1%
    six hours ahead, by day: 05: 47%  06: 100%  07: 100%  08: 100%  09: 100%  10: 100%  11: 100%  12: 100%  13: 100%  14: 100%  15: 94%  16: 100%
    other reported bins of these cameras forecast as dropout bins: 0.00%
```

## 6. Every camera

The brief asks for results broken down "for example by time of day or by camera". Backtest
(`analysis/step7_results/step7_cameras.py`):

```text
scored days 04 Oct to 16 Oct, forecasts at every full hour (312). Hourly means of what the camera reports; error = mean absolute error / camera median, %; pattern and model on the same bins.

########## volume: 48 cameras with a scored hour; reporting nothing on the scored days: CAM-143, CAM-144
                  family hours pattern 1 h model 1 h pattern 3 h model 3 h pattern 6 h model 6 h
CAM-001                -   310         4.5       3.8         4.4       4.2         4.3       4.1
CAM-002                -   310         8.7       6.4         8.7       7.4         8.7       8.0
CAM-015                -   310         5.3       4.3         5.3       5.2         5.3       5.3
CAM-016                -   310         4.8       3.5         4.8       4.6         4.8       4.8
CAM-021          dropout   294         7.0       3.7         7.1       5.5         7.4       6.5
CAM-022          dropout   294         6.9       4.5         7.0       6.0         7.3       6.7
CAM-027          dropout   294         7.4       4.9         7.6       7.0         7.9       7.6
CAM-028          dropout   294         9.7       5.1         9.9       8.3        10.2       9.4
CAM-080          dropout   311        26.6      22.2        26.4      26.4        26.4      26.5
CAM-084          dropout   311         5.0       4.9         5.2       5.2         5.4       5.5
CAM-088                -   309        12.5      11.2        12.6      12.4        12.7      12.5
CAM-089                -   309        11.6      11.3        11.7      11.6        11.7      11.9
CAM-090          dropout   309         2.9       2.6         3.0       3.0         3.2       3.3
CAM-122                -   310         5.6       5.0         5.6       5.6         5.6       5.6
CAM-123                -   310         5.9       4.9         5.9       5.8         5.9       5.8
CAM-124                -   310        11.5       5.6        11.5       9.0        11.6      10.4
CAM-125                -   310        17.3       9.6        17.4      15.6        17.5      17.5
CAM-126                -   305         5.0       4.5         5.0       5.0         4.9       4.8
CAM-127          dropout   224        27.8      24.1        27.8      27.3        27.9      27.5
CAM-128                -   305         5.5       4.6         5.5       5.3         5.4       5.4
CAM-141                -   295         8.0       7.0         8.0       7.8         8.0       8.1
CAM-150                -   310        24.2      18.6        24.1      21.8        24.4      23.6
CAM-151                -   310         4.5       4.1         4.5       4.6         4.5       4.5
CAM-154                -   305         3.9       3.3         3.9       3.8         3.9       3.7
CAM-162                -   310         5.2       4.4         5.1       5.0         5.1       5.0
CAM-165                -   310         4.5       3.8         4.4       4.4         4.4       4.4
CAM-166                -   310         4.8       4.3         4.7       4.7         4.7       4.7
CAM-170 *        dropout    34        12.9       9.5        16.1      15.3        20.9      21.8
CAM-172 *        dropout    34        36.5      21.8        38.0      31.8        46.6      40.8
CAM-174 *        dropout    34        17.8       9.1        19.7      16.1        24.4      23.0
CAM-175 *        dropout    34         9.2       7.9        10.9      11.2        13.8      14.1
CAM-179                -   310         6.0       5.5         5.9       6.0         5.9       6.0
CAM-182                -   310         5.4       4.7         5.3       5.4         5.3       5.3
CAM-183                -   310         7.1       6.4         7.1       7.1         7.2       7.2
CAM-184          dropout   308         8.5       7.3         8.7       8.4         9.0       8.9
CAM-185          dropout   311         3.0       2.3         3.1       3.0         3.3       3.2
CAM-187                -   300         7.7       6.4         7.7       7.9         7.7       7.9
CAM-188                -   300         9.5       8.8         9.5       9.8         9.6       9.5
CAM-194          dropout   308         7.6       5.8         7.8       7.6         8.1       8.1
CAM-201          dropout   311         4.3       3.7         4.5       4.4         4.7       4.7
CAM-202                -   300         4.6       4.0         4.5       4.6         4.5       4.6
CAM-204+CAM-207  dropout   311         8.0       5.9         7.9       7.8         8.1       7.9
CAM-205          dropout   311         6.1       4.5         6.1       5.8         6.4       6.2
CAM-206          dropout   311         8.5       4.3         8.6       6.3         8.9       7.2
CAM-221                -   310         4.7       3.8         4.7       4.6         4.7       4.6
CAM-222                -   310         4.5       3.9         4.4       4.5         4.4       4.4
CAM-226                -   300        14.1      12.8        14.2      14.4        14.3      14.6
CAM-227          dropout   301         3.5       3.0         3.7       3.7         3.9       3.9
  1 h ahead, cameras with 72+ scored hours (44): model better than the pattern by 0.1 point or more on 43, worse on 0
  3 h ahead, cameras with 72+ scored hours (44): model better than the pattern by 0.1 point or more on 23, worse on 5
  6 h ahead, cameras with 72+ scored hours (44): model better than the pattern by 0.1 point or more on 16, worse on 3

########## speed, cameras with usable speed (D11): 43 cameras with a scored hour; reporting nothing on the scored days: CAM-143
                  family hours pattern 1 h model 1 h pattern 3 h model 3 h pattern 6 h model 6 h
CAM-001                -   310         5.9       5.3         5.9       5.9         5.9       5.9
CAM-002                -   310        10.3       8.2        10.4      10.1        10.2      10.3
CAM-015                -   310         5.5       4.5         5.5       5.3         5.6       5.6
CAM-016                -   310         3.9       3.1         4.0       3.8         4.0       4.0
CAM-021          dropout   294         5.9       5.6         5.8       6.0         5.9       6.1
CAM-022          dropout   294         8.7       7.6         8.7       8.7         8.6       8.8
CAM-027          dropout   294        10.6       9.0        10.7      10.8        10.6      10.9
CAM-028          dropout   294         8.5       7.1         8.6       8.4         8.6       8.7
CAM-084          dropout   311         7.3       6.8         7.3       7.1         7.4       7.3
CAM-090          dropout   309         5.4       4.0         5.4       5.0         5.5       5.3
CAM-122                -   310         6.2       4.7         6.2       5.7         6.3       5.9
CAM-123                -   310         6.8       4.9         6.8       6.0         6.9       6.3
CAM-124                -   310         9.1       6.1         9.2       8.0         9.2       8.2
CAM-125                -   310        55.7      13.4        56.3      26.8        56.9      34.4
CAM-126                -   305         4.6       4.2         4.6       4.6         4.7       4.6
CAM-127          dropout   149        11.9      13.1        11.9      12.3        11.9      11.9
CAM-128                -   305         5.7       4.5         5.7       5.4         5.6       5.4
CAM-141                -   295         8.0       7.7         8.0       7.8         8.1       8.2
CAM-151                -   310         4.4       3.6         4.4       4.3         4.4       4.4
CAM-154                -   305         3.3       2.8         3.3       3.2         3.2       3.2
CAM-162                -   310         5.8       5.2         5.7       5.8         5.7       5.8
CAM-165                -   310         4.2       3.7         4.2       4.2         4.3       4.2
CAM-166                -   310         5.0       4.7         5.1       5.1         5.1       5.0
CAM-170 *        dropout    34        11.6       8.4        11.6      10.5        11.6      12.2
CAM-172 *        dropout    33        15.6      21.0        15.6      16.8        15.6      15.5
CAM-174 *        dropout    34         9.0       5.2         9.0       8.0         9.0       9.0
CAM-175 *        dropout    34         5.6       4.5         5.6       5.8         5.6       5.8
CAM-179                -   310         6.6       5.2         6.6       6.2         6.6       6.6
CAM-182                -   310         4.8       4.5         4.8       5.1         4.8       4.9
CAM-183                -   310         9.5       8.3         9.6       9.1         9.5       9.3
CAM-184          dropout   293         4.8       4.1         4.8       4.7         4.9       4.8
CAM-185          dropout   311         3.3       3.0         3.2       3.2         3.3       3.3
CAM-187                -   300         5.2       4.9         5.2       4.9         5.2       5.1
CAM-188                -   300         6.8       6.3         6.8       6.4         6.9       6.6
CAM-194          dropout   308         9.6       7.9         9.7       9.4         9.8       9.9
CAM-201          dropout   311         5.1       4.1         5.2       4.9         5.2       5.2
CAM-202                -   300         4.4       4.2         4.4       4.5         4.5       4.5
CAM-204+CAM-207  dropout   311         9.0       7.1         9.1       8.0         9.2       8.0
CAM-205          dropout   311         8.6       4.9         8.7       5.4         8.8       5.6
CAM-206          dropout   311         8.3       4.6         8.4       5.6         8.4       5.7
CAM-221                -   310         8.1       6.4         8.1       7.9         8.1       7.9
CAM-222                -   310         8.6       6.7         8.6       8.4         8.7       8.6
CAM-227          dropout   301         7.4       6.0         7.4       7.0         7.5       7.3
  1 h ahead, cameras with 72+ scored hours (39): model better than the pattern by 0.1 point or more on 38, worse on 1
  3 h ahead, cameras with 72+ scored hours (39): model better than the pattern by 0.1 point or more on 26, worse on 4
  6 h ahead, cameras with 72+ scored hours (39): model better than the pattern by 0.1 point or more on 14, worse on 6
```

Final week (`step7_cameras.py --final`):

```text
scored days 17 Oct to 23 Oct, forecasts at every full hour (168). Hourly means of what the camera reports; error = mean absolute error / camera median, %; pattern and model on the same bins.

########## volume: 48 cameras with a scored hour; reporting nothing on the scored days: CAM-143, CAM-144
                  family hours pattern 1 h model 1 h pattern 3 h model 3 h pattern 6 h model 6 h
CAM-001                -   168         5.8       4.1         5.8       5.4         5.8       5.9
CAM-002                -   168        12.5       7.7        12.7      12.0        12.9      13.0
CAM-015                -   168         6.8       4.3         6.9       6.4         6.9       7.2
CAM-016                -   168         7.1       3.9         7.1       6.2         7.2       7.3
CAM-021          dropout   140         6.2       4.0         6.2       5.9         6.2       6.4
CAM-022          dropout   140         6.8       4.4         6.9       6.2         6.9       6.7
CAM-027          dropout   167        10.0       6.2        10.0       9.7        10.1      11.0
CAM-028          dropout   167         8.3       4.9         8.3       8.0         8.4       9.3
CAM-080          dropout   167        31.5      23.9        31.4      31.0        30.7      30.4
CAM-084          dropout   168         6.5       4.8         6.6       6.2         6.6       6.3
CAM-088                -   165        21.1      17.6        20.3      21.7        19.6      20.5
CAM-089                -   165        23.5      16.7        22.4      22.1        21.3      20.7
CAM-090          dropout   167         5.9       2.7         6.0       3.8         6.0       4.2
CAM-122                -   159         7.8       5.7         7.7       7.7         7.7       7.8
CAM-123                -   159         8.8       6.2         8.8       8.7         8.8       9.0
CAM-124                -   159        11.4       5.8        11.5       8.9        11.7      10.8
CAM-125                -   159        11.7       7.8        11.8      11.1        12.0      11.3
CAM-126                -   168         8.0       5.6         8.0       7.6         8.1       8.4
CAM-127          dropout   107        36.2      23.1        36.7      30.9        36.7      31.5
CAM-128                -   168         8.8       5.4         8.8       8.3         8.8       9.4
CAM-141                -   168        11.7       8.9        11.7      10.8        11.8      11.4
CAM-150                -   168        30.0      23.3        30.8      27.7        30.6      28.4
CAM-151                -   168         9.5       5.8         9.5       8.2         9.6       9.3
CAM-154                -   168         7.5       4.7         7.5       7.1         7.5       7.5
CAM-162 *              -    27         8.4       6.0         8.5       8.4         7.6       7.7
CAM-165                -   163        12.1       7.0        12.2      11.0        12.4      11.5
CAM-166                -   163        16.2       9.7        16.3      15.6        16.6      15.6
CAM-170          dropout   168        20.4      11.0        20.7      20.0        21.1      22.5
CAM-172          dropout   168        27.5      15.8        27.5      23.5        27.8      25.7
CAM-174          dropout   168        17.4       8.6        17.4      16.4        17.7      18.6
CAM-175          dropout   168        13.6       8.9        13.7      13.6        14.0      14.2
CAM-179                -   168         7.9       5.3         7.9       7.6         7.8       7.8
CAM-182                -   168         5.9       4.4         5.9       5.7         5.8       5.9
CAM-183                -   168        10.1       7.2        10.0       9.3        10.0      10.0
CAM-184          dropout   162         5.0       3.4         5.0       4.6         5.1       5.0
CAM-185          dropout   128         4.6       2.3         4.7       3.5         4.7       4.0
CAM-187                -   168        12.9       7.3        13.0       9.3        13.3      11.9
CAM-188                -   168        12.2       8.7        12.2      10.5        12.4      11.7
CAM-194          dropout   117        14.0       9.1        14.3      15.0        14.6      16.7
CAM-201          dropout   125        11.3       5.5        11.4       9.3        11.6      11.3
CAM-202                -   168         9.1       5.6         9.1       8.5         9.0       8.7
CAM-204+CAM-207  dropout   129        21.0      13.1        21.3      19.9        21.9      22.6
CAM-205          dropout   127        11.6       7.3        11.7      11.9        12.0      12.5
CAM-206          dropout   126        19.6       7.1        19.4      12.4        19.8      15.7
CAM-221                -   168         6.5       4.7         6.6       6.3         6.6       6.8
CAM-222                -   168         5.9       4.4         5.9       5.7         6.0       5.9
CAM-226                -   168        17.7      11.8        17.9      16.0        18.1      17.6
CAM-227          dropout   168         4.8       3.0         4.8       4.2         4.8       4.5
  1 h ahead, cameras with 72+ scored hours (47): model better than the pattern by 0.1 point or more on 47, worse on 0
  3 h ahead, cameras with 72+ scored hours (47): model better than the pattern by 0.1 point or more on 41, worse on 3
  6 h ahead, cameras with 72+ scored hours (47): model better than the pattern by 0.1 point or more on 22, worse on 18

########## speed, cameras with usable speed (D11): 43 cameras with a scored hour; reporting nothing on the scored days: CAM-143
                  family hours pattern 1 h model 1 h pattern 3 h model 3 h pattern 6 h model 6 h
CAM-001                -   168         9.0       5.4         9.1       7.2         9.2       7.7
CAM-002                -   168        12.4       8.0        12.4      11.2        12.5      11.2
CAM-015                -   168         7.8       4.7         7.9       6.9         7.9       7.6
CAM-016                -   168         5.7       3.3         5.7       4.5         5.6       5.0
CAM-021          dropout   140         7.6       5.4         7.6       7.2         7.6       7.5
CAM-022          dropout   140        11.6       7.1        11.5       9.9        11.6      10.8
CAM-027          dropout   167        12.9       8.4        12.8      11.7        12.8      12.3
CAM-028          dropout   167         9.7       6.2         9.7       8.7         9.8       9.6
CAM-084          dropout   168         7.9       6.5         7.9       7.0         7.6       7.1
CAM-090          dropout   167         6.3       4.7         6.4       6.0         6.4       6.1
CAM-122                -   159         9.5       5.9         9.6       8.8         9.7       9.8
CAM-123                -   159        10.5       6.0        10.6       9.3        10.8      10.8
CAM-124                -   159        13.8       7.2        13.8      11.9        14.1      15.0
CAM-125                -   159        40.0       8.6        39.6      14.1        39.4      15.8
CAM-126                -   168         8.7       5.9         8.8       7.9         9.0       8.7
CAM-127          dropout    75        14.2      13.5        14.2      14.2        14.2      14.3
CAM-128                -   168        10.0       6.4        10.1       9.0        10.2      10.2
CAM-141                -   168        14.2       9.7        14.3      12.1        14.0      12.7
CAM-151                -   168        12.8       7.8        12.8      11.2        12.9      12.6
CAM-154                -   168         6.8       4.2         6.8       6.1         6.8       6.8
CAM-162 *              -    27         8.8       7.3         9.1       9.0         9.2       9.4
CAM-165                -   163        14.9       7.6        15.1      13.3        15.5      15.2
CAM-166                -   163        21.1      10.2        21.3      18.5        21.7      21.6
CAM-170          dropout   168        18.7      11.9        18.9      16.7        19.7      19.2
CAM-172          dropout   163        19.7      18.8        19.8      19.7        19.2      18.8
CAM-174          dropout   168        12.2       7.0        12.2       9.9        12.4      11.4
CAM-175          dropout   168        10.2       6.1        10.3       8.7        10.3       9.8
CAM-179                -   168        11.5       6.0        11.6       9.2        11.6      10.7
CAM-182                -   168         8.0       5.2         8.0       6.9         8.0       7.2
CAM-183                -   168        10.8       9.0        10.8      10.3        10.7      10.4
CAM-184          dropout   162         3.9       3.2         4.0       3.7         4.0       3.9
CAM-185          dropout   128         4.1       3.4         4.1       3.5         4.2       3.9
CAM-187                -   168         7.2       5.7         7.2       6.9         7.3       7.3
CAM-188                -   168         9.9       7.0         9.8       7.7         9.7       8.2
CAM-194          dropout   117        19.2      10.1        19.5      16.8        20.0      20.5
CAM-201          dropout   125         6.1       4.7         6.1       5.8         6.1       6.3
CAM-202                -   168         9.6       6.1         9.7       8.7         9.8       9.5
CAM-204+CAM-207  dropout   129        15.2       8.9        15.3      13.8        15.7      16.1
CAM-205          dropout   127         9.6       6.1         9.6       9.0         9.6       9.9
CAM-206          dropout   126         9.6       6.4         9.6       8.7         9.6       9.6
CAM-221                -   168        15.6       8.9        15.7      14.3        15.9      15.8
CAM-222                -   168        14.9       9.0        15.1      14.0        15.4      15.4
CAM-227          dropout   168         8.6       5.9         8.6       7.7         8.6       8.5
  1 h ahead, cameras with 72+ scored hours (42): model better than the pattern by 0.1 point or more on 42, worse on 0
  3 h ahead, cameras with 72+ scored hours (42): model better than the pattern by 0.1 point or more on 41, worse on 0
  6 h ahead, cameras with 72+ scored hours (42): model better than the pattern by 0.1 point or more on 27, worse on 6
```
