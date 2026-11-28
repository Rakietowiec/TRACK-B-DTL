# The analysis, step by step

Each folder holds the scripts of one step of the project, in the order they were done. The
decisions each step led to are in [../notes/DECISIONS.md](../notes/DECISIONS.md), and what to do at
each step and what the literature says in [../notes/STEPS.md](../notes/STEPS.md). Run every script
from the repository's top folder, for example
`python analysis/step7_results/step7_results.py data/DTL_phase2_data/track_b`.

| Folder | Step | What its scripts do |
|---|---|---|
| `step0_scan/` | 0. First look | Scan the static files and the traffic table; basic checks (all 27 days, descriptive only) |
| `step1_data/` | 1. Understand the data | Counts against Track A's raw frames, dusk, how predictable traffic is, space, what cameras share, the network index, other signals |
| `step2_cleaning/` | 2. Cleaning rules | Holidays, weekly curve against day types, the dropout, which speeds to trust, gaps, blind cameras, low volume |
| `step3_evaluation/` | 3. Evaluation design | The road legs, what "network level" means, whether a level term follows a changed camera, the baselines on the backtest |
| `step4_model/` | 4. The model | Which pieces on top of the pattern help, at which hour ahead |
| `step5_fill_in/` | 5. Filling in | Hidden cameras against the leg baseline; hidden stretches and single bins; whether the gap test leaks |
| `step7_results/` | 7. Results | The results tables for the write-up (`--final` for the final week), and the table per camera |

Step 6 (the 80% intervals) is `step6_intervals.py` in the top folder, because `forecast.py` uses its
intervals. The code that the steps share, and the two commands for new data (`forecast.py`,
`fill.py`), are in the top folder as well; the tests are in `tests/`.

Every script starts with three lines that put the top folder and the step folders on Python's
search path, so that a script can use another step's code.

## Every step, in order

From the top folder, with the data pack at `data/DTL_phase2_data` (in PowerShell write
`$D = "data\DTL_phase2_data\track_b"` and `$A = "data\DTL_phase2_data\track_a"`, and `mkdir out`).
The scripts print aggregated numbers only; a few also save them to `out/` (ignored by git).

```bash
D=data/DTL_phase2_data/track_b
A=data/DTL_phase2_data/track_a
mkdir -p out

# Step 0: first look (all 27 days, descriptive only)
python analysis/step0_scan/scan_static.py $D                 # static files; writes leg_cameras.txt, which the next one reads
python analysis/step0_scan/scan_traffic.py $D out/scan.json
python analysis/step0_scan/scan_checks.py $D

# Step 1: understand the data (training weeks only, D17)
python analysis/step1_data/step1_counts.py $A out/step1_counts.json                 # reads Track A's raw frames
python analysis/step1_data/step1_dusk.py $D out/step1_dusk.json
python analysis/step1_data/step1_predictability.py $D out/step1_predictability.json
python analysis/step1_data/step1_space.py $D out/step1_space.json
python analysis/step1_data/step1_remainder.py $D out/step1_remainder.json           # what is left after the pattern
python analysis/step1_data/step1_network.py $D out/step1_network.json               # city index, lead-lag, slowdowns
python analysis/step1_data/step1_signals.py $D out/step1_signals.json               # moving share, unusual days, blind cameras

# Step 2: cleaning rules
python analysis/step2_cleaning/step2_calendar.py $D         # does a holiday look like a Sunday?
python analysis/step2_cleaning/step2_weekly.py $D           # one continuous weekly curve against day types
python analysis/step2_cleaning/step2_dropout.py $D          # how well the automatic dropout rule works
python analysis/step2_cleaning/step2_speed.py $D            # which speed readings can be trusted
python analysis/step2_cleaning/step2_gaps.py $D             # zeros, missing speed, gaps, outages, partial bins
python analysis/step2_cleaning/step2_blind.py $D            # cameras that report but see almost nothing
python analysis/step2_cleaning/step2_low.py $D              # sustained low volume

# Step 3: evaluation design
python analysis/step3_evaluation/step3_legs.py $D out/step3_legs.json     # what the fill-in baseline works with
python analysis/step3_evaluation/step3_index.py $D                        # what network level should mean
python analysis/step3_evaluation/step3_level.py $D                        # does a level term follow a camera that changed?
python evaluate.py $D                                                     # the bench checks that the live rules do not look ahead
python analysis/step3_evaluation/step3_baselines.py $D                    # the baselines on the bench, 1 to 6 hours ahead

# Step 4: the model
python analysis/step4_model/step4_levels.py $D              # which pieces on top of the pattern help, at which hour ahead
python model.py $D                                          # the model alone; checks it equals step4_levels' chosen version

# Step 5: filling in
python analysis/step5_fill_in/step5_fillin.py $D            # hidden cameras against the leg baseline
python analysis/step5_fill_in/step5_gaps.py $D              # fill.py tested by hiding stretches of real readings
python analysis/step5_fill_in/step5_leakage.py $D           # whether that test lets in information

# Step 6: intervals
python step6_intervals.py $D                                # 80% intervals: seven versions, coverage and width

# Step 7: results (add --final for the final week, --rehearse for the same code path a week earlier)
python analysis/step7_results/step7_results.py $D
python analysis/step7_results/step7_cameras.py $D
```
