# Results, as the scripts printed them

Each file is the printed output of one script, saved by `reproduce.py`, from the code in this
repository. They need no data to read. `RESULTS.md` in the top folder holds the same text with a
short guide; the write-up's figures come from these files.

| File | Script | What it shows | RESULTS.md |
|---|---|---|---|
| `backtest.txt` | `analysis/step7_results/step7_results.py` | Forecasts on the backtest (4-16 Oct): the model against last value, last week and the pattern; breakdowns; network level | 1 |
| `backtest_cameras.txt` | `analysis/step7_results/step7_cameras.py` | The same, camera by camera | 6 |
| `final_week.txt` | `step7_results.py --final` | The same on the final week (17-23 Oct) | 2 |
| `final_week_cameras.txt` | `step7_cameras.py --final` | The final week, camera by camera | 6 |
| `intervals.txt` | `step6_intervals.py` | The 80% intervals on the backtest: coverage and width, seven versions, network level | 3 |
| `final_week_intervals.txt` | `step6_intervals.py --final` | The same on the final week | 3 |
| `fill_gaps.txt` | `analysis/step5_fill_in/step5_gaps.py` | Filling in hidden stretches of 1-24 hours and single bins | 4 |
| `fill_leakage.txt` | `analysis/step5_fill_in/step5_leakage.py` | Whether that test lets in what a real gap would not have | 4 |
| `fill_cameras.txt` | `analysis/step5_fill_in/step5_fillin.py` | Whole cameras hidden for a day, against the brief's interpolation along road legs | 4 |
| `baselines.txt` | `analysis/step3_evaluation/step3_baselines.py` | The baselines in detail, and how often the dropout is forecast | 5 |

To check them against the data pack: `python reproduce.py data/DTL_phase2_data/track_b` (README.md,
"Reproducing the results").

Errors are mean absolute errors as a share of the camera's median, in %, unless a table says
otherwise; "1 h" to "6 h" are hours ahead. These are summary tables only: no reading of the data
pack is in them.
