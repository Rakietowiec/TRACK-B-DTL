# Archive

Retired code, kept so the project's history can be checked. Nothing here is used by the current
scripts. See [notes/HISTORY.md](../notes/HISTORY.md) for why each was replaced.

| File | Used for | Replaced by | Why |
|---|---|---|---|
| `pq_min.py` | first data scan | `load.py` (pandas + pyarrow) | D3: standard libraries. It was written because pyarrow couldn't be installed in the cloud workspace. |
| `load_check.py` | checking `pq_min.py` | `check_reader.py` | Checked `pq_min.py` against the file's footer statistics (counts, min, max). The new check compares every value. |
| `dropout_cameras.py` | Step 1 and Step 2 volume (was `tables.dropout_cameras`) | `clean.detect_dropout` via `clean.without_dropout` | It judged whole cameras after a hand-picked date, so it couldn't run on new data, and it dropped the 20 cameras' good bins with the bad ones. |
| `step4_levels_v1.py` | first comparison of the levels on the bench | `step4_levels.py` second version | Least squares only and a hand-written per-camera solve; the second version fits through scikit-learn, adds the robust cost D15 asks for, the pull strengths and the camera-by-camera detail. |
