"""Rerun every test and every results script, and check the output against the files in results/.

The results in results/ (and RESULTS.md, which holds the same text) need no data to read. To check
them, anyone with the organisers' data pack runs this one command. It runs the four tests and the
results scripts one after another in this process, writes each script's output to reproduced/,
and says for each whether it is identical to the file in results/. It takes about 25 minutes on
two cores, and loads the final week (17-23 Oct) for the final-week tables.

Usage:  python reproduce.py data/DTL_phase2_data/track_b
        python reproduce.py data/DTL_phase2_data/track_b --write    also copy the outputs into results/
                                                                    (only when the code changed on purpose)
"""
import contextlib
import gc
import io
import runpy
import shutil
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEP5, STEP7 = "analysis/step5_fill_in", "analysis/step7_results"

TESTS = [("test_clean", "tests/test_clean.py", False),             # name, script, needs the data
         ("test_fill", "tests/test_fill.py", False),
         ("test_forecast", "tests/test_forecast.py", True),
         ("test_backtest", "tests/test_backtest.py", True)]

RESULTS = [("backtest", f"{STEP7}/step7_results.py", []),          # name in results/, script, options after the data folder
           ("backtest_cameras", f"{STEP7}/step7_cameras.py", []),
           ("intervals", "step6_intervals.py", []),
           ("fill_gaps", f"{STEP5}/step5_gaps.py", []),
           ("fill_leakage", f"{STEP5}/step5_leakage.py", []),
           ("fill_cameras", f"{STEP5}/step5_fillin.py", []),
           ("baselines", "analysis/step3_evaluation/step3_baselines.py", []),
           ("final_week", f"{STEP7}/step7_results.py", ["--final"]),
           ("final_week_cameras", f"{STEP7}/step7_cameras.py", ["--final"]),
           ("final_week_intervals", "step6_intervals.py", ["--final"])]


def run(script, args):
    """Run a script as `python script args` would, in this process. Returns (exit code, output)."""
    out, err = io.StringIO(), io.StringIO()
    argv, code = sys.argv, 0
    sys.argv = [str(ROOT / script), *args]
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            runpy.run_path(str(ROOT / script), run_name="__main__")
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except Exception:                                   # a failed assert in a test, or a crash
        code = 1
        err.write(traceback.format_exc())
    finally:
        sys.argv = argv
        gc.collect()
    return code, out.getvalue(), err.getvalue()


def lines(text):
    return [line.rstrip() for line in text.splitlines()]


def main(data, write=False):
    reproduced = ROOT / "reproduced"
    reproduced.mkdir(exist_ok=True)
    print(f"data: {data}; outputs go to {reproduced}")
    failed = []
    for name, script, needs_data in TESTS:
        start = time.time()
        code, text, err = run(script, [data] if needs_data else [])
        (reproduced / f"{name}.txt").write_text(text + err, encoding="utf-8")
        verdict = "passed" if code == 0 else f"FAILED (see reproduced/{name}.txt)"
        if verdict == "FAILED":
            failed.append(name)
        print(f"  {name:22s} {verdict}  ({time.time() - start:.0f} s)", flush=True)
    for name, script, options in RESULTS:
        start = time.time()
        code, text, err = run(script, [data, *options])
        (reproduced / f"{name}.txt").write_text(text, encoding="utf-8")
        if err.strip():
            (reproduced / f"{name}.err").write_text(err, encoding="utf-8")
        kept = ROOT / "results" / f"{name}.txt"
        if code != 0:
            verdict = f"FAILED (exit {code}, see reproduced/{name}.err)"
        elif not kept.exists():
            verdict = "no file in results/ to compare with"
        else:
            mine, theirs = lines(text), lines(kept.read_text(encoding="utf-8"))
            first = next((i for i, (a, b) in enumerate(zip(mine, theirs)) if a != b), None)
            if first is None and len(mine) == len(theirs):
                verdict = "identical to results/"
            else:
                at = first if first is not None else min(len(mine), len(theirs))
                verdict = f"DIFFERENT from results/ from line {at + 1}"
        if verdict != "identical to results/":
            failed.append(name)
        print(f"  {name:22s} {verdict}  ({time.time() - start:.0f} s)", flush=True)
        if write and code == 0:
            shutil.copyfile(reproduced / f"{name}.txt", kept)
    print("\nall tests pass and every result is identical to results/" if not failed else f"\nnot as expected: {', '.join(failed)}")
    return not failed


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(0 if main(sys.argv[1], "--write" in sys.argv[2:]) else 1)
