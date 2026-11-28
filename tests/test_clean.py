"""Checks of the cleaning rules on made-up data with known faults (no data file needed).

Each case came out of the independent review: a fault is planted, and the rule must
flag it. Where a test also checks that nothing else is flagged, it does so for the cameras it
names (often one), not for every camera and bin.

Usage:  python tests/test_clean.py
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import numpy as np
import pandas as pd

import clean

IDX = pd.date_range("2026-10-01", periods=288 * 3, freq="5min", tz="UTC")
LOCAL = IDX.tz_convert("Asia/Kolkata")
BASE = 300 + 200 * np.sin(np.arange(len(IDX)) / 288 * 2 * np.pi)       # 100 to 500 vehicles a bin
PHASE = np.asarray(LOCAL.minute % 15)
ONSET = 400                                                            # row where the dropout starts


def cameras():
    """A: blind for 12 hours. B: healthy. C to G: dropout at one position from row ONSET."""
    rng = np.random.default_rng(0)
    v = pd.DataFrame({c: rng.poisson(BASE).astype(float) for c in "ABCDEFG"}, index=IDX)
    v.iloc[348:492, 0] = rng.poisson(1.0, 144)
    for c in "CDEFG":
        v.loc[(PHASE == 10) & (np.arange(len(IDX)) > ONSET), c] *= 0.05
    return v


def test_blind_spell_is_not_a_dropout():
    v = cameras()
    act, phase_of = clean.detect_dropout(v, LOCAL)
    hit = clean.dropout_bins(act, phase_of, LOCAL)
    assert hit["A"].sum() == 0, "a camera whose volume collapses must not be flagged as a dropout"
    assert hit["B"].sum() == 0
    third, _ = clean.detect_dropout(v, LOCAL, recent_bins=0)           # the third version did flag it
    assert clean.dropout_bins(third, _, LOCAL)["A"].sum() > 0


def test_dropout_found_live_and_with_hindsight():
    v = cameras()
    truth = pd.Series((PHASE == 10) & (np.arange(len(IDX)) > ONSET), index=IDX)
    _, live = clean.without_dropout(v, LOCAL)
    assert int(np.argmax(live["C"].to_numpy())) == ONSET + 1, "shared dips flag the first affected bin live"
    assert live[["A", "B"]].values.sum() == 0
    _, hind = clean.without_dropout(v, LOCAL, hindsight=True)
    assert (hind["C"] == truth).all(), "hindsight flags every affected bin and no other"
    family = clean.dropout_family(hind, v.notna())
    assert list(family[family].index) == list("CDEFG")


def test_blind_spell_found():
    v = cameras()
    _, hit = clean.without_dropout(v, LOCAL, hindsight=True)
    expected = pd.DataFrame({c: BASE for c in v.columns}, index=IDX)
    blind = clean.detect_blind(v, v.notna(), expected, dropout=hit, hindsight=True)
    assert blind["A"].sum() == 144 and blind.drop(columns="A").values.sum() == 0
    live = clean.detect_blind(v, v.notna(), expected, dropout=hit)
    assert 120 <= live["A"].sum() <= 144 and not (live["A"] & ~blind["A"]).any(), "live is late, never early"


def test_quiet_camera_is_not_blind():
    rng = np.random.default_rng(1)
    quiet = pd.DataFrame({"Q": rng.poisson(2.0, len(IDX)).astype(float)}, index=IDX)
    expected = pd.DataFrame({"Q": 2.0}, index=IDX)
    quiet.iloc[100:160] = 0                                            # five hours of nothing, by chance or not
    assert clean.detect_blind(quiet, quiet.notna(), expected).values.sum() == 0, "too little expected to judge"


def test_edge_bins():
    r = pd.DataFrame({"a": [1, 1, 0, 1, 1, 0, 0, 1, 1]}).astype(bool)
    assert clean.edge_bins(r)["a"].astype(int).tolist() == [0, 0, 0, 1, 0, 0, 0, 1, 0], "live: first bin after a gap"
    assert clean.edge_bins(r, hindsight=True)["a"].astype(int).tolist() == [0, 1, 0, 1, 1, 0, 0, 1, 0]


def test_low_volume_flag():
    v = cameras()[["B"]]
    v.iloc[300:330] *= 0.3                                             # 2.5 hours at 30%
    expected = pd.DataFrame({"B": BASE}, index=IDX)
    flag, _ = clean.detect_low(v, expected, hindsight=True)
    assert flag.iloc[304:326, 0].all() and flag.iloc[:290, 0].sum() == 0 and flag.iloc[340:, 0].sum() == 0
    live, _ = clean.detect_low(v, expected)
    assert not live.iloc[:300, 0].any() and live.iloc[310:330, 0].all()


def test_speed_rule_needs_enough_readings():
    speed = pd.DataFrame({"few": [0.5, 0.5] + [np.nan] * 498, "slow": [0.5] * 500, "fine": [20.0] * 500})
    reported = pd.DataFrame(True, index=speed.index, columns=speed.columns)
    vehicles = pd.DataFrame(100.0, index=speed.index, columns=speed.columns)
    bad, _ = clean.unusable_speed(speed, reported, vehicles)
    assert "slow" in bad and "fine" not in bad
    assert "few" in bad, "a camera with vehicles but almost never a speed is unusable"
    vehicles["few"] = 1.0                                              # ... unless it simply sees almost nothing
    bad, _ = clean.unusable_speed(speed, reported, vehicles)
    assert "few" not in bad


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok  ", name)
