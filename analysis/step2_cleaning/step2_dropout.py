"""Step 2.1: how well does the automatic dropout rule (clean.detect_dropout) work?

On the training weeks (D17):
  1. Reference onset per camera (second version): the first :10/:25/:40/:55 bin that reads under
     30% of the mean of the two bins before it, where those two average at least 10 vehicles, and
     after which at least 80% of the next 24 such bins are also under 30%. (The first version
     only asked for four low bins in a row, which noise on a quiet camera can produce.)
  2. For each version of the rule (all three are kept here for comparison): cameras flagged, delay after the reference onset, hours flagged
     where there is no dropout (false alarms), and hours not flagged after the onset (missed).
  3. A cold start: the rule run on data that begins on 12 Oct 00:00, in the middle of the fault, as
     the organisers' later days will.
  4. The size of the effect in flagged bins: volume as a share of the two bins before it. This is
     the factor the model uses for those bins (D10).

Usage:  python analysis/step2_cleaning/step2_dropout.py data/DTL_phase2_data/track_b
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import sys

import numpy as np
import pandas as pd

from clean import detect_dropout, dropout_bins
from load import LOCAL_TZ, load_traffic
from tables import camera_tables

VERSIONS = {
    "first version (3 h window, on 0.5, off 0.8, no floor)": dict(window_bins=36, on=0.5, off=0.8, min_other_mean=0.0, recent_bins=0),
    "second version (3 h window, on 0.25, off 0.6, floor 10)": dict(window_bins=36, on=0.25, off=0.6, min_other_mean=10.0, recent_bins=0),
    "third version (2 h window, on 0.25, off 0.6, floor 10)": dict(window_bins=24, on=0.25, off=0.6, min_other_mean=10.0, recent_bins=0),
    "fourth version (the third; on only while the other positions still read normally)": dict(),
}


def reference_onsets(V, local):
    third = np.asarray(local.minute % 15 == 10)
    before = (V.shift(1) + V.shift(2)) / 2
    out = {}
    for c in V.columns:
        share = (V[c] / before[c])[third & (before[c] >= 10).to_numpy()]
        low = (share < 0.3).to_numpy()
        for i in np.where(low)[0]:
            nxt = low[i + 1:i + 25]
            if len(nxt) >= 12 and nxt.mean() >= 0.8:
                out[c] = share.index[i]
                break
    return pd.Series(out)


def fmt(t):
    return t.tz_convert(LOCAL_TZ).strftime("%d %b %H:%M")


def evaluate(V, L, ref, params):
    active, phase_of = detect_dropout(V, L, **params)
    truth = pd.DataFrame(False, index=V.index, columns=V.columns)
    for c, t in ref.items():
        truth.loc[truth.index >= t, c] = True
    has_data = V.notna()
    false_h = (active & ~truth & has_data).sum() * 5 / 60
    missed_h = (~active & truth & has_data).sum() * 5 / 60
    delays = {}
    for c, t in ref.items():
        after = active[c][active.index >= t]
        if after.any():
            delays[c] = (after.idxmax() - t) / pd.Timedelta(hours=1)
    return active, phase_of, pd.Series(delays), false_h, missed_h


def main(track_b_dir):
    T = camera_tables(load_traffic(track_b_dir))
    V, L = T["vehicles"], T["local"]
    ref = reference_onsets(V, L)
    print(f"cameras with a reference onset: {len(ref)}")
    print("  " + ", ".join(f"{c} {fmt(t)}" for c, t in ref.sort_values().items()))

    keep = None
    for name, params in VERSIONS.items():
        active, phase_of, d, false_h, missed_h = evaluate(V, L, ref, params)
        print(f"\n=== {name}")
        print(f"  affected cameras flagged: {len(d)} of {len(ref)}; delay after onset: median {d.median():.1f} h, "
              f"max {d.max():.1f} h ({d.idxmax()})")
        fa = false_h[false_h > 0].sort_values(ascending=False)
        print(f"  false alarms: {fa.sum():.0f} camera-hours on {len(fa)} cameras"
              + (": " + ", ".join(f"{c} {h:.0f} h" for c, h in fa.items()) if len(fa) else ""))
        mi = missed_h[missed_h > 0].sort_values(ascending=False)
        print(f"  missed after onset: {mi.sum():.0f} camera-hours on {len(mi)} cameras"
              + (": " + ", ".join(f"{c} {h:.0f} h" for c, h in mi.head(6).items()) if len(mi) else ""))
        keep = (active, phase_of, params)

    # Factor in flagged bins (current version).
    active, phase_of, params = keep
    hit = dropout_bins(active, phase_of, L)
    share = (V / ((V.shift(1) + V.shift(2)) / 2)).where(hit)
    per_cam = share.median().dropna().sort_values()
    print(f"\ncurrent version, volume in flagged bins as a share of the two bins before: median "
          f"{share.stack().median():.3f}; per camera {per_cam.min():.3f} to {per_cam.max():.3f}")

    # Cold start in the middle of the fault (current version).
    start = pd.Timestamp("2026-10-12 00:00", tz=LOCAL_TZ)
    sub = np.asarray(L >= start)
    a2, _ = detect_dropout(V[sub], L[sub], **params)
    already = [c for c in ref.index if ref[c] < start]
    late = {c: (a2[c].idxmax() - start) / pd.Timedelta(hours=1) for c in already if a2[c].any()}
    falses = [c for c in a2.columns if a2[c].any() and c not in ref.index]
    print(f"cold start on 12 Oct 00:00: {len(late)} of {len(already)} cameras already in the fault flagged; "
          f"hours after the start: median {np.median(list(late.values())):.1f}, max {max(late.values()):.1f}; "
          f"false alarms: {falses or 'none'}")


if __name__ == "__main__":
    main(sys.argv[1])
