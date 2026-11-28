"""Before Step 3: what should "network-level traffic" be? (D24)

The brief asks for network-level forecasts without defining the term. Step 1.6 looked at the
average over cameras of value / camera median. But cameras come and go (outages, the masked
dropout bins, blind spells), and an average over whoever reports changes with who reports.
Three ways to deal with that, tested here:

  A  reporting   average over the cameras reporting in the bin
  B  pattern     every camera counts in every bin; one that isn't reporting is given its usual
                 value for that time (its pattern)
  C  shared      as B, but the missing camera's pattern is moved by the departure the reporting
                 cameras share at that moment (log scale)

(A fixed panel of always-on cameras is a fourth way; it is described at the end rather than
tested, because it measures a different, smaller network.)

Test: take the bins where nearly every camera reports, so the full value is known. Remove cameras
from them using real availability patterns (which cameras were reporting 1, 2, 3, 7 or 14 days
earlier or later at the same time of day), compute A, B and C from what is left, and compare
with the full value.

Also: does it matter whether each camera or each site counts once?

Speed on the 44 cameras D11 keeps; volume on all 50 with dropout bins (hindsight), blind bins
(D12) and edge bins (D13) masked. Patterns are built for each day from the other days (Step 1.5).
Training weeks only (D17).

Usage:  python analysis/step3_evaluation/step3_index.py data/DTL_phase2_data/track_b
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import sys
import warnings

import numpy as np
import pandas as pd

from clean import trusted_tables
from load import load_static, load_traffic
from tables import BINS_PER_DAY, camera_tables, leave_one_day_out, usual_pattern

SHIFT_DAYS = [-14, -7, -3, -2, -1, 1, 2, 3, 7, 14]


def main(track_b_dir):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    T = camera_tables(load_traffic(track_b_dir))
    L, R = T["local"], T["reported"]
    C = trusted_tables(T, usual_pattern, hindsight=True)
    S, V = C["speed"], C["volume"]
    cams = load_static(track_b_dir, "cameras").set_index("camera_code")

    for name, t in [("speed", S), ("volume", V)]:
        med = t.median()
        rel = (t / med).to_numpy()
        pat = (leave_one_day_out(t, L) / med).to_numpy()
        have = ~np.isnan(rel) & ~np.isnan(pat)
        n_cam = have.sum(axis=1)
        full_min = int(np.quantile(n_cam, 0.9))
        full = np.where(n_cam >= full_min)[0]
        print(f"\n=== {name}: {t.shape[1]} cameras; cameras with a value per bin: median {int(np.median(n_cam))}, "
              f"range {n_cam.min()}-{n_cam.max()}; full bins (at least {full_min} cameras): {len(full):,}")
        rows = []
        for d in SHIFT_DAYS:
            src = full + d * BINS_PER_DAY
            ok = (src >= 0) & (src < len(rel))
            for ti, si in zip(full[ok], src[ok]):
                a_t = have[ti]
                keep = a_t & have[si]
                lost = int(a_t.sum() - keep.sum())
                if lost == 0 or keep.sum() < 5:
                    continue
                truth = rel[ti, a_t].mean()
                gone = a_t & ~keep
                pos = keep & (rel[ti] > 0) & (pat[ti] > 0)      # a zero volume has no log (fixed after review)
                shared = np.exp(np.mean(np.log(rel[ti, pos]) - np.log(pat[ti, pos]))) if pos.any() else 1.0
                rows.append({"lost": lost, "truth": truth,
                             "A reporting": rel[ti, keep].mean(),
                             "B pattern": (rel[ti, keep].sum() + pat[ti, gone].sum()) / a_t.sum(),
                             "C shared": (rel[ti, keep].sum() + shared * pat[ti, gone].sum()) / a_t.sum()})
        r = pd.DataFrame(rows)
        ways = ["A reporting", "B pattern", "C shared"]
        err = r[ways].sub(r.truth, axis=0).abs().div(r.truth, axis=0) * 100
        band = pd.cut(r.lost, [1, 3, 6, 11, 21, 100], right=False,
                      labels=["1-2 cameras lost", "3-5", "6-10", "11-20", "over 20"])
        tab = err.groupby(band, observed=True).mean()
        tab["cases"] = band.value_counts()
        tab.loc["all cases"] = list(err.mean()) + [len(r)]
        print("  error against the full value, % (mean):")
        print(tab.round(2).to_string())
        print(f"  for scale: the index's own bin-to-bin noise is about {np.nanstd(np.diff(np.nanmean(rel, axis=1))) / np.sqrt(2) * 100:.1f}% "
              "(every camera reporting)")

        # Each camera once, or each site once?
        site = cams.site.reindex(t.columns)
        by_cam = np.nanmean(rel, axis=1)
        by_site = (t / med).T.groupby(site.to_numpy()).mean().T.mean(axis=1).to_numpy()
        both = ~np.isnan(by_cam) & ~np.isnan(by_site)
        print(f"  each camera once vs each site once ({site.nunique()} sites): correlation {np.corrcoef(by_cam[both], by_site[both])[0, 1]:.3f}, "
              f"typical difference {np.median(np.abs(by_cam[both] / by_site[both] - 1)) * 100:.1f}%")

        # A fixed panel: how often is it complete?
        steady = t.columns[t.notna().mean() >= 0.9]
        complete = t[steady].notna().all(axis=1).mean()
        print(f"  a fixed panel of the {len(steady)} cameras with a value in at least 90% of bins is complete in {complete:.0%} of bins")


if __name__ == "__main__":
    main(sys.argv[1])
