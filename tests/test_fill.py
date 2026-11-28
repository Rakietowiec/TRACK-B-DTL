"""Tests of fill.py on made-up data: the answers are known because we planted them.

Usage:  python tests/test_fill.py
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import numpy as np
from sklearn.linear_model import HuberRegressor

import fill
import model

N, CAMS = 12 * 24 * 6, 3                         # six days of 5-minute bins, three cameras


def made_up():
    """Pattern 100 with a daily wave; camera 0 runs 20% above its pattern, camera 1 at it, camera 2 10% below."""
    wave = 100 + 40 * np.sin(np.arange(N) * 2 * np.pi / 288)
    P = np.repeat(wave[:, None], CAMS, axis=1)
    Y = P * np.array([1.2, 1.0, 0.9])[None, :]
    return Y, P, np.full(CAMS, 100.0)


def test_sides_count_hours_from_the_readings():
    Y, P, _ = made_up()
    Y[1000:1036, 0] = np.nan                      # a 3-hour gap
    hb, ha, before, after = fill.sides(Y, P)
    assert (hb[1000, 0], ha[1000, 0]) == (1, 3), "first bin of a 3-hour gap: 1 hour from the readings before, 3 from those after"
    assert (hb[1035, 0], ha[1035, 0]) == (3, 1), "last bin: 3 hours from before, 1 from after"
    assert abs(before[1000, 0] - 0.2) < 1e-9 and abs(after[1000, 0] - 0.2) < 1e-9, "both sides see the camera 20% above its pattern"


def test_a_gap_is_filled_from_both_sides_and_far_bins_get_the_pattern():
    Y, P, med = made_up()
    fitted = fill.fit(Y, P, med)
    truth = Y.copy()
    Y[1000:1036, 0] = np.nan                      # 3 hours: both sides within reach
    Y[600:900, 2] = np.nan                        # 25 hours: the middle is more than 6 hours from any reading
    est, low, high, hb, ha = fill.estimate(Y, P, med, *fitted)
    assert np.abs(est[1000:1036, 0] / truth[1000:1036, 0] - 1).max() < 0.02, "a short gap is filled at the camera's level"
    assert (low[1000:1036, 0] <= high[1000:1036, 0]).all(), "the interval's ends are in order"
    assert np.abs(high[1000:1036, 0] / low[1000:1036, 0] - 1).max() < 0.05, "no noise was planted, so the interval is narrow"
    assert (hb[750, 2], ha[750, 2]) == (0, 0) and abs(est[750, 2] - P[750, 2]) < 1e-9, "far from any reading the estimate is the pattern"
    assert abs(est[601, 2] / truth[601, 2] - 1) < abs(P[601, 2] / truth[601, 2] - 1), "next to the readings it is closer than the pattern"

    # Everything above would also hold if only the side before the gap were used: in made_up() a camera's level never
    # changes, so both sides say the same. Here the two sides differ: camera 0 runs 20% above its pattern before the gap
    # and 20% below after it. The weights come from data in which a level holds for a few hours and then jumps.
    weights, ends, single = fill.fit(*noisy_made_up(5, cams=CAMS))
    Y, P, med = made_up()
    Y[1036:, 0] = P[1036:, 0] * 0.8
    Y[1000:1036, 0] = np.nan
    est = fill.estimate(Y, P, med, weights, ends, single)[0][:, 0] / P[:, 0]
    before_only = fill.estimate(Y, P, med, weights, ends, single, one_sided=True)[0][:, 0] / P[:, 0]
    assert abs(est[1035] - 0.8) < abs(est[1035] - 1.2), "at the end of the gap the estimate is closer to the level after it than to the level before"
    assert abs(est[1000] - 1.2) < abs(est[1000] - 0.8), "and at its start closer to the level before"
    assert before_only[1035] > 0.95, "with the side before only, the end of the gap knows nothing of the level after: it stays at the pattern or above"


def test_a_camera_dark_to_the_end_has_one_side_only():
    Y, P, med = made_up()
    Y[N - 24:, 1] = np.nan
    hb, ha, _, _ = fill.sides(Y, P)
    assert ha[N - 1, 1] == 0 and hb[N - 1, 1] == 2, "no readings after: only the side before, two hours back"


# ---- noisy made-up data, and the same arithmetic written out bin by bin

def noisy_made_up(seed, days=4, cams=4):
    """Each camera has its own pattern and a level that holds for one to five hours and then jumps;
    10% noise on every bin; missing stretches from a single bin to five hours; one burst that
    reaches the clip. The table does not end on a whole hour, and the last camera is nearly empty
    at night (its estimates fall under the floor of the relative errors)."""
    rng = np.random.default_rng(seed)
    n = 288 * days - 5
    wave = np.sin(np.arange(n) * 2 * np.pi / 288)[:, None] * np.where(np.arange(cams) == cams - 1, 97, 40)[None, :]
    P = (100 + wave) * rng.uniform(0.5, 2.0, cams)[None, :]
    level = np.ones((n, cams))
    for c in range(cams):
        s = 0
        while s < n:
            length = int(rng.integers(12, 60))
            level[s:s + length, c] = np.exp(rng.normal(0, 0.25))
            s += length
    Y = P * level * (1 + rng.normal(0, 0.1, (n, cams)))
    Y[100:130, 0] *= 6
    for _ in range(12 * cams):
        s, c = int(rng.integers(n)), int(rng.integers(cams))
        Y[s:s + int(rng.integers(1, 60)), c] = np.nan
    return Y, P, np.nanmedian(Y, axis=0)


def reading(Y, P, t, c):
    return 0 <= t < len(Y) and np.isfinite(Y[t, c]) and np.isfinite(P[t, c]) and P[t, c] > 0


def total(Y, P, rows, c):
    """Readings, pattern and number of readings over the bins `rows` of camera c that have a reading."""
    rows = [t for t in rows if reading(Y, P, t, c)]
    return sum(Y[t, c] for t in rows), sum(P[t, c] for t in rows), len(rows)


def clipped(x):
    return min(max(x, model.CLIP[0]), model.CLIP[1])


def fit_by_hand(Y, P, med, hb, ha):
    """fill.fit for one pair (hb, ha), one target hour and one camera at a time: (weights, ends)."""
    n, n_cams = Y.shape
    A, z, cases = [], [], []
    for s in range(0, n - 12, 12):                                    # the target hour: bins s .. s+11
        for c in range(n_cams):
            y, p, k = total(Y, P, range(s, s + 12), c)
            if k < 6:
                continue
            levels = []
            for hours, first in ((hb, s - 12 * hb), (ha, s + 12 * ha)):   # the hour of readings before the gap, the hour after it
                if hours == 0:
                    levels.append(0.0)
                    continue
                ly, lp, lk = total(Y, P, range(first, first + 12), c)
                levels.append(clipped(ly / lp) - 1 if first >= 0 and first + 12 <= n and lk >= 3 else None)
            if None in levels:
                continue
            size = p / k / med[c]
            A.append([x * size for x, hours in zip(levels, (hb, ha)) if hours])
            z.append((clipped(y / p) - 1) * size)
            cases.append((s, c, levels))
    weights = np.zeros(2)
    used = [i for i, hours in enumerate((hb, ha)) if hours]
    weights[used] = HuberRegressor(fit_intercept=False, alpha=0.0, max_iter=1000).fit(np.array(A), np.array(z)).coef_
    errors = [[] for _ in range(n_cams)]
    for s, c, (before, after) in cases:
        ratio = clipped(1 + weights[0] * before + weights[1] * after)
        for t in range(s, s + 12):
            if np.isfinite(Y[t, c]):
                errors[c].append((Y[t, c] - P[t, c] * ratio) / max(P[t, c] * ratio, fill.FLOOR * med[c]))
    assert min(len(e) for e in errors) >= fill.MIN_CASES, "the made-up data should give every camera its own interval ends"
    return weights, np.array([np.quantile(e, fill.Q) for e in errors])


def test_fit_agrees_with_the_arithmetic_done_by_hand():
    Y, P, med = noisy_made_up(1)
    weights, ends, _ = fill.fit(Y, P, med)
    for hb, ha in ((1, 1), (1, 0), (0, 2), (3, 2), (6, 6)):
        w, e = fit_by_hand(Y, P, med, hb, ha)
        assert np.abs(weights[hb, ha] - w).max() < 1e-6, f"weights for {hb} h before, {ha} h after: {weights[hb, ha]} against {w} by hand"
        assert np.abs(ends[hb, ha] - e).max() < 1e-6, f"interval ends for {hb} h before, {ha} h after"
        assert np.abs(w).max() > 0.02, "the made-up levels persist, so a side that is used has a weight"


def test_sides_agree_with_a_search_bin_by_bin():
    Y, P, _ = noisy_made_up(2, days=2, cams=3)
    Y[300:420, 1] = np.nan                        # a 10-hour gap with one lone reading and, further on, two readings together
    Y[330, 1], Y[380:382, 1] = 80.0, 90.0
    n = len(Y)
    hb, ha, before, after = fill.sides(Y, P)
    seen = set()
    for c in range(Y.shape[1]):
        for t in range(n):
            last = max((r for r in range(t, -1, -1) if reading(Y, P, r, c)), default=None)
            nxt = next((r for r in range(t, n) if reading(Y, P, r, c)), None)
            want = []
            for at, rows in ((last, None if last is None else range(last - 11, last + 1)), (nxt, None if nxt is None else range(nxt, nxt + 12))):
                hours = 0 if at is None else -(-abs(t - at) // 12)                       # whole hours, rounded up
                y, p, k = total(Y, P, rows, c) if 1 <= hours <= fill.MAX_HOURS else (0, 0, 0)
                want += [hours, clipped(y / p) - 1] if k >= 3 else [0, 0.0]
            got = [hb[t, c], before[t, c], ha[t, c], after[t, c]]
            assert got[0] == want[0] and got[2] == want[2], f"bin {t}, camera {c}: hours {got[0]}, {got[2]} against {want[0]}, {want[2]} bin by bin"
            assert abs(got[1] - want[1]) < 1e-9 and abs(got[3] - want[3]) < 1e-9, f"bin {t}, camera {c}: levels"
            seen.add((want[0], want[2]))
    assert {(0, 0), (1, 1), (6, 1), (0, 3), (2, 0)} <= seen, "the made-up gaps should reach these cases"


def test_a_single_missing_bin_is_taken_from_the_readings_within_10_minutes():
    Y, P, med = noisy_made_up(3)
    Y[600:900:3, 2] = np.nan                                          # every third bin missing, as the dropout leaves them
    rng = np.random.default_rng(4)
    noisy = rng.random(Y.shape) < 0.05                                # readings that may not serve as neighbours
    n, n_cams = Y.shape
    weights, ends, single = fill.fit(Y, P, med, noisy)
    both, near = fill.nearby(Y, P, noisy)
    clean = lambda t, c: reading(Y, P, t, c) and not noisy[t, c]
    errors = [[] for _ in range(n_cams)]
    for c in range(n_cams):
        for t in range(n):
            want = 0 < t < n - 1 and clean(t - 1, c) and clean(t + 1, c)
            assert both[t, c] == want, f"bin {t}, camera {c}: a reading on both sides?"
            if want:
                rows = [r for r in (t - 2, t - 1, t + 1, t + 2) if 0 <= r < n and clean(r, c)]
                level = clipped(sum(Y[r, c] for r in rows) / sum(P[r, c] for r in rows))
                assert abs(near[t, c] - (level - 1)) < 1e-9, f"bin {t}, camera {c}: the level of the readings within 10 minutes"
                if np.isfinite(Y[t, c]) and not noisy[t, c]:              # a made-up single hole
                    errors[c].append((Y[t, c] - P[t, c] * level) / max(P[t, c] * level, fill.FLOOR * med[c]))
    assert np.abs(single - np.array([np.quantile(e, fill.Q) for e in errors])).max() < 1e-6, "interval ends of the single bins"

    est, low, high, hb, ha = fill.estimate(Y, P, med, weights, ends, single, noisy=noisy)
    old = fill.estimate(Y, P, med, weights, ends, None)
    one = fill.estimate(Y, P, med, weights, ends, single, one_sided=True, noisy=noisy)
    holes = np.isnan(Y) & both
    assert holes.sum() > 5 and (np.isnan(Y) & ~both).sum() > 100, "the made-up data should hold single holes and longer gaps"
    width = np.maximum(est, fill.FLOOR * med[None, :])
    assert np.abs(est - P * (1 + near))[both].max() < 1e-9, "a bin between two readings: pattern x the level within 10 minutes"
    assert np.abs(high - (est + single[None, :, 1] * width))[both].max() < 1e-9 and np.abs(low - np.maximum(est + single[None, :, 0] * width, 0))[both].max() < 1e-9, "with the single bins' interval ends"
    assert (hb[both] == 1).all() and (ha[both] == 1).all(), "and it counts as one hour from the readings on each side"
    for new, was in zip((est, low, high, hb, ha), old):
        assert np.array_equal(new[~both], was[~both], equal_nan=True), "every other bin is estimated as before"
    assert np.abs(est - old[0])[holes].max() > 1, "the two estimates differ on the single holes"
    for a, b in zip(one, fill.estimate(Y, P, med, weights, ends, None, one_sided=True)):
        assert np.array_equal(a, b, equal_nan=True), "with only the side before, nothing after the bin is used"

    Y, P, med = made_up()                                             # the planted case: camera 0 runs 20% above its pattern
    Y[1000, 0] = np.nan
    Y[990:999, 0] = P[990:999, 0] * 2.0                               # a burst that ends 10 minutes before the hole
    Y[998:1000, 0] = P[998:1000, 0] * 1.5
    est = fill.estimate(Y, P, med, *fill.fit(Y, P, med))[0]
    assert abs(est[1000, 0] / P[1000, 0] - (1.5 * P[998:1000, 0].sum() + 1.2 * P[1001:1003, 0].sum()) / P[[998, 999, 1001, 1002], 0].sum()) < 1e-9, \
        "the level comes from the two bins before and the two after, not from the hour"


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok  ", name)
