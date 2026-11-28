"""Step 2.5b: a camera that keeps reporting but sees almost nothing. Where should the line be?

Step 1.7 found CAM-184 reporting for most of 6 Oct while counting almost no vehicles. The dropout
rule can't see that (every position in the quarter hour drops alike), and a missing-data rule
can't either (the rows are there). This script sets the threshold of a rule for it from the data:

  1. How low do cameras read? For every camera and bin: vehicles seen over the last 30, 45 or 60
     minutes divided by the vehicles its pattern expects there, and how many such windows fall in
     each band. A window counts when at least 4 of its bins can be judged (6 is shown too: a
     blind camera sends few rows, because a bin with no object at all has no row). A working camera's readings should thin out smoothly towards zero; a blind one
     should sit apart.
  2. The lowest episodes one by one: which camera, when, how long, how low, and whether the
     camera's speed is usable (D11) or an outage is next to it.
  3. The rule (clean.detect_blind) at five thresholds: what each one flags.
  4. How much traffic must the window expect before "under 5%" means anything? The rule with no
     floor, with a floor on the window's expected total, and with the first version's floor of
     50 vehicles in every bin: what each flags, and what share of reported bins it can judge.
  5. The kept rule: how late the live flag is against hindsight, and what the blind spell did to
     the city-wide volume before it was masked.

"Expected" is each day's pattern built from the other days (tables.usual_pattern), with the
dropout bins masked: fine for choosing a threshold on past data. Live, the caller supplies its own
pattern from past data. Sections 1 and 2 count a window when at least 4 of its bins can be judged
and together they expect 100 vehicles or more. Training weeks only (D17).

Usage:  python analysis/step2_cleaning/step2_blind.py data/DTL_phase2_data/track_b
"""

import sys
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "evaluate.py").exists())   # the repository's top folder
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *map(str, sorted((ROOT / "analysis").glob("step*")))]   # so the step folders find each other
import sys
import warnings

import numpy as np
import pandas as pd

from clean import detect_blind, unusable_speed, without_dropout
from load import load_traffic
from step1_remainder import HOLIDAY
from tables import camera_tables, leave_one_day_out, usual_pattern

MIN_WINDOW_EXPECTED = 100.0
BANDS = [0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6]
THRESHOLDS = [0.02, 0.05, 0.1, 0.2, 0.3]          # `on`; `off` is max(0.2, 2 * on)
KEPT = 0.05


def window_ratio(seen, expected, judged, bins, min_judged=4):
    n = judged.rolling(bins, min_periods=1).sum()
    e = expected.rolling(bins, min_periods=1).sum()
    return (seen.rolling(bins, min_periods=1).sum() / e).where((n >= min_judged) & (e >= MIN_WINDOW_EXPECTED))


def spells(flag, local):
    """(camera, first bin, last bin) of each run of True."""
    out = []
    for c in flag.columns:
        x = np.r_[False, flag[c].to_numpy(), False].astype(int)
        d = np.diff(x)
        out += [(c, a, b - 1) for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0])]
    return out


def main(track_b_dir):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    T = camera_tables(load_traffic(track_b_dir))
    L, R, raw = T["local"], T["reported"], T["vehicles"]
    bad, _ = unusable_speed(T["speed"], R, raw)
    V, hit = without_dropout(raw, L, hindsight=True)
    E = usual_pattern(V, L)
    judged = R & ~hit & (E > 0)
    seen, exp = raw.where(judged), E.where(judged)

    # 1. How low do cameras read?
    print("=== 1. Windows by seen / expected (all cameras)")
    rows = {}
    for minutes, mj in [(30, 4), (45, 4), (45, 6), (60, 4)]:
        x = window_ratio(seen, exp, judged, minutes // 5, mj).stack()
        h = pd.cut(x, BANDS, right=False).value_counts().sort_index()
        name = f"{minutes} min, {mj}+ bins judged"
        rows[name] = {f"{int(i.left * 100)}-{int(i.right * 100)}%": int(v) for i, v in h.items()}
        rows[name]["all windows"] = len(x)
    print(pd.DataFrame(rows).T.to_string())
    ratio = window_ratio(seen, exp, judged, 9)
    x = ratio.stack()
    print("  45-minute windows with 4+ bins judged, who is in each low band (windows per camera):")
    for lo, hi in [(0, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.3)]:
        sel = x[(x >= lo) & (x < hi)].groupby(level=1).size().sort_values(ascending=False)
        who = ", ".join(f"{c}{' (D11)' if c in bad else ''} {n}" for c, n in sel.items())
        print(f"    {int(lo * 100):2d}-{int(hi * 100)}%: {who or 'none'}")

    # 2. The lowest episodes: runs of 45-minute windows under 50% of expected.
    city = ratio.median(axis=1).to_numpy()
    rep = R.to_numpy()
    rows = []
    for c, a, b in spells((ratio < 0.5) | (ratio.isna() & (ratio.ffill(limit=12) < 0.5)), L):
        seg = ratio[c].iloc[a:b + 1]
        if seg.notna().sum() == 0:
            continue
        j = R.columns.get_loc(c)
        start = max(0, a - 8)
        near_outage = (~rep[max(0, start - 36):start, j]).sum() >= 12 or (~rep[b:b + 36, j]).sum() >= 12
        rows.append({"camera": c, "start": L[start].strftime("%d %b %H:%M"), "hours": (b - start + 1) * 5 / 60,
                     "lowest": seg.min(), "median": seg.median(), "city median then": np.nanmedian(city[a:b + 1]),
                     "speed usable": c not in bad, "outage within 3 h": near_outage})
    ep = pd.DataFrame(rows).sort_values("lowest")
    print(f"\n=== 2. Episodes with a 45-minute window under 50% of expected: {len(ep)}. Those that go below 20%:")
    print(ep[ep.lowest < 0.2].round(2).to_string(index=False))
    usable = ep[ep["speed usable"]]
    print(f"  lowest reading outside the zero episodes, cameras with usable speed: "
          f"{usable[usable.lowest > 0.02].lowest.min():.2f}; any camera: {ep[ep.lowest > 0.02].lowest.min():.2f}")

    # 3. The rule at five thresholds.
    print("\n=== 3. What the rule flags at each threshold (hindsight extent)")
    flags = {}
    for on in THRESHOLDS:
        f = detect_blind(raw, R, E, dropout=hit, on=on, off=max(0.2, 2 * on), hindsight=True)
        flags[on] = f
        sp = [(c, a, b) for c, a, b in spells(f, L) if (f[c] & R[c]).iloc[a:b + 1].any()]
        days = sorted({(c, L[a].strftime("%d %b")) for c, a, b in sp})
        hours = (f & R).values.sum() * 5 / 60
        on_bad = sum(c in bad for c, _ in days)
        print(f"  under {on:.0%} (off at {max(0.2, 2 * on):.0%}): {len(sp):2d} spells, {hours:5.1f} reported camera-hours, "
              f"{on_bad} of {len(days)} on cameras without usable speed: "
              + ", ".join(f"{c} {d}" for c, d in days))

    # 4. The floor.
    print("\n=== 4. How much must be expected? What the rule flags (hindsight) and how much it can judge")

    def per_bin_floor(floor):
        """The first version's floor: every judged bin must expect `floor` vehicles."""
        return detect_blind(raw, R, E.where(E >= floor), dropout=hit, min_window_expected=0.0, hindsight=True)

    variants = {"no floor": lambda: detect_blind(raw, R, E, dropout=hit, min_window_expected=0.0, hindsight=True)}
    for total in (30, 100, 450):
        variants[f"window expects {total}+" + (" (kept)" if total == 100 else "")] = (
            lambda total=total: detect_blind(raw, R, E, dropout=hit, min_window_expected=float(total), hindsight=True))
    for floor in (50, 100):
        variants[f"every bin expects {floor}+" + (" (first version)" if floor == 50 else "")] = lambda floor=floor: per_bin_floor(floor)
    for name, make in variants.items():
        f = make()
        sp = [(c, a, b) for c, a, b in spells(f, L) if (f[c] & R[c]).iloc[a:b + 1].any()]
        days = sorted({(c, L[a].strftime("%d %b")) for c, a, b in sp})
        if "every bin" in name:
            floor = float(name.split()[3].rstrip("+"))
            can = (R & ~hit & (E >= floor)).rolling(9, min_periods=1).sum() >= 4
        else:
            total = 0.0 if name == "no floor" else float(name.split()[2].rstrip("+"))
            can = ((judged.rolling(9, min_periods=1).sum() >= 4) & (exp.rolling(9, min_periods=1).sum() >= total))
        share = (can & R).values.sum() / R.values.sum()
        low = ((can & R).sum() / R.sum()).sort_values().head(3)
        print(f"  {name:36s} flags " + ", ".join(f"{c} {d}" for c, d in days))
        print(f"  {'':36s} can judge {share:.0%} of reported bins; least for " + ", ".join(f"{c} {v:.0%}" for c, v in low.items()))

    # 5. The kept rule.
    live = detect_blind(raw, R, E, dropout=hit, on=KEPT)
    hind = flags[KEPT]
    print(f"\n=== 5. Kept: under {KEPT:.0%} of expected over 45 minutes, in windows expecting {MIN_WINDOW_EXPECTED:.0f}+ vehicles")
    for c, a, b in spells(hind, L):
        sl = slice(a, b + 1)
        if not (R[c].iloc[sl]).any():
            continue
        lv = np.where(live[c].to_numpy()[sl])[0]
        seen_c, exp_c = seen[c].iloc[sl].sum(), exp[c].iloc[sl].sum()
        last = np.where(R[c].to_numpy()[sl])[0][-1] + a
        print(f"  {c}: {L[a]:%d %b %H:%M} to {L[last]:%d %b %H:%M} ({(last - a + 1) * 5 / 60:.1f} h, {int(R[c].iloc[sl].sum())} bins sent "
              f"of {last - a + 1}); saw {seen_c:.0f} of {exp_c:,.0f} expected ({seen_c / exp_c:.2%}); "
              f"live flag on {lv[0] * 5 if len(lv) else float('nan'):.0f} min after the start")
    dates = np.asarray(L.date)
    for label, vol in [("as it was", V), ("blind bins masked", V.mask(hind))]:
        d = np.log(vol + 1) - np.log(leave_one_day_out(vol, L) + 1)
        day = d.mean(axis=1).groupby(dates).mean()
        worst = day.drop(HOLIDAY).idxmin()
        print(f"  city-wide volume departure, {label}: 6 Oct {(np.exp(day[pd.Timestamp('2026-10-06').date()]) - 1):+.1%}; "
              f"lowest day {worst:%d %b} {(np.exp(day[worst]) - 1):+.1%}")


if __name__ == "__main__":
    main(sys.argv[1])
