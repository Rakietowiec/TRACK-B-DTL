"""Step 2: rules that decide what to trust.

Each rule has a live form, which judges a bin from the data up to that bin, so it runs on new
data, including data that starts in the middle of a fault; and a hindsight form (hindsight=True)
for data already in the past, which also uses what came after (D16). What "past only" covers:

  - detect_dropout, shared_dips, detect_blind, detect_low (live): past only, given a pattern
    (`expected`) that the caller built from past data.
  - edge_bins (live): the first bin after a gap. The last bin before a gap can only be known one
    bin later, so it is hindsight only.
  - unusable_speed: judges each camera over the whole period it is given. Call it on past data
    and keep the list (trusted_tables takes it as `unusable`).

2.1  detect_dropout, shared_dips: the every-third-bin dropout (D10).
2.2  unusable_speed: cameras whose speed isn't traffic speed (D11).
2.5  detect_blind: a camera that keeps reporting but sees almost nothing (D12).
     edge_bins: the partial bins next to a gap (D13).
     detect_low: sustained low volume, a flag (D14).

trusted_tables applies all of them at once.
"""
import numpy as np
import pandas as pd

# The dropout hits the bins starting at :10, :25, :40 and :55 (Step 1.1). The rule below checks all
# three positions in the quarter hour, so a dropout that moved to another position would still show.
PHASES = (0, 5, 10)        # minute % 15 of the bin start


def phase_ratios(vehicles, local, window_bins=24, min_other_mean=10.0):
    """For each camera, bin and phase p: mean volume of the bins at phase p in the last
    `window_bins` bins (this one included), divided by the mean of the other bins in that window.
    About 1 normally. NaN (no judgement) when the window holds fewer than 4 bins of the phase or 8
    others, or when the other bins average fewer than `min_other_mean` vehicles: with so few
    vehicles the ratio is mostly noise (second version; the first had no such floor)."""
    phase = np.asarray(local.minute % 15)
    out = {}
    for p in PHASES:
        at = phase == p
        v_at = vehicles.where(pd.Series(at, index=vehicles.index), np.nan, axis=0)
        v_other = vehicles.where(pd.Series(~at, index=vehicles.index), np.nan, axis=0)
        roll = dict(window=window_bins, min_periods=1)
        mean_at = v_at.rolling(**roll).mean()
        mean_other = v_other.rolling(**roll).mean()
        enough = ((v_at.notna().rolling(**roll).sum() >= 4) & (v_other.notna().rolling(**roll).sum() >= 8)
                  & (mean_other >= min_other_mean))
        out[p] = (mean_at / mean_other).where(enough)
    return out


def detect_dropout(vehicles, local, window_bins=24, on=0.25, off=0.6, min_other_mean=10.0, recent_bins=6):
    """Flag, for each camera and bin, whether a phase dropout is active, using past data only.

    The flag switches on when one phase's ratio (phase_ratios) falls below `on`, and off again only
    when it rises above `off` (hysteresis, so noise near the threshold doesn't make it flicker).
    While a camera sends nothing, or the window is too thin to judge, the flag keeps its last state.

    Versions (HISTORY.md): first on=0.5, off=0.8, no volume floor, 3-hour window; it fired on noise
    in thin windows. Second: on=0.25, off=0.6, min_other_mean=10, 3-hour window; fewer false
    alarms but slower. Third: the second with a 2-hour window (window_bins=24); faster than both,
    with the second's false-alarm rate. Affected bins read about 5% of normal, so the stricter
    threshold loses nothing. Fourth (current): the third, and the flag can only switch on while
    the other positions still read normally in the last `recent_bins` bins (their mean at least
    `min_other_mean`). Without that, a camera whose volume collapses altogether (a blind spell)
    was taken for a dropout about two hours in, when one position had run out of normal bins in
    the window before the others had (found by review on synthetic data; recent_bins=0 is the
    third version).

    Known limits: only one position is tracked at a time; a camera averaging under
    `min_other_mean` vehicles a bin is never judged; after a dropout ends the flag stays on until
    the window can be judged again.

    Returns (active, phase_of): active is a boolean table like `vehicles`; phase_of gives the
    affected phase (minute % 15) where active, else NaN.
    """
    ratios = phase_ratios(vehicles, local, window_bins, min_other_mean)
    active = pd.DataFrame(False, index=vehicles.index, columns=vehicles.columns)
    phase_of = pd.DataFrame(np.nan, index=vehicles.index, columns=vehicles.columns)
    R = np.stack([ratios[p].to_numpy() for p in PHASES], axis=2)          # bins x cameras x phases
    if recent_bins:
        phase = np.asarray(local.minute % 15)
        others_ok = np.stack(
            [(vehicles.where(pd.Series(phase != p, index=vehicles.index), np.nan, axis=0)
              .rolling(recent_bins, min_periods=1).mean() >= min_other_mean).to_numpy() for p in PHASES], axis=2)
    else:
        others_ok = np.ones(R.shape, bool)
    for j, cam in enumerate(vehicles.columns):
        state, ph = False, np.nan
        a = np.zeros(len(vehicles), bool)
        f = np.full(len(vehicles), np.nan)
        for i in range(len(vehicles)):
            r = R[i, j]
            if np.isnan(r).all():
                a[i], f[i] = state, ph
                continue
            if not state:
                low = np.where((r < on) & others_ok[i, j])[0]
                if len(low):
                    state, ph = True, PHASES[low[np.argmin(r[low])]]
            else:
                k = PHASES.index(ph)
                if r[k] > off:
                    state, ph = False, np.nan
            a[i], f[i] = state, ph
        active[cam], phase_of[cam] = a, f
    return active, phase_of


def dropout_bins(active, phase_of, local):
    """True for the bins a detected dropout affects: active, and at the affected phase."""
    phase = pd.Series(np.asarray(local.minute % 15), index=active.index)
    return active & phase_of.eq(phase, axis=0)


def extend_back(hit, vehicles, on=0.25, min_level=10.0, max_skipped=12):
    """Hindsight, for past data only: extend each detected dropout back over the affected bins the
    rule needed before it switched on (about an hour at onset, Step 2.1).

    From the first flagged bin of each episode, step back through the bins at the same position in
    the quarter hour (every third bin). A bin is added while it reads under `on` times the mean of
    its neighbours and they average at least `min_level` vehicles (below that the comparison is
    noise). Bins that can't be judged are stepped over, at most `max_skipped` in a row, so the walk
    never crosses a long outage. It stops at the first bin that reads normally or at an earlier
    flagged bin.
    """
    H = hit.to_numpy().copy()
    V = vehicles.to_numpy(dtype=float)
    n = len(H)
    for j in range(H.shape[1]):
        for i in np.where(H[:, j])[0]:
            if i >= 3 and H[i - 3, j]:
                continue                                 # not the first bin of an episode
            k, skipped = i - 3, 0
            while k >= 0 and not H[k, j] and skipped <= max_skipped:
                v = V[k, j]
                around = [x for x in (V[k - 1, j] if k >= 1 else np.nan, V[k + 1, j] if k + 1 < n else np.nan)
                          if not np.isnan(x)]
                nb = sum(around) / len(around) if around else np.nan
                if np.isnan(v) or np.isnan(nb) or nb < min_level:
                    k, skipped = k - 3, skipped + 1
                    continue
                if v < on * nb:
                    H[k, j] = True
                    k, skipped = k - 3, 0
                else:
                    break
    return pd.DataFrame(H, index=hit.index, columns=hit.columns)


def shared_dips(vehicles, below=0.5, min_level=20.0, min_cameras=5, hindsight=False):
    """Bins where several cameras drop at the same moment for one bin: the dropout's signature, also
    where the state machine in detect_dropout can't see it.

    A camera dips when it reads under `below` of its reference, which must be at least `min_level`
    vehicles: live, the mean of the two bins before; with hindsight, the mean of the bins either
    side. The bin is flagged for the cameras that dip when at least `min_cameras` do so together.

    On the training weeks, before the dropout became permanent on 5 Oct, 18 and 17 of the 20
    dropout cameras dipped together in single bins on 28 Sep 02:10 and 1 Oct 07:25 (to 27% and 9%
    of their neighbours); the other cameras never do. Those two bins alone doubled the apparent
    agreement between the dropout cameras' volume before 5 Oct (found by review). Live, the rule
    also flags the dropout bins from the first one, before detect_dropout has seen enough.
    """
    if hindsight:
        ref = (vehicles.shift(1) + vehicles.shift(-1)) / 2
    else:
        ref = (vehicles.shift(1) + vehicles.shift(2)) / 2
    dip = (vehicles < below * ref) & (ref >= min_level)
    together = dip.sum(axis=1) >= min_cameras
    return dip & pd.DataFrame(np.repeat(together.to_numpy()[:, None], dip.shape[1], axis=1),
                              index=dip.index, columns=dip.columns)


def without_dropout(vehicles, local, hindsight=False, **settings):
    """`vehicles` with the bins the dropout affects set to NaN, and the table of those bins.

    The bins are those detect_dropout flags (`settings` go to it; its defaults are the kept
    version) and the shared one-bin dips (shared_dips).

    hindsight=False is the rules as they run live. detect_dropout needs about an hour before it
    switches on; shared_dips covers most of that hour, since the cameras drop together.
    hindsight=True also walks each episode back to its start (extend_back). It matters: at the
    5 Oct onset the bins left in sat at the same moments on all 20 cameras and made their volume
    look related (Step 1.4).
    """
    active, phase_of = detect_dropout(vehicles, local, **settings)
    hit = dropout_bins(active, phase_of, local)
    if hindsight:
        hit = extend_back(hit, vehicles, on=settings.get("on", 0.25))
    hit = hit | shared_dips(vehicles, hindsight=hindsight)
    return vehicles.mask(hit), hit


def dropout_family(dropout, reported, min_share=0.05):
    """Cameras that show the dropout (D10): at least `min_share` of their reported bins are dropout
    bins. On the training weeks the 20 cameras with the dropout are at 7% or more; the others
    collect at most 1% from chance coincidences in shared dips."""
    return (dropout & reported).sum() / reported.sum() >= min_share


def unusable_speed(speed, reported, vehicles, max_slow_share=0.3, max_missing_share=0.1, min_vehicles=20,
                   min_bins=288):
    """Cameras whose speed can't be used as traffic speed, judged over the rows given (D11).

    A camera is unusable when either holds:
      - more than `max_slow_share` of its speed readings are under 1 km/h: it isn't measuring
        moving traffic. Training weeks: CAM-088, 089, 150 and the officially faulted CAM-226 at
        55-81%; CAM-144 and CAM-080 at 23% and 14%; the best of the other 44 at 9%.
      - more than `max_missing_share` of its bins with at least `min_vehicles` vehicles carry no
        speed. Training weeks: all six at 20-69%; the next camera at 3%.
    A camera with fewer than `min_bins` readings to judge from is not judged.

    Second version. The first used 50% for both and counted missing speeds over all reported
    bins. The officially faulted camera cleared 50% by only 5 points, and a quiet camera
    (CAM-127) reached 29% missing just by seeing no vehicle in many bins. Same six cameras.

    The list depends on the period: over a single day it misses up to three of the six. Judge
    it on two weeks or more and keep it (found by review).

    Returns (sorted list of unusable cameras, table of both shares per camera).
    """
    readings = speed.notna().sum()
    slow = ((speed < 1).sum() / readings).where(readings >= min_bins)
    busy = reported & (vehicles >= min_vehicles)
    missing = ((busy & speed.isna()).sum() / busy.sum()).where(busy.sum() >= min_bins)
    shares = pd.DataFrame({"under 1 km/h": slow, "no speed": missing})
    bad = shares.index[(shares["under 1 km/h"] > max_slow_share) | (shares["no speed"] > max_missing_share)]
    return sorted(bad), shares


def detect_blind(vehicles, reported, expected, dropout=None, window_bins=9, min_judged=4,
                 min_window_expected=100.0, on=0.05, off=0.2, min_clear=10.0, hindsight=False, max_gap_bins=12):
    """Flag, for each camera and bin, a camera that reports but sees almost nothing (D12).

    expected: the volume each bin should hold (the camera's pattern), built by the caller from
    past data. A bin can be judged when the camera reported it, it isn't a dropout bin
    (`dropout`, from without_dropout) and its expected volume is known. Over the last
    `window_bins` bins, if at least `min_judged` can be judged and together they expect at least
    `min_window_expected` vehicles:

        ratio = vehicles seen in the judged bins / vehicles expected in them

    On:  the ratio falls below `on`, and no bin in the window clearly sees traffic.
    Off: one bin clearly sees traffic: at least `off` of what is expected and at least
         `min_clear` vehicles (so quiet hours, where little is expected, can still clear it).
    While neither happens the flag keeps its state; after `window_bins` bins in a row not sent,
    the camera is taken to have restarted and the flag clears.

    Why 5% (step2_blind.py): on the training weeks blind cameras read under 1% of expected; the
    only 45-minute windows between 2% and 5% are a blind spell setting in; the lowest reading of
    a camera with usable speed outside a blind spell is 11%. 5% sits in that gap, and 1% to 5%
    all flag the same spells. A blind camera also sends few rows (a bin with no object at all
    has no row), so only 4 of the 9 bins need to be judged.

    Why 100 vehicles in the window: "under 5%" has to mean something. With 100 expected, 5% is 5
    vehicles, and a working camera at even half its usual volume would show about 50. With 10
    expected, 5% is half a vehicle, and a quiet camera sees none by chance: without any floor,
    CAM-127 (about 9 vehicles a bin by day) is flagged on four nights. Any floor from 30
    to 450 on the window flags the same spells. The first version asked for 50 vehicles in every
    bin instead: the same spells again, but it could never judge 10% of reported bins (quiet
    cameras and quiet hours).

    hindsight=True, for past data: each spell's start moves back over the low bins the live rule
    needed before it switched on, to just after the last bin that clearly saw traffic. It doesn't
    cross more than `max_gap_bins` bins in a row that can't be judged.
    """
    usable = reported if dropout is None else reported & ~dropout
    judged = usable & (expected > 0)
    seen = vehicles.where(judged).rolling(window_bins, min_periods=1).sum()
    exp = expected.where(judged).rolling(window_bins, min_periods=1).sum()
    enough = (judged.rolling(window_bins, min_periods=1).sum() >= min_judged) & (exp >= min_window_expected)
    ratio = (seen / exp).where(enough).to_numpy()
    rep = reported.to_numpy()
    can = judged.to_numpy()
    clear = (usable & (vehicles >= off * expected) & (vehicles >= min_clear)).to_numpy()
    out = np.zeros(ratio.shape, bool)
    n = ratio.shape[0]
    for j in range(ratio.shape[1]):
        state, unsent, since_clear = False, 0, window_bins
        for i in range(n):
            unsent = 0 if rep[i, j] else unsent + 1
            since_clear = 0 if clear[i, j] else since_clear + 1
            if unsent >= window_bins or clear[i, j]:
                state = False
            elif not state and since_clear >= window_bins and not np.isnan(ratio[i, j]) and ratio[i, j] < on:
                state = True
            out[i, j] = state
        if not hindsight:
            continue
        for i in np.where(out[:, j] & ~np.r_[False, out[:-1, j]])[0]:      # first bin of each live spell
            a, streak = i, 0
            while a > 0 and not clear[a - 1, j] and not out[a - 1, j]:
                streak = 0 if can[a - 1, j] else streak + 1
                if streak > max_gap_bins:
                    break
                a -= 1
            while a < i and not can[a, j]:                                 # don't start on unjudged bins
                a += 1
            out[a:i, j] = True
    return pd.DataFrame(out, index=vehicles.index, columns=vehicles.columns)


def edge_bins(reported, hindsight=False):
    """True for a reported bin next to a bin the camera didn't send (D13).

    The camera was only working for part of those 5 minutes, so the count is partial. Volume as a
    share of the pattern, median (step2_gaps.py): the last bin before a gap 71% (single missing
    bin) and 72% (outage of an hour or more), a quarter of them under 30%; the first bin after
    92% and 80%; two bins away it is back to 95-100%. For volume only: a partial bin's speed is
    an average over fewer vehicles, which the noise model handles (D15).

    Live, only the first bin after a gap can be known; the last bin before a gap shows itself one
    bin later, so it is added with hindsight. The table's first and last rows are not edges: the
    newest bin is not thrown away (the first version did that, found by review).
    """
    r = reported.to_numpy()
    before = np.vstack([np.ones((1, r.shape[1]), bool), r[:-1]])
    after = np.vstack([r[1:], np.ones((1, r.shape[1]), bool)])
    edge = r & ~before
    if hindsight:
        edge |= r & ~after
    return pd.DataFrame(edge, index=reported.index, columns=reported.columns)


def detect_low(volume, expected, window_bins=9, min_judged=4, min_window_expected=100.0, below=0.5, hindsight=False):
    """Flag sustained low volume: a camera reading under `below` of its pattern over 45 minutes (D14).

    volume: already cleaned (dropout, blind and edge bins masked). expected: as for detect_blind.
    Live, the window is the last `window_bins` bins; with hindsight it is centred on the bin. A
    window counts when at least `min_judged` of its bins have a value and together they expect at
    least `min_window_expected` vehicles.

    This is a flag, not a verdict (step2_low.py). In over half of these bins speed and the share
    of vehicles moving are down as well, which is what a real jam looks like; in the rest speed
    is normal, which is what a camera missing vehicles, or an emptier road, looks like. Either
    way they are not the camera's usual pattern, so patterns are fitted without them; they stay
    in the data as observations and as forecast targets.

    Returns (flag, ratio): the boolean table and the window ratio it was judged on.
    """
    has = volume.notna() & (expected > 0)
    roll = dict(window=window_bins, min_periods=1, center=hindsight)
    seen = volume.where(has).rolling(**roll).sum()
    exp = expected.where(has).rolling(**roll).sum()
    ratio = (seen / exp).where((has.rolling(**roll).sum() >= min_judged) & (exp >= min_window_expected))
    return (ratio < below) & volume.notna(), ratio


def trusted_tables(tables, pattern, hindsight=False, unusable=None, min_edge_expected=20.0):
    """Speed and volume with everything that isn't traffic taken out, and the masks used.

    tables:   the output of tables.camera_tables.
    pattern:  a function (volume table, local times) -> the volume each bin is expected to hold.
              For past data, tables.usual_pattern; live, the caller's own pattern from past data.
    unusable: the D11 cameras, if already judged on a long past period; else judged on `tables`.

    Returns a dict:
      volume    dropout bins (D10), blind spells (D12) and edge bins (D13) set to NaN.
      speed     the D11 cameras dropped as evidence; blind spells set to NaN. Dropout and edge
                bins keep their speed: it is unbiased there, though about twice as noisy.
      low       flag: sustained low volume (D14). Not masked in `volume` or `speed`.
      usual     volume with the low episodes also set to NaN: what patterns are fitted on.
      expected  the volume pattern fitted on `usual`.
      unusable  the D11 cameras.  dropout, blind, edge: boolean tables of the masked bins.
      family    per camera, True if it shows the dropout (D10).

    Two passes: the pattern is first built from the dropout-masked volume, to find blind spells
    and low episodes; then rebuilt without them, and the rules run again on that cleaner
    pattern. Edge bins are only masked where at least `min_edge_expected` vehicles are expected:
    on a quiet camera a missing row mostly means it saw nothing, not that it stopped working.
    """
    local, reported, vehicles = tables["local"], tables["reported"], tables["vehicles"]
    if unusable is None:
        unusable, _ = unusable_speed(tables["speed"], reported, vehicles)
    volume0, dropout = without_dropout(vehicles, local, hindsight=hindsight)
    near_gap = edge_bins(reported, hindsight=hindsight)

    expected = pattern(volume0, local)
    for _ in range(2):
        blind = detect_blind(vehicles, reported, expected, dropout=dropout, hindsight=hindsight)
        edge = near_gap & (expected >= min_edge_expected)
        volume = volume0.mask(blind | edge)
        low, _ = detect_low(volume, expected, hindsight=hindsight)
        usual = volume.mask(low)
        expected = pattern(usual, local)
    return {"volume": volume, "speed": tables["speed"].mask(blind).drop(columns=unusable), "low": low,
            "usual": usual, "expected": expected, "unusable": unusable, "dropout": dropout, "blind": blind,
            "edge": edge, "family": dropout_family(dropout, reported)}
