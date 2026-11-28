"""Step 3: the evaluation bench (D18).

What is being tested in the end: forecasts of what each camera reports, and of network-level
traffic, 1 to 6 hours ahead, on days after the data. The bench reproduces that on the training
weeks, and never touches the final week (D17):

  - Forecasts are made at every full hour of every scored day (4-16 Oct, 13 days), for the next
    72 five-minute bins. Everything a forecast uses lies before its origin: the bench shows a
    forecaster the scored day only up to the origin (Day.reveal), so it cannot look ahead.
  - What a forecaster is given at an origin:
      before the scored day    data cleaned with hindsight (D16), and anything fitted on it
      the scored day so far    data cleaned by the live rules only, against a pattern fitted on
                               the earlier days
  - Two outputs per camera (D24): the underlying traffic, and what the camera will report
    (underlying times the dropout factor in the camera's dropout bins, D8).
  - Scored against two truths: the reported bins (dropout, blind and edge bins included; the D11
    cameras' speed included), and the clean bins (trusted_tables with hindsight).
  - Per hour ahead (1 to 6): the 5-minute bins of that hour, and the hour's mean (5-minute scores
    are half noise). Error: mean absolute error divided by the camera's median, averaged over
    cameras; all forecasters are scored on the same targets.
  - Network level (D24): the average over cameras of underlying forecast / camera median, against
    the same average of the clean readings, over the cameras that have one.

A forecaster is a function  make(day) -> predict(t0) -> {"volume": ..., "speed": ...}  with
arrays of shape (72, cameras) for the underlying traffic; optionally "volume_reported" and
"speed_reported" (else derived by Day.as_reported). See step3_baselines.py.

Cleaning 13 days twice takes about half a minute; the result is kept in cache/ (never committed).

Usage:  python evaluate.py data/DTL_phase2_data/track_b      checks the bench itself (check_live)
"""
import sys
import hashlib
import pickle
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from clean import trusted_tables
from load import load_traffic
from tables import HOLIDAYS, camera_tables, daily_profile, usual_pattern

FIRST_SCORED_DAY = date(2026, 10, 4)       # day 8: a week of history before the first forecast
STEPS = 72                                 # 6 hours of 5-minute bins
HOURS = range(1, 7)
DEFAULT_DROPOUT_FACTOR = 0.05
DROPOUT_MIN_FLAGS = 3                      # not 2: a chance dip of a camera without the dropout is flagged once the family's shared dips are there


def fitted_profile(table, local, holidays=HOLIDAYS):
    """Day-type profile fitted on `table`; returns f(times) with holidays as weekend days (D9) and
    a camera's missing day type filled from its other day types."""
    prof = daily_profile(table, local, np.ones(len(local), bool), smooth_bins=3, exclude_dates=holidays)

    def at(times):
        out = prof(times).to_numpy().copy()
        hol = np.isin(np.asarray(times.date), list(holidays))
        if hol.any():
            out[hol] = prof(times[hol], as_type="weekend").to_numpy()
        return np.where(np.isnan(out), prof(times, as_type="any").to_numpy(), out)

    return at


@dataclass
class Day:
    """Everything known on one scored day. Arrays have one row per bin of the whole table and one
    column per camera (bench.cams); rows from the day's end on are NaN / False. A forecast made at
    row t0 may use rows [:t0] only."""
    day: date
    start: int                 # first row of the day
    end: int                   # first row after it
    local: pd.DatetimeIndex    # local time of every row of the table (the future included: clocks are known)
    volume: np.ndarray         # cleaned volume: hindsight before `start`, live rules from `start`
    speed: np.ndarray          # cleaned speed (NaN for the D11 cameras)
    low: np.ndarray            # the low-volume flag (D14), same split
    raw_volume: np.ndarray     # as reported
    raw_speed: np.ndarray
    dropout: np.ndarray        # dropout bins as the live rules flag them
    usual: np.ndarray          # volume before `start` without low episodes: what patterns are fitted on
    unusable: list             # the D11 cameras, judged on the days before `start`
    family: np.ndarray         # camera shows the dropout (D10), as far as it can be known before the scored day (judged on
                               # the days before `start`): it lags the true list by days. Not the same list as Bench.family
    dropout_factor: np.ndarray # per camera: reported / underlying volume in its dropout bins

    SHOWN_BY_ORIGIN = ("volume", "speed", "low", "raw_volume", "raw_speed", "dropout")

    def hidden(self):
        """A copy in which nothing of the scored day is known yet."""
        blank = {k: getattr(self, k).copy() for k in self.SHOWN_BY_ORIGIN}
        for x in blank.values():
            x[self.start:] = False if x.dtype == bool else np.nan
        return replace(self, **blank)

    def reveal(self, full, t0):
        """Show the scored day up to (not including) row t0."""
        for k in self.SHOWN_BY_ORIGIN:
            getattr(self, k)[self.start:t0] = getattr(full, k)[self.start:t0]

    def dropout_state(self, t0):
        """Per camera at origin t0: is the dropout on (DROPOUT_MIN_FLAGS or more flagged bins in the
        last two hours; with the dropout on, every third bin is flagged), and at which position of
        the quarter hour (minute % 15)."""
        recent = self.dropout[max(0, t0 - 24):t0]
        active = recent.sum(axis=0) >= DROPOUT_MIN_FLAGS
        phase = np.full(recent.shape[1], -1)
        minute = np.asarray(self.local[max(0, t0 - 24):t0].minute % 15)
        for j in np.where(active)[0]:
            phase[j] = np.bincount(minute[recent[:, j]], minlength=15).argmax()
        return active, phase

    def as_reported(self, t0, volume):
        """What the cameras will report, given a forecast of the underlying volume for rows
        t0 .. t0+71: the dropout factor in each camera's dropout bins, if its dropout is on at t0."""
        active, phase = self.dropout_state(t0)
        minute = np.asarray(pd.date_range(self.local[t0], periods=len(volume), freq="5min").minute % 15)
        hit = active[None, :] & (minute[:, None] == phase[None, :])
        return np.where(hit, volume * self.dropout_factor[None, :], volume)


def recent_cameras(raw_volume, t0, dates):
    """Cameras first seen (volume) less than a day before the day of a forecast made at row t0: they have
    no pattern of their own for most of the day. forecast.py gives those with 12 or more readings its
    fallback (no_history); none of them is in the network index."""
    start = int(np.argmax(dates == dates[t0]))                        # first row of the day of the forecast
    seen = np.isfinite(raw_volume[:t0])
    first = np.where(seen.any(axis=0), np.argmax(seen, axis=0), t0)
    return first > start - 288


def index_members(raw, t0, raw_volume, dates):
    """The cameras in the network index (D24) of a forecast made at row t0: those that reported a
    reading of the variable (`raw`) in the hour before it, less the recent cameras. Known when the
    forecast is made; forecast.py writes the index over these cameras where they have a forecast."""
    return np.isfinite(raw[max(0, t0 - 12):t0]).any(axis=0) & ~recent_cameras(raw_volume, t0, dates)


class Bench:
    def __init__(self, track_b_dir, cache_dir="cache", include_test=False, scored=(FIRST_SCORED_DAY, None)):
        """scored: first and last day to score (None: to the end of the data). include_test=True
        loads the final week as well: for the final test only, when the code is frozen (D17)."""
        self.T = camera_tables(load_traffic(track_b_dir, include_test=include_test))     # training weeks only unless asked (D17)
        self.local = self.T["local"]
        self.cams = list(self.T["vehicles"].columns)
        self.dates = np.asarray(self.local.date)
        self.scored_days = [d for d in sorted(set(self.dates)) if d >= scored[0] and (scored[1] is None or d <= scored[1])]
        self.cache = Path(cache_dir)
        here = Path(__file__).parent                                  # a change to the rules must not meet an old cache
        code = b"".join((here / f).read_bytes() for f in ("clean.py", "tables.py", "evaluate.py", "holidays.txt"))
        data = hashlib.md5()                                         # nor other data: a hash of every table, and the days scored
        for key in sorted(k for k in self.T if k != "local"):
            frame = self.T[key]
            data.update(key.encode() + "|".join(map(str, frame.columns)).encode() + np.ascontiguousarray(frame.to_numpy(float)).tobytes())
        data = (data.hexdigest() + f"{self.local[0]}{self.local[-1]}{scored}").encode()
        self.version = hashlib.md5(code + data).hexdigest()[:8]
        final = self._cached("final", lambda: trusted_tables(self.T, usual_pattern, hindsight=True))
        self.final = final
        clean_speed = final["speed"].reindex(columns=self.cams)
        self.truth = {("volume", "reported"): self.T["vehicles"].to_numpy(float),
                      ("speed", "reported"): self.T["speed"].to_numpy(float),
                      ("volume", "clean"): final["volume"].to_numpy(float),
                      ("speed", "clean"): clean_speed.to_numpy(float)}
        self.low = final["low"].to_numpy()
        self.family = final["family"].reindex(self.cams).to_numpy()   # the dropout cameras judged on all the loaded weeks, for breakdowns only (a forecaster gets Day.family)
        self.unusable = [c in final["unusable"] for c in self.cams]
        first = self.dates < FIRST_SCORED_DAY                          # scales from the first week: before any forecast
        self.scale = {"volume": np.nanmedian(self.truth[("volume", "reported")][first], axis=0),
                      "speed": np.nanmedian(self.truth[("speed", "reported")][first], axis=0)}
        self.origins = [int(np.argmax(self.dates == d)) + 12 * h for d in self.scored_days for h in range(24)]
        self.origins = [t for t in self.origins if t < len(self.dates)]            # a last day that stops early

    def _cached(self, name, make):
        self.cache.mkdir(exist_ok=True)
        f = self.cache / f"bench_{self.version}_{name}_{len(self.local)}.pkl"
        if f.exists():
            return pickle.load(open(f, "rb"))
        out = make()
        pickle.dump(out, open(f, "wb"))
        return out

    def day(self, d):
        return self._cached(f"day_{d}", lambda: self._make_day(d))

    def _cut(self, n):
        return {k: (v[:n] if k == "local" else v.iloc[:n]) for k, v in self.T.items()}

    def _history(self, d):
        """The days before day d, cleaned with hindsight, and the pattern fitted on them."""
        start = int(np.argmax(self.dates == d))
        end = int(len(self.dates) - np.argmax(self.dates[::-1] == d))
        H = trusted_tables(self._cut(start), usual_pattern, hindsight=True)
        return start, end, H, fitted_profile(H["usual"], self.local[:start])

    def _live(self, H, expected, n):
        """The first n rows cleaned by the live rules only, against the pattern of the earlier days."""
        fixed = lambda volume, local: pd.DataFrame(expected(local), index=volume.index, columns=volume.columns)
        return trusted_tables(self._cut(n), fixed, hindsight=False, unusable=H["unusable"])

    def check_live(self, days, hours=(6, 12, 18)):
        """Does anything the live rules say about a bin change once later bins arrive? Cleans the
        table cut at a few origins and compares the day so far with the same rows of the day
        cleaned to its end. Returns the number of cells that differ, per table."""
        differ = {k: 0 for k in ("volume", "speed", "low", "dropout")}
        cells = 0
        for d in days:
            start, end, H, expected = self._history(d)
            whole = self._live(H, expected, end)
            for h in hours:
                t0 = start + 12 * h
                part = self._live(H, expected, t0)
                for k in differ:
                    a, b = part[k].to_numpy()[start:t0], whole[k].to_numpy()[start:t0]
                    differ[k] += int((~((a == b) | (pd.isna(a) & pd.isna(b)))).sum())
                cells += a.size
        return differ, cells

    def _make_day(self, d):
        start, end, H, expected = self._history(d)
        live = self._live(H, expected, end)                                              # the day, live rules only

        def joined(key, fill):
            out = np.full((len(self.local), len(self.cams)), fill, dtype=type(fill) if fill is False else float)
            past = H[key].reindex(columns=self.cams).to_numpy()
            now = live[key].reindex(columns=self.cams).to_numpy()
            out[:start], out[start:end] = past[:start], now[start:end]
            return out

        raw_v, raw_s = self.T["vehicles"].to_numpy(float).copy(), self.T["speed"].to_numpy(float).copy()
        raw_v[end:], raw_s[end:] = np.nan, np.nan
        usual = np.full((len(self.local), len(self.cams)), np.nan)
        usual[:start] = H["usual"].to_numpy()
        dropout = np.zeros((len(self.local), len(self.cams)), bool)
        dropout[:end] = live["dropout"].to_numpy()
        ratio = (self.T["vehicles"].iloc[:start] / H["expected"]).where(H["dropout"])
        factor = ratio.median().where(ratio.notna().sum() >= 20)
        pooled = np.nanmedian(ratio.to_numpy()) if ratio.notna().values.any() else DEFAULT_DROPOUT_FACTOR
        return Day(day=d, start=start, end=end, local=self.local, volume=joined("volume", np.nan), speed=joined("speed", np.nan),
                   low=joined("low", False), raw_volume=raw_v, raw_speed=raw_s, dropout=dropout, usual=usual,
                   unusable=list(H["unusable"]), family=H["family"].reindex(self.cams).to_numpy(),
                   dropout_factor=factor.fillna(pooled).reindex(self.cams).to_numpy())

    def run(self, make):
        """Forecasts of one forecaster at every origin: {(variable, kind): array (origins, 72, cameras)}."""
        out = {(v, k): np.full((len(self.origins), STEPS, len(self.cams)), np.nan, np.float32)
               for v in ("volume", "speed") for k in ("underlying", "reported")}
        i = 0
        for d in self.scored_days:
            full = self.day(d)
            day = full.hidden()                       # the forecaster is fitted knowing nothing of the day,
            predict = make(day)
            for t0 in [t for t in self.origins if self.dates[t] == d]:
                day.reveal(full, t0)                  # and forecasts knowing it up to the origin
                f = predict(t0)
                out[("volume", "underlying")][i] = f["volume"]
                out[("speed", "underlying")][i] = f["speed"]
                out[("volume", "reported")][i] = f.get("volume_reported", day.as_reported(t0, f["volume"]))
                out[("speed", "reported")][i] = f.get("speed_reported", f["speed"])
                i += 1
        return out

    def targets(self, variable, kind):
        """The truth at every origin's 72 bins: array (origins, 72, cameras); NaN past the data."""
        truth = self.truth[(variable, kind)]
        pad = np.vstack([truth, np.full((STEPS, truth.shape[1]), np.nan)])
        return np.stack([pad[t:t + STEPS] for t in self.origins])

    def target_flag(self, flag):
        pad = np.vstack([flag, np.zeros((STEPS, flag.shape[1]), bool)])
        return np.stack([pad[t:t + STEPS] for t in self.origins])

    def coverage(self, forecasts, variable, kind):
        """Share (%) of the targets that have a truth on which every forecaster has a forecast."""
        y = self.targets(variable, kind)
        fkind = "reported" if kind == "reported" else "underlying"
        ok = ~np.isnan(y)
        both = ok.copy()
        for f in forecasts.values():
            both &= ~np.isnan(f[(variable, fkind)])
        return 100 * both.sum() / ok.sum()

    def score(self, forecasts, variable, kind, cameras=None, keep=None, hourly=False, by_day=False, by_camera=False):
        """Error by hour ahead for each forecaster, on the targets every forecaster has.

        forecasts: {name: output of run()}.  kind: "reported" or "clean" (clean scores the
        underlying forecast against the clean truth).  cameras: boolean mask of cameras to
        include.  keep: boolean array like the targets, to leave some out (the low episodes,
        say).  hourly: score the hour's mean instead of its 5-minute bins.
        Returns a table (forecasters x hours ahead) of the mean over cameras of
        mean absolute error / camera median, in %; with by_day, a dict of such tables per day;
        with by_camera, a dict per forecaster of tables (cameras x hours ahead), not averaged.
        """
        y = self.targets(variable, kind)
        fkind = "reported" if kind == "reported" else "underlying"
        ok = ~np.isnan(y)
        for f in forecasts.values():
            ok &= ~np.isnan(f[(variable, fkind)])
        if keep is not None:
            ok &= keep
        cams = np.ones(len(self.cams), bool) if cameras is None else np.asarray(cameras)
        days = np.array([self.dates[t] for t in self.origins])
        groups = {d: days == d for d in self.scored_days} if by_day else {"all": np.ones(len(days), bool)}
        tables = {}
        for g, sel in groups.items():
            rows = {}
            for name, f in forecasts.items():
                e = np.abs(f[(variable, fkind)] - y)
                row = {}
                for h in HOURS:
                    s = slice((h - 1) * 12, h * 12)
                    if hourly:
                        n = ok[sel, s].sum(axis=1)
                        fm = np.where(ok[sel, s], f[(variable, fkind)][sel, s], 0).sum(axis=1) / np.maximum(n, 1)
                        ym = np.where(ok[sel, s], y[sel, s], 0).sum(axis=1) / np.maximum(n, 1)
                        err = np.where(n >= 6, np.abs(fm - ym), np.nan)                    # origins x cameras
                        per_cam = np.nanmean(err, axis=0)
                    else:
                        err = np.where(ok[sel, s], e[sel, s], np.nan)
                        per_cam = np.nanmean(err.reshape(-1, err.shape[-1]), axis=0)
                    each = per_cam / self.scale[variable] * 100
                    row[f"{h} h"] = pd.Series(each, index=self.cams)[cams] if by_camera else np.nanmean(each[cams])
                rows[name] = row
            tables[g] = {name: pd.DataFrame(row) for name, row in rows.items()} if by_camera else pd.DataFrame(rows).T
        return tables if by_day else tables["all"]

    def index_cameras(self, forecasts, variable):
        """(origins, bins, cameras): the cameras of the network index (index_members) with a median and
        an underlying forecast from every forecaster in `forecasts`; for speed without the D11 cameras.
        With the model alone, these are the cameras forecast.py averages over."""
        raw, volume = self.truth[(variable, "reported")], self.truth[("volume", "reported")]
        inside = np.stack([index_members(raw, t, volume, self.dates) for t in self.origins])[:, None, :] & np.isfinite(self.scale[variable])[None, None, :]
        for f in forecasts.values():
            inside = inside & ~np.isnan(f[(variable, "underlying")])
        if variable == "speed":
            inside &= ~np.asarray(self.unusable)[None, None, :]
        return inside

    def score_network(self, forecasts, variable, hourly=False, by_day=False):
        """Network level (D24): the index is the average of underlying forecast / camera median over
        index_cameras: the cameras that reported in the hour before the forecast and have a forecast
        from every forecaster compared (with the model alone, the index forecast.py writes; with
        several, a comparison on common cameras). It is scored against the same average of the clean
        readings over those of its cameras that have a clean reading in the bin, where there are 10
        or more: a stand-in for the index's true value, which is not observed in full. Error as % of
        the index, by hour ahead; with by_day, a dict of such tables per day."""
        y = self.targets(variable, "clean") / self.scale[variable]
        inside = self.index_cameras(forecasts, variable)
        ok = inside & ~np.isnan(y)
        n, members = ok.sum(axis=2), inside.sum(axis=2)
        truth = np.where(ok, y, 0).sum(axis=2) / np.maximum(n, 1)
        days = np.array([self.dates[t] for t in self.origins])
        groups = {d: days == d for d in self.scored_days} if by_day else {"all": np.ones(len(days), bool)}
        tables = {}
        for g, sel in groups.items():
            rows = {}
            for name, f in forecasts.items():
                idx = np.where(inside, f[(variable, "underlying")] / self.scale[variable], 0).sum(axis=2) / np.maximum(members, 1)
                row = {}
                for h in HOURS:
                    s = slice((h - 1) * 12, h * 12)
                    good, i, t = n[sel, s] >= 10, idx[sel, s], truth[sel, s]
                    if hourly:
                        m = good.sum(axis=1)
                        a = np.where(good, i, 0).sum(axis=1) / np.maximum(m, 1)
                        b = np.where(good, t, 0).sum(axis=1) / np.maximum(m, 1)
                        e = (np.abs(a - b) / np.where(m >= 6, b, np.nan))[m >= 6]
                    else:
                        e = (np.abs(i - t) / np.where(good, t, np.nan))[good]
                    row[f"{h} h"] = e.mean() * 100 if e.size else np.nan
                rows[name] = row
            tables[g] = pd.DataFrame(rows).T
        return tables if by_day else tables["all"]

    def difference(self, forecasts, a, b, variable, kind="reported", cameras=None, network=False):
        """Forecaster a minus forecaster b on hourly means, day by day: the mean over the scored
        days and its standard error, per hour ahead (points of error). Negative: a is better."""
        pair = {a: forecasts[a], b: forecasts[b]}
        daily = (self.score_network(pair, variable, hourly=True, by_day=True) if network
                 else self.score(pair, variable, kind, cameras=cameras, hourly=True, by_day=True))
        diff = pd.DataFrame({d: t.loc[a] - t.loc[b] for d, t in daily.items()}).T
        return diff.mean(), diff.std() / np.sqrt(diff.count())


def main(track_b_dir):
    bench = Bench(track_b_dir)
    days = [bench.scored_days[i] for i in (2, 6, 11)]          # 6 Oct (blind camera, first dropout day), 10 Oct, 15 Oct
    differ, cells = bench.check_live(days)
    print(f"live rules on {', '.join(f'{d:%d %b}' for d in days)}, the day cut at 06:00, 12:00 and 18:00 against the day "
          f"cleaned to its end: {cells} cells per table")
    for k, n in differ.items():
        print(f"  {k:8s} {n} cells differ")
    print("  (0 everywhere: nothing the live rules say about a bin changes when later bins arrive)")


if __name__ == "__main__":
    main(sys.argv[1])
