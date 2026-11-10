"""Exploratory checks on the first minutes after the release, seen before they were written down.

These cannot be called robust under the test plan. They ask where the response sits: which
sizes of change, how many seconds after the release, and whether anything survives late entry.

    python -m src.analysis.exploratory
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src.analysis.event_study import read_ticks, release_time
from src.config import RESULTS, TICKS

HORIZONS_SECONDS = [5, 15, 30, 60, 120, 300]
ENTRY_DELAYS_SECONDS = [1, 5, 15, 30, 60]
BIG_CHANGE_BN = 0.25
SIZE_EDGES = [-1, 0, 0.1, 0.25, 0.5, 1, 99]
SIZE_LABELS = ["Unchanged", "Up to 0.1", "0.1 to 0.25", "0.25 to 0.5", "0.5 to 1", "Over 1"]
WINDOWS = {"Release to +5 minutes": (0, 5), "Release to +2 minutes": (0, 2), "-1 to +2 minutes": (-1, 2), "-2 to +5 minutes": (-2, 5), "-2 to release": (-2, 0)}


def quotes_around(day: pd.Timestamp) -> pd.DataFrame:
    """Quotes from the hour before to the hour after a release, sorted by time."""
    release = release_time(day)
    frames = [read_ticks(str(TICKS / f"{release + pd.Timedelta(hours=h):%Y%m%d_%H}.bi5")) for h in (-1, 0, 1)]
    return pd.concat(frames).sort_values("time").set_index("time")


def one_event(ev) -> dict:
    """Moves over each horizon and window in basis points, and the net result of entering late."""
    release, q = release_time(ev.announced), quotes_around(ev.announced)
    mid, spread = q.mid, q.spread_pct
    at_second = lambda s: mid.asof(release + pd.Timedelta(seconds=s))
    base, sign = at_second(0), np.sign(ev.change_bn)
    row = {"announced": ev.announced, "change_bn": ev.change_bn, "spread_bp": ev.spread_5m * 100}
    row |= {f"r{h}": 1e4 * np.log(at_second(h) / base) for h in HORIZONS_SECONDS}
    row |= {name: 1e4 * np.log(at_second(60 * b) / at_second(60 * a)) for name, (a, b) in WINDOWS.items()}
    exit_time = release + pd.Timedelta(minutes=5)
    for delay in ENTRY_DELAYS_SECONDS:
        entry = release + pd.Timedelta(seconds=delay)
        # Half the quoted spread is paid at entry and at exit. Slippage beyond the quote is not measured.
        cost = (spread.asof(entry) + spread.asof(exit_time)) / 2 * 100
        row[f"net{delay}"] = sign * 1e4 * np.log(mid.asof(exit_time) / mid.asof(entry)) - cost if sign else np.nan
    return row


def by_size(d: pd.DataFrame) -> pd.DataFrame:
    """The first-5-minute move in the expected direction, by size of the change."""
    x = d.assign(bucket=pd.cut(d.change_bn.abs(), SIZE_EDGES, labels=SIZE_LABELS), sign=np.sign(d.change_bn), move=d["Release to +5 minutes"])
    x["signed"] = x.move * x.sign
    rows = []
    for name, g in x.groupby("bucket", observed=True):
        se = g.signed.std() / np.sqrt(len(g)) if name != "Unchanged" else np.nan
        rows.append({"bucket": name, "n": len(g), "signed_bp": g.signed.mean() if name != "Unchanged" else np.nan, "se": se, "hit_rate": (g.signed > 0).mean() if name != "Unchanged" else np.nan,
                     "abs_bp": g.move.abs().mean(), "spread_bp": g.spread_bp.median()})
    return pd.DataFrame(rows)


def speed(d: pd.DataFrame) -> pd.DataFrame:
    """The slope per NOK 1bn at each horizon, in basis points."""
    rows = []
    y = d.announced.dt.year
    for sample, g in [("All releases", d), ("No 2022", d[y != 2022]), ("Since 2023", d[y >= 2023])]:
        for h in HORIZONS_SECONDS:
            m = smf.ols(f"r{h} ~ change_bn", g).fit(cov_type="HC3")
            rows.append({"sample": sample, "seconds": h, "slope_bp_per_bn": m.params["change_bn"], "se": m.bse["change_bn"]})
    return pd.DataFrame(rows)


def windows(d: pd.DataFrame) -> pd.DataFrame:
    """The slope in each window, overall and by year where a year has enough changes."""
    rows = []
    y = d.announced.dt.year
    for name in WINDOWS:
        data = d.rename(columns={name: "w"})
        for sample, g in [("All releases", data), ("No 2022", data[y != 2022]), ("Since 2023", data[y >= 2023])] + [(str(k), data[y == k]) for k in sorted(set(y)) if (data[y == k].change_bn != 0).sum() >= 3]:
            m = smf.ols("w ~ change_bn", g).fit(cov_type="HC3") if len(g) > 2 else None
            rows.append({"window": name, "sample": sample, "n": len(g), "changed": int((g.change_bn != 0).sum()), "slope_bp_per_bn": m.params["change_bn"], "se": m.bse["change_bn"], "t": m.tvalues["change_bn"], "r2": m.rsquared})
    return pd.DataFrame(rows)


def late_entry(d: pd.DataFrame) -> pd.DataFrame:
    """A rough net result from entering late on changes of at least NOK 0.25bn."""
    big = d[d.change_bn.abs() >= BIG_CHANGE_BN]
    y = big.announced.dt.year
    rows = []
    for sample, g in [("All releases", big), ("No 2022", big[y != 2022]), ("Since 2023", big[y >= 2023])]:
        for delay in ENTRY_DELAYS_SECONDS:
            x = g[f"net{delay}"]
            rows.append({"sample": sample, "delay_seconds": delay, "n": len(x), "mean_bp": x.mean(), "se": x.std() / np.sqrt(len(x)), "median_bp": x.median(), "win_rate": (x > 0).mean()})
    return pd.DataFrame(rows)


def main() -> None:
    """Build the event table from ticks and save each exploratory table."""
    events = pd.read_csv(RESULTS / "intraday_events.csv", parse_dates=["announced"])
    d = pd.DataFrame([one_event(ev) for ev in events.itertuples()])
    for name, frame in [("size", by_size(d)), ("speed", speed(d)), ("windows", windows(d)), ("late_entry", late_entry(d))]:
        frame.round(3).to_csv(RESULTS / f"exploratory_{name}.csv", index=False)
        print(name, "\n", frame.round(2).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
