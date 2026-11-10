"""How does EUR/NOK react when Norges Bank changes its announced daily FX amount?

Returns run between Norges Bank's daily fixings. The release is at 10:00 Oslo, before that
day's fixing, so day 0 contains it. A positive change means more NOK selling, so theory
says EUR/NOK should rise. EUR/SEK at the same fixing strips out moves shared across
Scandinavian currencies. The intraday test uses Dukascopy ticks where they are available.

    python -m src.analysis.event_study
"""
from __future__ import annotations

import lzma
import struct
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src.config import PROCESSED, RAW, REFERENCE, RESULTS, TICKS

START = "2015-01-01"
SEED = 20261102
N_SHUFFLES = 10000
MIN_INTRADAY_EVENTS = 20
WINDOW_MINUTES = range(-30, 65, 5)
OFFSETS = range(-5, 11)


def release_times() -> dict[pd.Timestamp, str]:
    """Oslo publish times read from Norges Bank's press pages. Every monthly page found says 10:00; mid-month changes differ."""
    t = pd.read_csv(REFERENCE / "release_times.csv", parse_dates=["announced"])
    return dict(zip(t.announced, t.time_oslo))


RELEASE_TIMES = release_times()


def release_time(day: pd.Timestamp) -> pd.Timestamp:
    """When a release came out, in UTC. A date with no press page found is assumed to be 10:00 Oslo."""
    return (day + pd.Timedelta(RELEASE_TIMES.get(day, "10:00") + ":00")).tz_localize("Europe/Oslo").tz_convert("UTC")


def load_fx() -> pd.DataFrame:
    """Read the daily Norges Bank fixings for EUR/NOK and EUR/SEK."""
    return pd.read_csv(RAW / "daily_fx.csv", parse_dates=["date"], index_col="date")


def build_panel() -> pd.DataFrame:
    """One row per announcement: the change in NOK bn and returns from the day before to two days after."""
    panel = pd.read_csv(PROCESSED / "announcements.csv", parse_dates=["announced"])
    panel = panel[panel.announced >= START].copy()
    px = load_fx()
    ret = np.log(px[["eurnok", "eursek"]]).diff() * 100
    positions = px.index.get_indexer(panel.announced, method="bfill")
    for offset, tag in [(-1, "m1"), (0, "0"), (1, "p1"), (2, "p2")]:
        idx = np.clip(positions + offset, 0, len(px) - 1)
        panel[f"eurnok_{tag}"] = ret.eurnok.values[idx]
        panel[f"eursek_{tag}"] = ret.eursek.values[idx]
    panel["change_bn"] = panel.change / 1000
    panel["year"] = panel.announced.dt.year
    return panel


def fit_row(name: str, formula: str, data: pd.DataFrame, term: str = "change_bn") -> dict:
    """Run one regression with HC3 standard errors and return its key numbers as a table row."""
    fit = smf.ols(formula, data=data).fit(cov_type="HC3")
    return {"spec": name, "coef_pct_per_bn": fit.params[term], "se": fit.bse[term], "p": fit.pvalues[term],
            "n": int(fit.nobs), "r2": fit.rsquared}


def shuffle_p(data: pd.DataFrame, rng: np.random.Generator, column: str = "eurnok_0") -> float:
    """Two-sided p from reassigning the announced changes across dates at random."""
    y = data[column].values - data[column].mean()
    x = data.change_bn.values - data.change_bn.mean()
    actual = abs((x * y).sum() / (x * x).sum())
    draws = np.array([abs((rng.permutation(x) * y).sum() / (x * x).sum()) for _ in range(N_SHUFFLES)])
    return float((draws >= actual).mean())


def leave_one_year_out(panel: pd.DataFrame) -> pd.DataFrame:
    """Re-estimate the day-0 effect with each year removed in turn."""
    rows = [{"dropped": int(y), **fit_row(f"Without {y}", "eurnok_0 ~ change_bn", panel[panel.year != y])}
            for y in sorted(panel.year.unique())]
    return pd.DataFrame(rows)


def event_time_paths(panel: pd.DataFrame) -> pd.DataFrame:
    """Average cumulative EUR/NOK path by direction, set to zero on the day before the release."""
    px = load_fx()
    ret = np.log(px.eurnok).diff().values * 100
    rows = []
    groups = [("Raised", panel.change > 0), ("Cut", panel.change < 0), ("Unchanged", panel.change == 0)]
    for name, mask in groups:
        positions = px.index.get_indexer(panel[mask].announced, method="bfill")
        for off in OFFSETS:
            valid = positions[(positions + off < len(ret)) & (positions + off > 0)]
            rows.append({"group": name, "offset": off, "mean_ret": np.nanmean(ret[valid + off]), "n": len(valid)})
    paths = pd.DataFrame(rows).sort_values(["group", "offset"])
    # Cumulate from day 0 forward and from day -1 backward, so day -1 is the zero point.
    out = []
    for name, g in paths.groupby("group"):
        g = g.set_index("offset")
        total = {-1: 0.0}
        for off in range(0, max(OFFSETS) + 1):
            total[off] = total[off - 1] + g.mean_ret[off]
        for off in range(-2, min(OFFSETS) - 1, -1):
            total[off] = total[off + 1] - g.mean_ret[off + 1]
        out += [{"group": name, "offset": k, "cum_pct": v, "n": int(g.n.iloc[0])} for k, v in sorted(total.items())]
    return pd.DataFrame(out)


def read_ticks(path: str) -> pd.DataFrame:
    """Ticks from one Dukascopy hour file named YYYYMMDD_HH.bi5, as UTC mids and quoted spreads in percent."""
    raw = Path(path).read_bytes()
    if not raw:
        return pd.DataFrame(columns=["time", "mid", "spread_pct"])
    data = lzma.decompress(raw)
    hour = pd.to_datetime(Path(path).stem, format="%Y%m%d_%H", utc=True)
    arr = np.array([struct.unpack(">3i2f", data[i:i + 20])[:3] for i in range(0, len(data), 20)])
    mid = (arr[:, 1] + arr[:, 2]) / 2e5
    return pd.DataFrame({"time": hour + pd.to_timedelta(arr[:, 0], unit="ms"), "mid": mid,
                         "spread_pct": 100 * (arr[:, 1] - arr[:, 2]) / 1e5 / mid})


def intraday(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """EUR/NOK moves around the 10:00 Oslo release, in percent, relative to the release time."""
    rows, paths = [], []
    for _, ev in panel.iterrows():
        release = release_time(ev.announced)
        needed = [TICKS / f"{release + pd.Timedelta(hours=h):%Y%m%d_%H}.bi5" for h in (-1, 0, 1)]
        if not all(p.exists() for p in needed):
            continue
        quotes = pd.concat([read_ticks(str(p)) for p in needed])
        if quotes.empty:
            continue
        quotes = quotes.sort_values("time").set_index("time")
        ticks = quotes.mid
        window = ticks[(ticks.index >= release - pd.Timedelta(minutes=30)) & (ticks.index <= release + pd.Timedelta(minutes=60))]
        if len(window) < 100:
            continue
        at = lambda minutes: ticks.asof(release + pd.Timedelta(minutes=minutes))
        base = at(0)
        first_5m = quotes.spread_pct[(quotes.index >= release) & (quotes.index < release + pd.Timedelta(minutes=5))]
        rows.append({"announced": ev.announced, "change_bn": ev.change_bn, "mid_month_revision": ev.mid_month_revision,
                     "ticks": len(window), "spread_5m": first_5m.median(),
                     "pre_30m": 100 * np.log(base / at(-30)), "post_5m": 100 * np.log(at(5) / base),
                     "post_30m": 100 * np.log(at(30) / base), "post_60m": 100 * np.log(at(60) / base),
                     "post_5_to_60m": 100 * np.log(at(60) / at(5))})
        paths += [{"announced": ev.announced, "change_bn": ev.change_bn, "minutes": m, "pct": 100 * np.log(at(m) / base)} for m in WINDOW_MINUTES]
    return pd.DataFrame(rows), pd.DataFrame(paths)


def intraday_samples(events: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The cuts of the tick sample that matter: 2022, single large changes, and sub-periods."""
    year = events.announced.dt.year
    largest_recent = events.announced == "2023-12-29"
    return {"All events": events,
            "No 2022": events[year != 2022],
            "No 2020 or 2022": events[~year.isin([2020, 2022])],
            "No 2022 or 29 Dec 2023": events[(year != 2022) & ~largest_recent],
            "Changes under NOK 1bn": events[events.change_bn.abs() < 1],
            "No mid-month changes": events[~events.mid_month_revision],
            "2015-2019": events[year <= 2019],
            "2020-2022": events[year.between(2020, 2022)],
            "Since 2023": events[year >= 2023],
            "Since 2023, no 29 Dec 2023": events[(year >= 2023) & ~largest_recent]}


def intraday_by_sample(events: pd.DataFrame) -> pd.DataFrame:
    """Estimate the 5-minute, 60-minute and 5-to-60-minute effects in each sample."""
    rows = []
    for name, data in intraday_samples(events).items():
        if data.change_bn.nunique() < 3:  # a partial tick download can leave a period empty
            continue
        row = {"sample": name, "n": len(data), "changed": int((data.change_bn != 0).sum())}
        for window in ("post_5m", "post_60m", "post_5_to_60m"):
            fit = fit_row(name, f"{window} ~ change_bn", data)
            row |= {f"{window}_coef": fit["coef_pct_per_bn"], f"{window}_se": fit["se"], f"{window}_p": fit["p"]}
        rows.append(row)
    return pd.DataFrame(rows)


def intraday_response(events: pd.DataFrame, paths: pd.DataFrame) -> pd.DataFrame:
    """The estimate at each minute around the release, so the build-up can be drawn."""
    rows = []
    for name in ("All events", "No 2022", "Since 2023"):
        keep = intraday_samples(events)[name].announced
        data = paths[paths.announced.isin(keep)]
        for minute, g in data.groupby("minutes"):
            if minute != 0:
                fit = fit_row(name, "pct ~ change_bn", g)
                rows.append({"sample": name, "minutes": minute, "coef_pct_per_bn": fit["coef_pct_per_bn"], "se": fit["se"]})
        rows.append({"sample": name, "minutes": 0, "coef_pct_per_bn": 0.0, "se": 0.0})
    return pd.DataFrame(rows).sort_values(["sample", "minutes"])


def release_timing(paths: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute 5-minute move just before and just after 10:00, to test the assumed release time."""
    wide = paths.pivot(index="announced", columns="minutes", values="pct")
    moves = pd.DataFrame({"before": (wide[0] - wide[-5]).abs(), "after": (wide[5] - wide[0]).abs()})
    year = moves.index.year
    groups = {"All events": moves, "2015-2019": moves[year <= 2019], "2020-2022": moves[(year >= 2020) & (year <= 2022)],
              "Since 2023": moves[year >= 2023]} | {str(y): moves[year == y] for y in sorted(set(year))}
    return pd.DataFrame([{"group": k, "n": len(g), "before": g.before.mean(), "after": g.after.mean()} for k, g in groups.items()])


def intraday_extra(events: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """Shuffle tests, hit rate and the size of a typical move against the quoted spread."""
    changed = events[events.change_bn != 0]
    median_change = changed.change_bn.abs().median()
    coef = fit_row("", "post_5m ~ change_bn", events)["coef_pct_per_bn"]
    return pd.Series({"shuffle_p_5m": shuffle_p(events, rng, "post_5m"), "shuffle_p_60m": shuffle_p(events, rng, "post_60m"),
                      "hit_rate_5m": (changed.post_5m * np.sign(changed.change_bn) > 0).mean(),
                      "median_change_bn": median_change, "implied_move_bp": 100 * coef * median_change,
                      "median_spread_bp": 100 * events.spread_5m.median(),
                      "raised_5m": events[events.change_bn > 0].post_5m.mean(), "raised_n": (events.change_bn > 0).sum(),
                      "cut_5m": events[events.change_bn < 0].post_5m.mean(), "cut_n": (events.change_bn < 0).sum(),
                      "unchanged_5m": events[events.change_bn == 0].post_5m.mean()})


def main() -> None:
    """Run the daily event study, then the intraday tests if enough tick data is on disk, and save the results."""
    RESULTS.mkdir(exist_ok=True)
    panel = build_panel()
    panel.round(4).to_csv(RESULTS / "event_panel.csv", index=False)
    rng = np.random.default_rng(SEED)

    specs = [("Day 0, 2015-2026", "eurnok_0 ~ change_bn", panel),
             ("Day 0, with EUR/SEK control", "eurnok_0 ~ change_bn + eursek_0", panel),
             ("Day 0, no 2020", "eurnok_0 ~ change_bn", panel[panel.year != 2020]),
             ("Day 0, no 2022", "eurnok_0 ~ change_bn", panel[panel.year != 2022]),
             ("Day 0, no 2020 or 2022", "eurnok_0 ~ change_bn", panel[~panel.year.isin([2020, 2022])]),
             ("Day 0, since 2023", "eurnok_0 ~ change_bn", panel[panel.year >= 2023]),
             ("Day 0, no mid-month changes", "eurnok_0 ~ change_bn", panel[~panel.mid_month_revision]),
             ("Placebo, day before", "eurnok_m1 ~ change_bn", panel),
             ("Day after", "eurnok_p1 ~ change_bn", panel),
             ("Two days after", "eurnok_p2 ~ change_bn", panel)]
    table = pd.DataFrame([fit_row(*s) for s in specs])
    table.round(4).to_csv(RESULTS / "daily_regressions.csv", index=False)
    print(table.round(3).to_string(index=False))
    shuffle = shuffle_p(panel, rng)
    print("shuffle p, day 0:", shuffle, "| n", len(panel), "| changed", int((panel.change != 0).sum()))

    loo = leave_one_year_out(panel)
    loo.round(4).to_csv(RESULTS / "leave_one_year_out.csv", index=False)
    print(loo[["dropped", "coef_pct_per_bn", "se", "p"]].round(3).to_string(index=False))
    event_time_paths(panel).round(4).to_csv(RESULTS / "event_time_paths.csv", index=False)

    rows = []
    for name, mask in [("Unchanged", panel.change == 0), ("Raised", panel.change > 0), ("Cut", panel.change < 0),
                       ("Raised by NOK 0.5bn+", panel.change >= 500), ("Cut by NOK 0.5bn+", panel.change <= -500)]:
        g = panel[mask].eurnok_0
        rows.append({"group": name, "n": len(g), "mean_day0_pct": g.mean(), "se": g.std() / np.sqrt(len(g))})
    groups = pd.DataFrame(rows)
    groups.round(4).to_csv(RESULTS / "day0_by_direction.csv", index=False)
    print(groups.round(3).to_string(index=False))

    changed = panel[panel.change != 0]
    hit = (changed.eurnok_0 * np.sign(changed.change_bn) > 0).mean()
    pd.Series({"shuffle_p": shuffle, "hit_rate": hit, "changes": len(changed)}).to_csv(RESULTS / "daily_extra.csv", header=["value"])
    print("share of changes with EUR/NOK moving the expected way:", round(hit, 3), "of", len(changed))

    events, paths = intraday(panel)
    events.round(4).to_csv(RESULTS / "intraday_events.csv", index=False)
    paths.round(4).to_csv(RESULTS / "intraday_paths.csv", index=False)
    print("intraday events usable", len(events), "| with a changed amount", int((events.change_bn != 0).sum()))
    if len(events) >= MIN_INTRADAY_EVENTS:
        windows = {"pre_30m": "30 minutes before", "post_5m": "First 5 minutes after", "post_30m": "First 30 minutes after",
                   "post_60m": "First 60 minutes after", "post_5_to_60m": "From 5 to 60 minutes after"}
        intra = pd.DataFrame([fit_row(label, f"{w} ~ change_bn", events) for w, label in windows.items()])
        intra.round(4).to_csv(RESULTS / "intraday_regressions.csv", index=False)
        print(intra.round(3).to_string(index=False))
        print("range", events.announced.min().date(), events.announced.max().date())

        by_sample = intraday_by_sample(events)
        by_sample.round(4).to_csv(RESULTS / "intraday_by_sample.csv", index=False)
        print(by_sample.round(3).to_string(index=False))
        intraday_response(events, paths).round(4).to_csv(RESULTS / "intraday_response.csv", index=False)
        timing = release_timing(paths)
        timing.round(4).to_csv(RESULTS / "intraday_timing.csv", index=False)
        print(timing.round(3).to_string(index=False))
        extra = intraday_extra(events, rng)
        extra.to_csv(RESULTS / "intraday_extra.csv", header=["value"])
        print(extra.round(3).to_string())


if __name__ == "__main__":
    main()
