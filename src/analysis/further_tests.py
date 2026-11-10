"""The further tests set out in reference/test_plan.md, written before any of them was run.

Is the first-5-minute response to the announced amount specific to the release window, and
does it depend on a few large changes? The placebo tests that need extra candles run only
once src.data.download_candles has finished.

    python -m src.analysis.further_tests
"""
from __future__ import annotations

import lzma
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import spearmanr, t as student_t, theilslopes
from statsmodels.stats.multitest import multipletests

from src.analysis.event_study import SEED, build_panel, read_ticks, release_time
from src.analysis.forecast import FEATURES, MIN_TRAIN, TEST_START, TRAIN_START, build_features, walk_forward
from src.config import RAW, RESULTS, TICKS
from src.data.download_candles import CANDLES, previous_trading_day

STEP = 5
FIRST, LAST = -60, 120  # every release has ticks across this range of minutes
SETTLE = 30  # windows this soon after the release are not used as placebos
N_DRAWS = 20000
MIN_CANDLE_EVENTS = 100
FOLLOW_THROUGH_BOUND = 0.135  # one median quoted spread (2.7bp) at the median change (NOK 0.2bn), in % per NOK 1bn
PPM_BOUND = 0.5  # half of the 1% cited in market notes, in %


def window_returns(panel: pd.DataFrame) -> pd.DataFrame:
    """EUR/NOK returns over every five-minute window around each release, in percent."""
    rows = []
    for _, ev in panel.iterrows():
        release = release_time(ev.announced)
        hours = [release + pd.Timedelta(hours=h) for h in (-1, 0, 1)]
        files = [TICKS / f"{h:%Y%m%d_%H}.bi5" for h in hours]
        if not all(f.exists() for f in files):
            continue
        ticks = pd.concat([read_ticks(str(f)) for f in files]).sort_values("time").set_index("time").mid
        if ticks.empty:
            continue
        grid = range(FIRST, LAST, STEP)
        levels = [ticks.asof(release + pd.Timedelta(minutes=m)) for m in list(grid) + [LAST]]
        rets = 100 * np.diff(np.log(np.array(levels, dtype=float)))
        rows += [{"announced": ev.announced, "change_bn": ev.change_bn, "start": m, "ret": r} for m, r in zip(grid, rets)]
    return pd.DataFrame(rows)


def fit(data: pd.DataFrame, y: str = "ret"):
    """OLS of a return on the change in the amount, with HC3 standard errors."""
    return smf.ols(f"{y} ~ change_bn", data=data).fit(cov_type="HC3")


def by_window(windows: pd.DataFrame) -> pd.DataFrame:
    """The same regression on every five-minute window, marking which ones are placebos."""
    rows = []
    for start, g in windows.dropna(subset=["ret"]).groupby("start"):
        m = fit(g)
        rows.append({"start": start, "coef": m.params["change_bn"], "se": m.bse["change_bn"], "t": m.tvalues["change_bn"], "p": m.pvalues["change_bn"],
                     "n": int(m.nobs), "is_placebo": start < 0 or start >= SETTLE})
    return pd.DataFrame(rows)


def sign_flip_p(y: np.ndarray, x: np.ndarray, rng: np.random.Generator) -> float:
    """Two-sided test that randomly flips the sign of each residual under no effect."""
    y, x = y - y.mean(), x - x.mean()
    actual = abs(x @ y) / (x @ x)
    signs = rng.choice([-1.0, 1.0], size=(N_DRAWS, len(y)))
    return float((np.abs(signs @ (x * y)) / (x @ x) >= actual).mean())


def shuffle_p(y: np.ndarray, x: np.ndarray, rng: np.random.Generator) -> float:
    """Two-sided test that randomly reassigns the changes across releases."""
    y, x = y - y.mean(), x - x.mean()
    actual = abs(x @ y) / (x @ x)
    draws = np.array([abs(rng.permutation(x) @ y) / (x @ x) for _ in range(N_DRAWS)])
    return float((draws >= actual).mean())


def studentised_shuffle_p(y: np.ndarray, x: np.ndarray, rng: np.random.Generator) -> float:
    """Shuffle test on the robust t-statistic, which stays valid if volatility differs across dates, as it did in 2022."""
    def robust_t(values: np.ndarray) -> float:
        """The slope over its heteroskedasticity-robust standard error."""
        v = values - values.mean()
        slope = v @ y / (v @ v)
        return abs(slope) * (v @ v) / np.sqrt(((v * (y - y.mean() - slope * v)) ** 2).sum())
    actual = robust_t(x)
    return float(np.mean([robust_t(rng.permutation(x)) >= actual for _ in range(N_DRAWS)]))


def robust_estimates(events: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """The 5-minute estimate under methods that large changes cannot dominate."""
    y, x = events.post_5m.values, events.change_bn.values
    slope, _, low, high = theilslopes(y, x, 0.95)
    rho, rho_p = spearmanr(x, y)
    base = fit(events, "post_5m")
    changed = events[events.change_bn != 0]
    return pd.DataFrame([
        {"method": "OLS with HC3 errors", "estimate": base.params["change_bn"], "low": base.conf_int().loc["change_bn", 0], "high": base.conf_int().loc["change_bn", 1], "p": base.pvalues["change_bn"]},
        {"method": "Theil-Sen slope, all releases", "estimate": slope, "low": low, "high": high, "p": np.nan},
        {"method": "Theil-Sen slope, changes only", **dict(zip(["estimate", "_", "low", "high"], theilslopes(changed.post_5m.values, changed.change_bn.values, 0.95))), "p": np.nan},
        {"method": "Sign-flip test", "estimate": base.params["change_bn"], "low": np.nan, "high": np.nan, "p": sign_flip_p(y, x, rng)},
        {"method": "Shuffle test", "estimate": base.params["change_bn"], "low": np.nan, "high": np.nan, "p": shuffle_p(y, x, rng)},
        {"method": "Studentised shuffle test", "estimate": base.params["change_bn"], "low": np.nan, "high": np.nan, "p": studentised_shuffle_p(y, x, rng)},
        {"method": "Spearman rank correlation", "estimate": rho, "low": np.nan, "high": np.nan, "p": rho_p}]).drop(columns="_")


def influence(events: pd.DataFrame) -> pd.DataFrame:
    """The estimate after removing the most influential releases and each year in turn."""
    y = "post_5m"
    d = events.assign(year=events.announced.dt.year).reset_index(drop=True)
    cooks = smf.ols(f"{y} ~ change_bn", data=d).fit().get_influence().cooks_distance[0]
    order = np.argsort(cooks)[::-1]
    rows = [{"test": "All releases", "dropped": "", **row(fit(d, y))}]
    for k in (1, 3, 5):
        names = ", ".join(str(a.date()) for a in d.announced.iloc[order[:k]])
        rows.append({"test": f"Without the {k} most influential", "dropped": names, **row(fit(d.drop(index=order[:k]), y))})
    for year in sorted(d.year.unique()):
        rows.append({"test": f"Without {year}", "dropped": "", **row(fit(d[d.year != year], y))})
    return pd.DataFrame(rows)


def row(m) -> dict:
    """The change coefficient from a fitted model, as a table row."""
    return {"coef": m.params["change_bn"], "se": m.bse["change_bn"], "p": m.pvalues["change_bn"], "n": int(m.nobs)}


def rolling(events: pd.DataFrame, width: int = 60) -> pd.DataFrame:
    """Estimate over each run of consecutive releases, to see any change through time."""
    d = events.sort_values("announced").reset_index(drop=True)
    return pd.DataFrame([{"last_release": d.announced[i], **row(fit(d.iloc[i - width + 1:i + 1], "post_5m"))} for i in range(width - 1, len(d))])


def read_candles(path: Path) -> pd.Series:
    """Bid closes from one day's candle file, in raw points, by UTC minute. Empty when there was no trading."""
    raw = path.read_bytes()
    if not raw:
        return pd.Series(dtype=float)
    data = lzma.decompress(raw)
    rows = np.array([struct.unpack(">5if", data[i:i + 24]) for i in range(0, len(data), 24)])
    day = pd.to_datetime(path.stem, format="%Y%m%d", utc=True)
    live = rows[:, 5] > 0  # closed-market minutes are flat bars with no volume
    return pd.Series(rows[live, 2], index=day + pd.to_timedelta(rows[live, 0], unit="s"))


def candle_return(path: Path, day: pd.Timestamp, minutes: int = 5) -> float:
    """Percent change from just before 10:00 Oslo to the given minutes after, using candles for that date."""
    closes = read_candles(path)
    if closes.empty:
        return np.nan
    start = release_time(day)
    # A candle closes at the end of its minute, so the bar stamped one minute earlier ends at the target.
    before, after = closes.asof(start - pd.Timedelta(minutes=1)), closes.asof(start + pd.Timedelta(minutes=minutes - 1))
    return 100 * np.log(after / before) if before > 0 and after > 0 else np.nan


def candle_placebos(events: pd.DataFrame) -> pd.DataFrame:
    """The planned placebos: EUR/NOK at 10:00 the day before, and EUR/SEK at 10:00 on the day."""
    rows = []
    for _, ev in events.iterrows():
        before = previous_trading_day(ev.announced)
        nok, sek = CANDLES / "EURNOK" / f"{before:%Y%m%d}.bi5", CANDLES / "EURSEK" / f"{ev.announced:%Y%m%d}.bi5"
        rows.append({"announced": ev.announced, "change_bn": ev.change_bn, "post_5m": ev.post_5m,
                     "nok_before": candle_return(nok, before) if nok.exists() else np.nan,
                     "sek_day": candle_return(sek, ev.announced) if sek.exists() else np.nan})
    d = pd.DataFrame(rows)
    out = []
    for name, y in [("EUR/NOK at 10:00 the day before", "nok_before"), ("EUR/SEK at 10:00 on the day", "sek_day")]:
        g = d.dropna(subset=[y])
        if len(g) >= MIN_CANDLE_EVENTS:
            out.append({"test": name, **row(fit(g, y))})
    both = d.dropna(subset=["sek_day"])
    if len(both) >= MIN_CANDLE_EVENTS:
        both = both.assign(nok_less_sek=both.post_5m - both.sek_day)
        out.append({"test": "EUR/NOK less EUR/SEK at 10:00 on the day", **row(fit(both, "nok_less_sek"))})
    return pd.DataFrame(out)


def size_of_flow(events: pd.DataFrame) -> pd.Series:
    """Express the estimate per EUR bn of the month's total flow, for comparison with other flow studies."""
    fx = pd.read_csv(RAW / "daily_fx.csv", parse_dates=["date"], index_col="date").eurnok
    level = fx.reindex(events.announced, method="ffill").mean()
    coef = fit(events, "post_5m").params["change_bn"]
    days_per_month = 21
    eur_bn_month = days_per_month / level  # NOK 1bn a day over a month, in EUR bn
    return pd.Series({"eurnok_mean": level, "eur_bn_per_month_per_nok_bn_day": eur_bn_month, "pct_per_eur_bn_of_monthly_flow": coef / eur_bn_month})


def spreads_around_release(panel: pd.DataFrame) -> pd.DataFrame:
    """Median quoted spread before, during and after the first minutes, in basis points."""
    spans = {"30 to 5 minutes before": (-30, -5), "Last 5 minutes before": (-5, 0), "First minute after": (0, 1), "First 5 minutes after": (0, 5), "5 to 30 minutes after": (5, 30), "30 to 60 minutes after": (30, 60)}
    rows = []
    for _, ev in panel.iterrows():
        release = release_time(ev.announced)
        files = [TICKS / f"{release + pd.Timedelta(hours=h):%Y%m%d_%H}.bi5" for h in (-1, 0, 1)]
        if not all(f.exists() for f in files):
            continue
        q = pd.concat([read_ticks(str(f)) for f in files]).set_index("time").spread_pct
        minutes = (q.index - release).total_seconds() / 60
        rows.append({name: 100 * q[(minutes >= lo) & (minutes < hi)].median() for name, (lo, hi) in spans.items()})
    d = pd.DataFrame(rows)
    return pd.DataFrame({"window": d.columns, "median_spread_bp": d.median().values})


def forecast_features() -> pd.DataFrame:
    """Add the gas change and the versions of the price signals scaled by the year's remaining trading days."""
    a = build_features()
    gas = pd.read_csv(RAW / "gas.csv", parse_dates=["month"], index_col="month").gas_europe
    change = (np.log(gas).diff(3) * 100).rename("gas_3m")
    # A month's price is published early the next month, so a release can use up to the month before.
    a["gas_3m"] = change.reindex(a.announced.dt.to_period("M").dt.to_timestamp() - pd.DateOffset(months=1)).values
    # The amount applies from the month after the release, so count the trading days from then on.
    first = pd.to_datetime(a.month.astype(str) + "-01")
    year_end = first.dt.to_period("Y").dt.end_time.dt.normalize()
    left = np.busday_count(first.values.astype("datetime64[D]"), (year_end + pd.Timedelta(days=1)).values.astype("datetime64[D]"))
    a["scale"] = 260 / left
    a["brent_scaled"], a["gas_scaled"] = a.brent_3m * a.scale, a.gas_3m * a.scale
    return a


def two_step_forecast(a: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Walk forward with the chance of a change times the expected size of a change.

    The amount is unchanged in about half of months, so a single regression fits neither the
    zeros nor the changes well.
    """
    usable = a[a.announced >= TRAIN_START].dropna(subset=features + ["change"]).reset_index(drop=True)
    rows = []
    for i, row in usable.iterrows():
        if row.announced < pd.Timestamp(TEST_START) or i < MIN_TRAIN:
            continue
        train = usable.iloc[:i]
        x_new = np.r_[1.0, row[features].values.astype(float)]
        moved = (train.change != 0).astype(float)
        try:
            chance = sm.Logit(moved, sm.add_constant(train[features])).fit(disp=0, maxiter=200).predict(x_new.reshape(1, -1))[0]
        except (np.linalg.LinAlgError, sm.tools.sm_exceptions.PerfectSeparationError):
            chance = moved.mean()
        changed = train[train.change != 0]
        size = float(np.dot(sm.OLS(changed.change, sm.add_constant(changed[features])).fit().params.values, x_new))
        rows.append({"announced": row.announced, "actual_change": row.change, "forecast_change": chance * size, "surprise": row.change - chance * size})
    return pd.DataFrame(rows)


def clark_west(g: pd.DataFrame) -> tuple[float, float]:
    """Clark and West's test of a model that nests no change: positive means the model adds to no change."""
    adjusted = g.actual_change ** 2 - (g.surprise ** 2 - g.forecast_change ** 2)
    hac = sm.OLS(adjusted, np.ones(len(adjusted))).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    t_stat = float(hac.tvalues.iloc[0])
    return t_stat, float(student_t.sf(t_stat, len(g) - 1))


def forecast_models() -> pd.DataFrame:
    """Score the forecasts against no change: the plan's original test on absolute error, and Clark and West on squared error, added later."""
    a = forecast_features().dropna(subset=["gas_3m"])
    scaled = ["level_prev", "prev_change", "brent_scaled", "gas_scaled", "is_jan", "is_feb"]
    runs = {"Existing: Brent and seasonality": walk_forward(a, FEATURES), "A: adds gas": walk_forward(a, FEATURES + ["gas_3m"]),
            "B: prices scaled by days left": walk_forward(a, scaled), "Two-step, with gas": two_step_forecast(a, FEATURES + ["gas_3m"]),
            "Two-step, scaled by days left": two_step_forecast(a, scaled)}
    rows = []
    for name, f in runs.items():
        for label, g in [("All months", f), ("Since 2023", f[f.announced >= "2023-01-01"])]:
            t_stat, p_value = clark_west(g)
            gain = g.actual_change.abs() - g.surprise.abs()
            hac = sm.OLS(gain, np.ones(len(gain))).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
            rows.append({"model": name, "sample": label, "n": len(g), "no_change_mse": (g.actual_change ** 2).mean(), "model_mse": (g.surprise ** 2).mean(),
                         "no_change_mae": g.actual_change.abs().mean(), "model_mae": g.surprise.abs().mean(), "mae_t_hac": hac.tvalues.iloc[0], "mae_p_hac": hac.pvalues.iloc[0], "cw_t": t_stat, "cw_p": p_value})
    return pd.DataFrame(rows)


def verdict(events: pd.DataFrame, table: pd.DataFrame, summary: pd.Series, robust: pd.DataFrame, drop: pd.DataFrame, placebos: pd.DataFrame) -> pd.DataFrame:
    """Apply the plan's five rules to the first-5-minute response."""
    by_method, base = robust.set_index("method"), table[table.start == 0].iloc[0]
    worst = drop[drop.test.str.match(r"Without \d{4}")]
    one = drop[drop.test == "Without the 1 most influential"].iloc[0]
    five = drop[drop.test == "Without the 5 most influential"].iloc[0]
    # With no placebo window as large, the randomisation p-value is at most one over the number of windows plus one.
    window_p = (summary.placebos_with_larger_t + 1) / (summary.placebo_windows + 1)
    claims = {"First 5 minutes, all releases": base.p, "Sign-flip test": by_method.loc["Sign-flip test", "p"], "Without the five most influential": five.p,
              "Stands out from the other 5-minute windows": window_p, "Rank correlation": by_method.loc["Spearman rank correlation", "p"]}
    holm = dict(zip(claims, multipletests(list(claims.values()), method="holm")[1]))
    rows = [{"rule": f"Multiple testing: {k}", "value": f"p={p:.4f}, Holm p={holm[k]:.4f}", "passed": holm[k] < 0.05} for k, p in claims.items()]
    rows.insert(0, {"rule": "Two kinds of inference", "value": f"HC3 p={base.p:.4f}, shuffle p={by_method.loc['Shuffle test', 'p']:.4f}, studentised shuffle p={by_method.loc['Studentised shuffle test', 'p']:.4f}, sign-flip p={by_method.loc['Sign-flip test', 'p']:.4f}",
                    "passed": bool(base.p < 0.05 and by_method.loc["Shuffle test", "p"] < 0.05 and by_method.loc["Studentised shuffle test", "p"] < 0.05)})
    rows.append({"rule": "No single year", "value": f"smallest {worst.coef.min():.3f}, largest p={worst.p.max():.3f}", "passed": bool(worst.coef.min() > 0 and worst.p.max() <= 0.10)})
    rows.append({"rule": "No single event", "value": f"without {one.dropped}: {one.coef:.3f}", "passed": bool(one.coef > 0)})
    if placebos.empty:
        rows.append({"rule": "Clean placebo", "value": "candles not ready", "passed": False})
    else:
        checks = placebos[placebos.test.str.contains("day before|on the day") & ~placebos.test.str.contains("less")]
        worst_placebo = checks.coef.abs().max()
        rows.append({"rule": "Clean placebo", "value": "; ".join(f"{r.test}: {r.coef:.3f} (p={r.p:.2f}, n={r.n:.0f})" for r in checks.itertuples()),
                     "passed": bool(worst_placebo < 0.5 * base.coef and (checks.p > 0.05).all())})
    return pd.DataFrame(rows)


def no_effect_tests(events: pd.DataFrame) -> pd.DataFrame:
    """Are the claims of no effect inside the plan's bounds? A 90% interval inside the bound means two one-sided tests pass."""
    rows = []
    d = events.assign(year=events.announced.dt.year)
    for name, g in [("All releases", d), ("No 2022", d[d.year != 2022]), ("Since 2023", d[d.year >= 2023])]:
        m = fit(g, "post_5_to_60m")
        rows.append({"claim": "Follow-through, minute 5 to 60", "sample": name, "estimate": m.params["change_bn"], "low90": m.params["change_bn"] - 1.645 * m.bse["change_bn"],
                     "high90": m.params["change_bn"] + 1.645 * m.bse["change_bn"], "low95": m.params["change_bn"] - 1.96 * m.bse["change_bn"], "high95": m.params["change_bn"] + 1.96 * m.bse["change_bn"], "bound": FOLLOW_THROUGH_BOUND})
    ppm = pd.read_csv(RESULTS / "ppm_summary.csv")
    for r in ppm.itertuples():
        q90, q95 = student_t.ppf(0.95, r.years - 1), student_t.ppf(0.975, r.years - 1)
        rows.append({"claim": f"December EUR/SEK, {r.window}", "sample": "2015-2025", "estimate": r.dec_mean, "low90": r.dec_mean - q90 * r.dec_se, "high90": r.dec_mean + q90 * r.dec_se,
                     "low95": r.dec_mean - q95 * r.dec_se, "high95": r.dec_mean + q95 * r.dec_se, "bound": PPM_BOUND})
    out = pd.DataFrame(rows)
    inside = (out.low90 >= -out.bound) & (out.high90 <= out.bound)
    apart = (out.low95 > 0) | (out.high95 < 0)
    out["verdict"] = np.select([inside, apart], ["No effect, within the bound", "Differs from zero"], "Inconclusive")
    return out


def main() -> None:
    """Run the planned tests and save every table."""
    rng = np.random.default_rng(SEED)
    panel = build_panel()
    events = pd.read_csv(RESULTS / "intraday_events.csv", parse_dates=["announced"])
    table = by_window(window_returns(panel))
    table.round(4).to_csv(RESULTS / "further_by_window.csv", index=False)
    placebo = table[table.is_placebo]
    release = table[table.start == 0].iloc[0]
    summary = pd.Series({"release_t": release.t, "placebo_windows": len(placebo), "placebos_with_larger_t": int((placebo.t.abs() >= abs(release.t)).sum()),
                         "largest_placebo_t": placebo.t.abs().max(), "placebos_p_below_5pct": int((placebo.p < 0.05).sum()), "placebo_mean_abs_coef": placebo.coef.abs().mean(), "placebo_coef_sd": placebo.coef.std(), "release_in_placebo_sds": release.coef / placebo.coef.std()})
    summary.to_csv(RESULTS / "further_window_summary.csv", header=["value"])
    robust, drop, roll = robust_estimates(events, rng), influence(events), rolling(events)
    robust.round(4).to_csv(RESULTS / "further_robust_estimates.csv", index=False)
    drop.round(4).to_csv(RESULTS / "further_influence.csv", index=False)
    roll.round(4).to_csv(RESULTS / "further_rolling.csv", index=False)
    placebos = candle_placebos(events)
    placebos.round(4).to_csv(RESULTS / "further_candle_placebos.csv", index=False)
    flow = size_of_flow(events)
    flow.to_csv(RESULTS / "further_size_of_flow.csv", header=["value"])
    spreads = spreads_around_release(panel)
    spreads.round(3).to_csv(RESULTS / "further_spreads.csv", index=False)
    print(spreads.round(2).to_string(index=False))
    models = forecast_models()
    models.round(3).to_csv(RESULTS / "further_forecast_models.csv", index=False)
    print(models.round(2).to_string(index=False))
    rules = verdict(events, table, summary, robust, drop, placebos)
    rules.to_csv(RESULTS / "further_verdict.csv", index=False)
    print(rules.to_string(index=False))
    bounds = no_effect_tests(events)
    bounds.round(4).to_csv(RESULTS / "further_no_effect.csv", index=False)
    print(bounds.round(3).to_string(index=False))
    print(table.round(3).to_string(index=False))
    print(summary.round(3).to_string())
    print(robust.round(3).to_string(index=False))
    print(drop.round(3).to_string(index=False))
    print(roll.iloc[::12].round(3).to_string(index=False))
    print(placebos.round(3).to_string(index=False))
    print(flow.round(3).to_string())


if __name__ == "__main__":
    main()
