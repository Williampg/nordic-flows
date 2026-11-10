"""Can public information predict Norges Bank's next amount, and does the market react to the surprise?

A walk-forward regression uses only what was known before each release: the current amount,
the seasonal pattern, last month's change and recent Brent moves. It is judged against the
naive forecast of no change. Its error is then used as a surprise measure for EUR/NOK.

    python -m src.analysis.forecast
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from src.analysis.event_study import build_panel, fit_row
from src.config import PROCESSED, RAW, REFERENCE, RESULTS

FEATURES = ["level_prev", "prev_change", "brent_3m", "is_jan", "is_feb"]
TRAIN_START = "2008-01-01"
TEST_START = "2015-01-01"
MIN_TRAIN = 60
BRENT_LOOKBACK_DAYS = 91


def build_features() -> pd.DataFrame:
    """Build the forecast inputs for each release, using only information from before it."""
    a = pd.read_csv(PROCESSED / "announcements.csv", parse_dates=["announced"])
    a = a[~a.mid_month_revision].copy().sort_values("announced").reset_index(drop=True)
    a["level_prev"] = a.fx_purchase_nok_m.shift(1)
    a["prev_change"] = a.change.shift(1).fillna(0)
    a["is_jan"] = (a.calendar_month == 1).astype(int)
    a["is_feb"] = (a.calendar_month == 2).astype(int)
    brent = pd.read_csv(RAW / "brent.csv", parse_dates=["date"], index_col="date").brent.sort_index()
    # Only prices from before the release date are used.
    before = a.announced - pd.Timedelta(days=1)
    now = brent.reindex(before, method="ffill").values
    then = brent.reindex(before - pd.Timedelta(days=BRENT_LOOKBACK_DAYS), method="ffill").values
    a["brent_3m"] = np.log(now / then) * 100
    return a


def walk_forward(a: pd.DataFrame, features: list[str] = FEATURES) -> pd.DataFrame:
    """Refit on earlier data at each release, predict the change, and record the forecast and its error."""
    usable = a[a.announced >= TRAIN_START].dropna(subset=features + ["change"]).reset_index(drop=True)
    rows = []
    for i, row in usable.iterrows():
        if row.announced < pd.Timestamp(TEST_START) or i < MIN_TRAIN:
            continue
        train = usable.iloc[:i]
        fit = sm.OLS(train.change, sm.add_constant(train[features])).fit()
        x = pd.DataFrame([[1.0] + [row[f] for f in features]], columns=["const"] + features)
        rows.append({"announced": row.announced, "month": row.month, "actual_change": row.change,
                     "forecast_change": float(fit.predict(x).iloc[0]), "level_prev": row.level_prev,
                     "actual_level": row.fx_purchase_nok_m})
    out = pd.DataFrame(rows)
    out["forecast_level"] = out.level_prev + out.forecast_change
    out["surprise"] = out.actual_change - out.forecast_change
    return out


def compare(f: pd.DataFrame) -> pd.DataFrame:
    """Compare the model's error with a forecast of no change, overall and by season."""
    rows = []
    for label, g in [("All months", f), ("January and February", f[f.month.str[5:7].isin(["01", "02"])]),
                     ("Other months", f[~f.month.str[5:7].isin(["01", "02"])]), ("Since 2023", f[f.announced >= "2023-01-01"])]:
        naive, model = g.actual_change.abs(), g.surprise.abs()
        diff = naive - model
        rows.append({"sample": label, "n": len(g), "naive_mae": naive.mean(), "model_mae": model.mean(),
                     "gain": diff.mean(), "t_stat": diff.mean() / (diff.std() / np.sqrt(len(diff)))})
    return pd.DataFrame(rows)


def next_forecast(a: pd.DataFrame) -> dict:
    """Forecast for the release after the last one in the data, using all data to date."""
    usable = a[a.announced >= TRAIN_START].dropna(subset=FEATURES + ["change"])
    fit = sm.OLS(usable.change, sm.add_constant(usable[FEATURES])).fit()
    last = a.iloc[-1]
    brent = pd.read_csv(RAW / "brent.csv", parse_dates=["date"], index_col="date").brent.sort_index()
    now = brent.iloc[-1]
    then = brent.reindex([brent.index[-1] - pd.Timedelta(days=BRENT_LOOKBACK_DAYS)], method="ffill").iloc[0]
    next_month = (pd.Period(last.month) + 1).strftime("%Y-%m")
    is_jan, is_feb = int(next_month.endswith("-01")), int(next_month.endswith("-02"))
    x = pd.DataFrame([[1.0, last.fx_purchase_nok_m, last.change, np.log(now / then) * 100, is_jan, is_feb]], columns=["const"] + FEATURES)
    change = float(fit.predict(x).iloc[0])
    return {"for_month": next_month, "forecast_change": change, "forecast_level": last.fx_purchase_nok_m + change,
            "coefficients": fit.params.round(3).to_dict()}


def log_forecast(fc: dict) -> None:
    """Add the next month's forecast to the log once, so it is on record before the release."""
    path = REFERENCE / "forecast_log.csv"
    log = pd.read_csv(path)
    already = ((log.for_month == fc["for_month"]) & (log.model == "walk_forward_regression")).any()
    if not already:
        new = {"logged_at_utc": pd.Timestamp.now("UTC").strftime("%Y-%m-%d"), "release_expected": "", "for_month": fc["for_month"],
               "model": "walk_forward_regression", "forecast_fx_purchase_nok_m": round(fc["forecast_level"]),
               "note": "Automatic. Uses level, seasonality and Brent only, not budget documents.", "actual": ""}
        pd.concat([log, pd.DataFrame([new])], ignore_index=True).to_csv(path, index=False)


def main() -> None:
    """Score the forecast, split market moves into surprise and predictable parts, and log the next forecast."""
    a = build_features()
    f = walk_forward(a)
    f.round(2).to_csv(RESULTS / "forecasts.csv", index=False)
    table = compare(f)
    table.round(2).to_csv(RESULTS / "forecast_comparison.csv", index=False)
    print(table.round(2).to_string(index=False), "\n")

    panel = build_panel()
    merged = panel.merge(f[["announced", "forecast_change", "surprise"]], on="announced")
    merged["surprise_bn"] = merged.surprise / 1000
    merged["expected_bn"] = merged.forecast_change / 1000
    rows = [fit_row("Surprise, all", "eurnok_0 ~ surprise_bn + expected_bn", merged, "surprise_bn"),
            fit_row("Predictable part, all", "eurnok_0 ~ surprise_bn + expected_bn", merged, "expected_bn"),
            fit_row("Surprise, no 2022", "eurnok_0 ~ surprise_bn + expected_bn", merged[merged.year != 2022], "surprise_bn"),
            fit_row("Predictable part, no 2022", "eurnok_0 ~ surprise_bn + expected_bn", merged[merged.year != 2022], "expected_bn"),
            fit_row("Surprise, since 2023", "eurnok_0 ~ surprise_bn + expected_bn", merged[merged.year >= 2023], "surprise_bn"),
            fit_row("Predictable part, since 2023", "eurnok_0 ~ surprise_bn + expected_bn", merged[merged.year >= 2023], "expected_bn")]
    reaction = pd.DataFrame(rows)
    reaction.round(4).to_csv(RESULTS / "surprise_reaction.csv", index=False)

    events = pd.read_csv(RESULTS / "intraday_events.csv", parse_dates=["announced"])
    early = merged.merge(events[["announced", "post_5m"]], on="announced")
    formula = "post_5m ~ surprise_bn + expected_bn"
    quick = pd.DataFrame([fit_row("Surprise, all", formula, early, "surprise_bn"),
                          fit_row("Predictable part, all", formula, early, "expected_bn"),
                          fit_row("Surprise, no 2022", formula, early[early.year != 2022], "surprise_bn"),
                          fit_row("Predictable part, no 2022", formula, early[early.year != 2022], "expected_bn")])
    quick.round(4).to_csv(RESULTS / "surprise_intraday.csv", index=False)
    print(quick.round(3).to_string(index=False))
    print(reaction.round(3).to_string(index=False), "\n")

    fc = next_forecast(a)
    print("next forecast", fc)
    pd.Series({k: v for k, v in fc.items() if k != "coefficients"}).to_csv(RESULTS / "next_forecast.csv", header=["value"])
    pd.Series(fc["coefficients"]).to_csv(RESULTS / "forecast_coefficients.csv", header=["coefficient"])
    log_forecast(fc)


if __name__ == "__main__":
    main()
