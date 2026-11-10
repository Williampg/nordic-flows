"""Does a second quote source agree? Repeats the first-5-minute test on IBKR bars, with the same clock time a day earlier as a placebo.

A flow in krone should move EUR/NOK and USD/NOK by similar amounts and leave EUR/SEK and USD/SEK
alone. Each IBKR bar is stamped with its opening minute, so its close is the price a minute later.

    python -m src.analysis.ibkr_check
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src.analysis.event_study import RELEASE_TIMES, release_time
from src.config import RAW, RESULTS
from src.data.download_candles import previous_trading_day

IBKR = RAW / "ibkr"
PAIRS = ["EURNOK", "USDNOK", "EURSEK", "USDSEK"]
MIN_EVENTS = 20


def five_minute_move(path, release: pd.Timestamp) -> float:
    """Percent change from the release to five minutes later, from the closes of one-minute bars."""
    bars = pd.read_csv(path)
    bars["date"] = pd.to_datetime(bars.date, utc=True)
    close = pd.Series(bars.close.values, index=bars.date + pd.Timedelta(minutes=1)).sort_index()
    return 100 * np.log(close.asof(release + pd.Timedelta(minutes=5)) / close.asof(release))


def placebo_time(day: pd.Timestamp) -> pd.Timestamp:
    """The release's Oslo clock time on the trading day before, in UTC."""
    prior = previous_trading_day(day) + pd.Timedelta(RELEASE_TIMES.get(day, "10:00") + ":00")
    return prior.tz_localize("Europe/Oslo").tz_convert("UTC")


def quoted_spread_bp(path, release: pd.Timestamp) -> float:
    """Median quoted spread over the first five minutes. In BID_ASK bars the open is the average bid and the close the average ask."""
    bars = pd.read_csv(path)
    bars["date"] = pd.to_datetime(bars.date, utc=True)
    g = bars[(bars.date >= release) & (bars.date < release + pd.Timedelta(minutes=5))]
    return (1e4 * (g.close - g.open) / ((g.close + g.open) / 2)).median() if len(g) else np.nan


def main() -> None:
    """Build a table of moves for each pair and release that has bars on disk, then regress each on the change."""
    events = pd.read_csv(RESULTS / "intraday_events.csv", parse_dates=["announced"])
    rows = []
    for ev in events.itertuples():
        release = release_time(ev.announced)
        row = {"announced": ev.announced, "change_bn": ev.change_bn, "dukascopy": ev.post_5m, "dukascopy_spread_bp": ev.spread_5m * 100}
        for pair in PAIRS:
            path = IBKR / pair / f"{ev.announced:%Y%m%d}_MIDPOINT.csv"
            if path.exists():
                row[pair] = five_minute_move(path, release)
            path = IBKR / pair / f"{previous_trading_day(ev.announced):%Y%m%d}_MIDPOINT.csv"
            if path.exists():
                row[f"{pair}_placebo"] = five_minute_move(path, placebo_time(ev.announced))
        path = IBKR / "EURNOK" / f"{ev.announced:%Y%m%d}_BID_ASK.csv"
        if path.exists():
            row["ibkr_spread_bp"] = quoted_spread_bp(path, release)
        rows.append(row)
    d = pd.DataFrame(rows)
    d.round(4).to_csv(RESULTS / "ibkr_events.csv", index=False)
    table = []
    for pair in PAIRS:
        g = d.dropna(subset=[pair]) if pair in d else d.iloc[0:0]
        if len(g) < MIN_EVENTS:
            table.append({"pair": pair, "events": len(g)})
            continue
        m = smf.ols(f"{pair} ~ change_bn", g).fit(cov_type="HC3")
        placebo = smf.ols(f"{pair}_placebo ~ change_bn", d.dropna(subset=[f"{pair}_placebo"])).fit(cov_type="HC3")
        table.append({"pair": pair, "events": len(g), "coef": m.params["change_bn"], "se": m.bse["change_bn"], "p": m.pvalues["change_bn"],
                      "placebo_events": int(placebo.nobs), "placebo_coef": placebo.params["change_bn"], "placebo_se": placebo.bse["change_bn"],
                      "dukascopy_same_events": smf.ols("dukascopy ~ change_bn", g).fit().params["change_bn"], "correlation_with_dukascopy": g[pair].corr(g.dukascopy),
                      "ibkr_median_spread_bp": g.ibkr_spread_bp.median() if "ibkr_spread_bp" in g else np.nan, "dukascopy_median_spread_bp": g.dukascopy_spread_bp.median()})
    pd.DataFrame(table).round(4).to_csv(RESULTS / "ibkr_check.csv", index=False)
    print(pd.DataFrame(table).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
