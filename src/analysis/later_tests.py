"""Tests added on 4 November 2026 after a literature check, set out in reference/test_plan.md.

How much flow does a change in the amount imply, and when is the first-5-minute response larger?
All of this is exploratory under the plan's rules.

    python -m src.analysis.later_tests
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from src.config import PROCESSED, RAW, RESULTS

TRADING_DAYS = 21  # business days in a month, to turn a daily amount into a month's flow
VOL_DAYS = 20  # trading days before the release used for volatility and direction


def load() -> pd.DataFrame:
    """One row per release: the change, the first-5-minute move, and conditions known beforehand."""
    events = pd.read_csv(RESULTS / "intraday_events.csv", parse_dates=["announced"])
    panel = pd.read_csv(PROCESSED / "announcements.csv", parse_dates=["announced"])
    events = events.merge(panel[["announced", "fx_purchase_nok_m"]], on="announced", how="left").assign(amount=lambda d: d.fx_purchase_nok_m / 1000)
    fx = pd.read_csv(RAW / "daily_fx.csv", parse_dates=["date"], index_col="date").eurnok.dropna()
    rets = np.log(fx).diff() * 100
    prior = {}
    for day in events.announced:
        past = rets[rets.index < day].iloc[-VOL_DAYS:]
        prior[day] = {"vol": past.abs().mean(), "trend": past.sum()}
    events = events.join(pd.DataFrame(prior).T, on="announced")
    events["year"] = events.announced.dt.year
    events["high_vol"] = (events.vol > events.vol.median()).astype(int)
    events["with_wind"] = (np.sign(events.change_bn) == np.sign(events.trend)).astype(int)
    events["jan_feb"] = events.announced.dt.month.isin([12, 1]).astype(int)  # these releases set the amounts for January and February
    return events


def implied_flow(events: pd.DataFrame) -> pd.DataFrame:
    """How long a change lasts, and the first-5-minute slope per EUR 1bn of expected total flow."""
    a = events.amount.to_numpy()
    rho = float(smf.ols("y ~ x", data=pd.DataFrame({"y": a[1:], "x": a[:-1]})).fit().params["x"])
    change_months = np.flatnonzero(events.change_bn.to_numpy() != 0)
    gaps = np.diff(change_months)
    slope = smf.ols("post_5m ~ change_bn", data=events).fit(cov_type="HC3")
    eurnok = pd.read_csv(RAW / "daily_fx.csv", parse_dates=["date"], index_col="date").eurnok.loc["2015":].mean()
    rows = []
    for label, months in [("One month only", 1.0), ("Median months to the next change", float(np.median(gaps))), ("AR(1) in the amount", 1 / (1 - rho))]:
        eur_bn = TRADING_DAYS * months / eurnok
        rows.append({"assumption": label, "months": months, "rho": rho, "flow_eur_bn_per_nok_bn": eur_bn, "slope_pct_per_nok_bn": slope.params["change_bn"], "pct_per_eur_bn": slope.params["change_bn"] / eur_bn, "eurnok": eurnok})
    return pd.DataFrame(rows)


def interactions(events: pd.DataFrame) -> pd.DataFrame:
    """Whether the slope is larger in each condition, on all releases and without 2022."""
    rows = []
    specs = [("Above-median volatility", "high_vol", "greater"), ("With the prior 20-day move", "with_wind", "greater"), ("January and February amounts", "jan_feb", "less")]
    for sample, data in [("All releases", events), ("No 2022", events[events.year != 2022])]:
        for label, term, side in specs:
            m = smf.ols(f"post_5m ~ change_bn + change_bn:{term} + {term}", data=data).fit(cov_type="HC3")
            key = f"change_bn:{term}"
            t = m.tvalues[key]
            rows.append({"sample": sample, "condition": label, "predicted": "larger" if side == "greater" else "smaller", "slope_otherwise": m.params["change_bn"], "difference": m.params[key], "se": m.bse[key],
                         "one_sided_p": stats.norm.sf(t) if side == "greater" else stats.norm.cdf(t), "changes_in_condition": int(((data[term] == 1) & (data.change_bn != 0)).sum()), "changes_otherwise": int(((data[term] == 0) & (data.change_bn != 0)).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    """Run the later tests and save every table."""
    events = load()
    for name, frame in [("implied_flow", implied_flow(events)), ("interactions", interactions(events))]:
        frame.round(4).to_csv(RESULTS / f"later_{name}.csv", index=False)
        print(f"\n{name.upper()}\n", frame.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
