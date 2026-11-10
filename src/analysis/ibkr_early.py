"""The earlier-years test on IBKR quotes, to see whether its failure depends on the quote source.

Added to the plan on 6 November 2026 before any of these data were downloaded, but after the
Dukascopy result was known, so it is exploratory. Uses the same regression, release times and
one-sided test as `src.analysis.out_of_sample`, on IBKR one-minute mids for every 2008-2014
release that IBKR serves, and compares the moves with Dukascopy's on the releases both cover.

    python -m src.data.download_ibkr_early
    python -m src.analysis.ibkr_early
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.event_study import SEED, fit_row, release_time
from src.analysis.further_tests import studentised_shuffle_p
from src.analysis.ibkr_check import five_minute_move, placebo_time
from src.config import PROCESSED, RAW, RESULTS
from src.data.download_candles import previous_trading_day

IBKR = RAW / "ibkr_early"
FIRST, LAST = "2008-01-01", "2014-12-31"
PAIRS = ["EURNOK", "USDNOK", "EURSEK", "USDSEK"]
MIN_EVENTS = 20


def one_sided(row: dict) -> float:
    """One-sided p-value for a positive slope, from the two-sided HC3 p-value."""
    return row["p"] / 2 if row["coef_pct_per_bn"] > 0 else 1 - row["p"] / 2


def main() -> None:
    """Build each release's moves from IBKR bars, run the planned regression and compare with Dukascopy."""
    if not IBKR.exists():
        print("no IBKR bars for the earlier years; run src.data.download_ibkr_early first")
        return
    a = pd.read_csv(PROCESSED / "announcements.csv", parse_dates=["announced"])
    panel = a[a.announced.between(FIRST, LAST)]
    duka = pd.read_csv(RESULTS / "out_of_sample_events.csv", parse_dates=["announced"]).set_index("announced")
    rows = []
    for ev in panel.itertuples():
        row = {"announced": ev.announced, "change_bn": ev.change / 1000, "dukascopy": duka.post_5m.get(ev.announced, np.nan)}
        for pair in PAIRS:
            path = IBKR / pair / f"{ev.announced:%Y%m%d}_MIDPOINT.csv"
            row[pair] = five_minute_move(path, release_time(ev.announced)) if path.exists() else np.nan
            path = IBKR / pair / f"{previous_trading_day(ev.announced):%Y%m%d}_MIDPOINT.csv"
            row[f"{pair}_placebo"] = five_minute_move(path, placebo_time(ev.announced)) if path.exists() else np.nan
        rows.append(row)
    d = pd.DataFrame(rows)
    d.round(4).to_csv(RESULTS / "ibkr_early_events.csv", index=False)
    rng = np.random.default_rng(SEED)
    table = []
    for pair in PAIRS:
        for kind, y in [("Release", pair), ("Day before", f"{pair}_placebo")]:
            g = d.dropna(subset=[y])
            if len(g) < MIN_EVENTS:
                table.append({"pair": pair, "window": kind, "releases": len(g)})
                continue
            fit = fit_row(f"{pair} {kind}", f"{y} ~ change_bn", g)
            table.append({"pair": pair, "window": kind, "releases": len(g), "changed": int((g.change_bn != 0).sum()),
                          "from": g.announced.min().date(), "to": g.announced.max().date(), "coef": fit["coef_pct_per_bn"],
                          "se": fit["se"], "one_sided_p": one_sided(fit), "studentised_shuffle_p": studentised_shuffle_p(g[y].values, g.change_bn.values, rng)})
    out = pd.DataFrame(table)
    out.round(4).to_csv(RESULTS / "ibkr_early.csv", index=False)
    both = d.dropna(subset=["EURNOK", "dukascopy"])
    shared = {"releases_both": len(both), "correlation": both.EURNOK.corr(both.dukascopy) if len(both) > 2 else np.nan}
    if len(both) >= MIN_EVENTS:
        for source, y in [("ibkr", "EURNOK"), ("dukascopy", "dukascopy")]:
            fit = fit_row(source, f"{y} ~ change_bn", both)
            shared |= {f"{source}_coef": fit["coef_pct_per_bn"], f"{source}_se": fit["se"], f"{source}_one_sided_p": one_sided(fit)}
    pd.DataFrame([shared]).round(4).to_csv(RESULTS / "ibkr_early_shared.csv", index=False)
    print(out.round(3).to_string(index=False))
    print(pd.Series(shared).round(3).to_string())


if __name__ == "__main__":
    main()
