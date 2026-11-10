"""The first-5-minute test on releases from 2008 to 2014, none of which were used to develop it.

The plan fixed this test before any data for these years was read. The release time is assumed
to be 10:00 Oslo unless a press page says otherwise. It uses one-minute bid candles, since
Dukascopy throttles tick files too heavily for these years.

    python -m src.data.download_candles --start 2008-01-01 --end 2014-12-31
    python -m src.analysis.out_of_sample
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.event_study import SEED, fit_row
from src.analysis.further_tests import candle_return, studentised_shuffle_p
from src.config import PROCESSED, RESULTS
from src.data.download_candles import CANDLES, previous_trading_day

FIRST, LAST = "2008-01-01", "2014-12-31"
MIN_EVENTS = 20


def main() -> None:
    """Build the moves for the earlier years and run the planned regressions."""
    a = pd.read_csv(PROCESSED / "announcements.csv", parse_dates=["announced"])
    panel = a[a.announced.between(FIRST, LAST)]
    rows = []
    for ev in panel.itertuples():
        before = previous_trading_day(ev.announced)
        files = {"post_5m": (CANDLES / "EURNOK" / f"{ev.announced:%Y%m%d}.bi5", ev.announced), "sek_day": (CANDLES / "EURSEK" / f"{ev.announced:%Y%m%d}.bi5", ev.announced),
                 "nok_before": (CANDLES / "EURNOK" / f"{before:%Y%m%d}.bi5", before)}
        rows.append({"announced": ev.announced, "change_bn": ev.change / 1000, **{k: candle_return(f, day) if f.exists() else np.nan for k, (f, day) in files.items()}})
    d = pd.DataFrame(rows)
    d.round(4).to_csv(RESULTS / "out_of_sample_events.csv", index=False)
    events = d.dropna(subset=["post_5m"])
    print("releases", len(panel), "with candles", len(events))
    if len(events) < MIN_EVENTS:
        print("too few releases with candles")
        return
    rng = np.random.default_rng(SEED)
    table = []
    for name, y in [("First 5 minutes", "post_5m"), ("EUR/NOK at 10:00 the day before", "nok_before"), ("EUR/SEK at the release on the day", "sek_day")]:
        g = d.dropna(subset=[y])
        row = fit_row(name, f"{y} ~ change_bn", g)
        row["one_sided_p"] = row["p"] / 2 if row["coef_pct_per_bn"] > 0 else 1 - row["p"] / 2
        row["changed"] = int((g.change_bn != 0).sum())
        row["studentised_shuffle_p"] = studentised_shuffle_p(g[y].values, g.change_bn.values, rng)
        table.append(row)
    out = pd.DataFrame(table)
    out["from"], out["to"] = events.announced.min().date(), events.announced.max().date()
    out.round(4).to_csv(RESULTS / "out_of_sample.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
