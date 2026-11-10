"""Does EUR/SEK show the December pattern linked to Swedish premium pension (PPM) flows?

Market notes describe EUR/SEK rising into the PPM payout in early December and then falling.
Exact past payout dates are not available from a free source, so this tests fixed windows:
business days 1 to 6 of the month, then days 7 to 14, with other months as the comparison.

    python -m src.analysis.ppm
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import RAW, RESULTS

START_YEAR, END_YEAR = 2015, 2025
WINDOWS = {"Days 1-6": (0, 6), "Days 7-14": (6, 14)}
PATH_DAYS = range(-5, 21)


def month_return(ret: pd.Series, month_days: pd.DatetimeIndex, lo: int, hi: int) -> float:
    """Sum EUR/SEK returns over a range of business days in one month."""
    return ret.reindex(month_days[lo:hi]).sum()


def main() -> None:
    """Compare December's EUR/SEK windows with other months and save the paths for the chart."""
    px = pd.read_csv(RAW / "daily_fx.csv", parse_dates=["date"], index_col="date").eursek
    ret = np.log(px).diff().dropna() * 100
    ret = ret[(ret.index.year >= START_YEAR) & (ret.index.year <= END_YEAR)]
    by_month = {k: g.index for k, g in ret.groupby([ret.index.year, ret.index.month])}

    rows = []
    for (year, month), days in by_month.items():
        for name, (lo, hi) in WINDOWS.items():
            rows.append({"year": year, "month": month, "window": name, "ret": month_return(ret, days, lo, hi)})
    long = pd.DataFrame(rows)
    long.round(4).to_csv(RESULTS / "ppm_monthly.csv", index=False)

    table = []
    for name in WINDOWS:
        w = long[long.window == name]
        dec, other = w[w.month == 12].ret, w[w.month != 12].ret
        diff = dec.mean() - other.mean()
        se = np.sqrt(dec.var() / len(dec) + other.var() / len(other))
        rank = (w.groupby("month").ret.mean().rank(ascending=False)[12])
        table.append({"window": name, "dec_mean": dec.mean(), "dec_se": dec.std() / np.sqrt(len(dec)), "dec_positive": (dec > 0).mean(),
                      "other_mean": other.mean(), "diff": diff, "t_stat": diff / se, "rank_of_12": int(rank), "years": len(dec)})
    table = pd.DataFrame(table)
    table.round(3).to_csv(RESULTS / "ppm_summary.csv", index=False)
    print(table.round(3).to_string(index=False))

    # Average cumulative path through each month, starting from the prior month's last fixing.
    paths = []
    for month in range(1, 13):
        series = []
        for (year, m), days in by_month.items():
            if m != month:
                continue
            series.append(ret.reindex(days[:20]).fillna(0).cumsum().values)
        width = min(len(s) for s in series)
        mean = np.mean([s[:width] for s in series], axis=0)
        paths += [{"month": month, "business_day": i + 1, "cum_pct": v} for i, v in enumerate(mean)]
    pd.DataFrame(paths).round(4).to_csv(RESULTS / "ppm_paths.csv", index=False)
    by_year = long[long.month == 12].pivot(index="year", columns="window", values="ret").round(3)
    by_year.to_csv(RESULTS / "ppm_by_year.csv")
    print(by_year.to_string())


if __name__ == "__main__":
    main()
