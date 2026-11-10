"""How hard is the monthly amount to forecast? Measures the 'same as last month' baseline.

Any budget-based model has to beat this to be worth having.
"""
from __future__ import annotations

import pandas as pd

from src.config import PROCESSED, RESULTS

START = "2015-01-01"


def by_calendar_month(panel: pd.DataFrame) -> pd.DataFrame:
    """How often and by how much the amount changes in each calendar month, ignoring mid-month changes."""
    grouped = panel[~panel.mid_month_revision].groupby("calendar_month")["change"]
    return pd.DataFrame({
        "n": grouped.count(),
        "share_changed": grouped.apply(lambda c: (c != 0).mean()),
        "mean_abs_change": grouped.apply(lambda c: c.abs().mean()),
    })


def main() -> None:
    """Save the seasonal table and print how well 'no change' does as a forecast."""
    panel = pd.read_csv(PROCESSED / "announcements.csv", parse_dates=["announced"])
    panel = panel[panel.announced >= START]
    table = by_calendar_month(panel)
    table.round(2).to_csv(RESULTS / "baseline_by_month.csv")
    print(table.round(2).to_string())
    print("overall share unchanged", round((panel.change == 0).mean(), 3),
          "| naive mean absolute error NOK m/day", round(panel.change.abs().mean(), 1))


if __name__ == "__main__":
    main()
