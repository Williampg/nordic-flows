"""Checks on the announcement panel, the tick file addresses and the PPM windows."""
import pandas as pd

from src.data.announcements import build_panel
from src.data.download_ticks import decodes, hour_url

RAW = pd.DataFrame({
    "TIME_PERIOD": ["2026-07-31", "2026-08-31", "2026-08-10"],
    "VALID_FROM": ["2026-08-03", "2026-09-01", "2026-08-11"],
    "TRANSACTION_MONTH": ["2026-08", "2026-09", "2026-08"],
    "TRANSACTION_TYPE": ["S", "B", "S"],
    "OBS_VALUE": [350, 300, 200],
})


def test_sales_are_negative_and_rows_sorted_by_date():
    """Sales must be negative amounts, with rows in date order."""
    panel = build_panel(RAW)
    assert panel.fx_purchase_nok_m.tolist() == [-350, -200, 300]


def test_change_is_against_the_previous_announcement():
    """Each change is measured against the announcement before it."""
    assert build_panel(RAW).change.tolist()[1:] == [150, 500]


def test_second_announcement_in_a_month_is_flagged():
    """A second announcement for the same month counts as a mid-month change."""
    assert build_panel(RAW).mid_month_revision.tolist() == [False, True, False]


def test_dukascopy_month_is_zero_indexed():
    """October must appear as month 09 in the file address."""
    url = hour_url("EURNOK", pd.Timestamp("2026-10-30 08:00"))
    assert url.endswith("EURNOK/2026/09/30/08h_ticks.bi5")


def test_an_html_error_page_does_not_count_as_a_tick_file():
    """An error page must not be saved as data."""
    assert not decodes(b"<html>503</html>")


def test_month_window_sums_only_the_days_inside_it():
    """A window's return uses only the business days inside it."""
    from src.analysis.ppm import month_return
    days = pd.bdate_range("2025-12-01", periods=10)
    ret = pd.Series(range(1, 11), index=days, dtype=float)
    assert month_return(ret, days, 0, 3) == 6
