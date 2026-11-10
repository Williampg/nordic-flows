"""Checks on reading tick files and on the intraday tables."""
import lzma
import struct

import numpy as np
import pandas as pd

from src.analysis.event_study import intraday_by_sample, read_ticks, release_time, release_timing
from src.analysis.further_tests import clark_west


def test_ticks_give_mid_and_spread_in_percent(tmp_path):
    """A known tick decodes to the right time, mid and spread."""
    path = tmp_path / "20260102_08.bi5"
    path.write_bytes(lzma.compress(struct.pack(">3i2f", 1000, 1100100, 1099900, 1.0, 1.0)))
    tick = read_ticks(str(path)).iloc[0]
    assert tick.time == pd.Timestamp("2026-01-02 08:00:01", tz="UTC")
    assert abs(tick.mid - 11.0) < 1e-9
    assert abs(tick.spread_pct - 100 * 0.002 / 11.0) < 1e-9


def test_sample_table_recovers_a_known_slope_and_drops_2022():
    """A made-up slope is recovered, and each sample keeps the right events."""
    dates = pd.date_range("2015-01-31", periods=144, freq="ME")
    change = np.tile([0.5, -0.5, 1.0, -1.0, 0.0, 0.2], 24)
    events = pd.DataFrame({"announced": dates, "change_bn": change, "mid_month_revision": False, "post_5m": 0.2 * change,
                           "post_60m": 0.3 * change, "post_5_to_60m": 0.1 * change})
    table = intraday_by_sample(events).set_index("sample")
    assert abs(table.loc["All events", "post_5m_coef"] - 0.2) < 1e-9
    assert table.loc["No 2022", "n"] == 132
    assert table.loc["Changes under NOK 1bn", "n"] == 96


def test_release_timing_compares_the_windows_either_side_of_the_release():
    """Moves before and after 10:00 are measured from the right points."""
    paths = pd.DataFrame({"announced": pd.Timestamp("2024-01-31"), "minutes": [-5, 0, 5], "pct": [-0.1, 0.0, 0.4], "change_bn": 0.0})
    row = release_timing(paths).set_index("group").loc["All events"]
    assert abs(row.before - 0.1) < 1e-9 and abs(row.after - 0.4) < 1e-9


def test_sample_table_skips_periods_a_partial_download_leaves_empty():
    """A partial download must not crash the table."""
    events = pd.DataFrame({"announced": pd.date_range("2024-01-31", periods=6, freq="ME"), "change_bn": [0.5, -0.5, 1.0, -1.0, 0.0, 0.2],
                           "mid_month_revision": False, "post_5m": 0.1, "post_60m": 0.1, "post_5_to_60m": 0.0})
    assert "2015-2019" not in set(intraday_by_sample(events)["sample"])


def test_clark_west_rewards_a_useful_model_and_not_noise():
    """A forecast with real signal scores well, and pure noise does not, even though both nest no change."""
    rng = np.random.default_rng(5)
    signal = rng.normal(size=400)
    actual = signal + rng.normal(scale=0.5, size=400)
    useful = pd.DataFrame({"actual_change": actual, "forecast_change": signal, "surprise": actual - signal})
    noise = rng.normal(size=400)
    useless = pd.DataFrame({"actual_change": actual, "forecast_change": noise, "surprise": actual - noise})
    assert clark_west(useful)[1] < 0.01
    assert clark_west(useless)[1] > 0.05


def test_release_time_uses_the_press_page_and_defaults_to_ten():
    """A known mid-month release came out at noon Oslo, and a date with no page is assumed to be 10:00."""
    assert release_time(pd.Timestamp("2021-11-18")) == pd.Timestamp("2021-11-18 11:00", tz="UTC")
    assert release_time(pd.Timestamp("2014-06-30")) == pd.Timestamp("2014-06-30 08:00", tz="UTC")
