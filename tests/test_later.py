"""Checks on the later tests."""
import numpy as np
import pandas as pd

from src.analysis.later_tests import interactions


def test_interaction_recovers_a_larger_slope_in_the_condition():
    rng = np.random.default_rng(1)
    n = 400
    d = pd.DataFrame({"change_bn": rng.normal(size=n), "high_vol": rng.integers(0, 2, n), "with_wind": rng.integers(0, 2, n), "jan_feb": rng.integers(0, 2, n), "year": 2020})
    d["post_5m"] = 0.1 * d.change_bn + 0.2 * d.change_bn * d.high_vol + rng.normal(scale=0.01, size=n)
    row = interactions(d).query("sample == 'All releases' and condition == 'Above-median volatility'").iloc[0]
    assert abs(row.difference - 0.2) < 0.01
    assert row.one_sided_p < 0.01
