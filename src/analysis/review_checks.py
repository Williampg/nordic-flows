"""Checks added on 6 November 2026, after rereading the first draft. Exploratory by the plan's rules.

The planned test on 2008-2014 failed, and a failed test only counts against the main estimate
if it had a fair chance of passing. This module computes that chance: the power of the
one-sided 5% test, with the standard error it actually had, if the true slope were the main
estimate. It also gives the smallest slope that test could detect with 80% power.

    python -m src.analysis.review_checks
"""
from __future__ import annotations

import pandas as pd
from scipy.stats import norm

from src.config import RESULTS

ALPHA, POWER = 0.05, 0.80


def main() -> None:
    """Write the power of the earlier-years test against the main first-5-minute estimate."""
    main_est = pd.read_csv(RESULTS / "intraday_regressions.csv").set_index("spec").loc["First 5 minutes after"]
    oos = pd.read_csv(RESULTS / "out_of_sample.csv").set_index("spec").loc["First 5 minutes"]
    z_alpha, z_power = norm.ppf(1 - ALPHA), norm.ppf(POWER)
    power = norm.cdf(main_est.coef_pct_per_bn / oos.se - z_alpha)
    out = pd.DataFrame([{"main_coef": main_est.coef_pct_per_bn, "main_se": main_est.se, "oos_coef": oos.coef_pct_per_bn,
                         "oos_se": oos.se, "power_at_main": power, "mde_80": (z_alpha + z_power) * oos.se}])
    out.to_csv(RESULTS / "review_power.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
