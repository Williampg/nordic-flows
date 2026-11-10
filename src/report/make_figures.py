"""Draw the report's charts from results/ and the processed data."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import PROCESSED, REPORT, RESULTS
from src.report import style
from src.report.style import BAND, INK, LIGHT, MUTED, NAVY, ORANGE, line_kw, zero

FIG = REPORT / "figures"
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
GROUPS = ["Raised", "Cut", "Unchanged"]


def save(fig, name: str) -> None:
    """Tidy the layout, save the chart as a PDF in report/figures/ and free its memory."""
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def release_line(ax) -> None:
    """A thin dashed line at the release."""
    ax.axvline(0, color=INK, lw=0.5, ls="--", zorder=1)


def amount_history() -> None:
    """Step line of the announced daily amount since 2015."""
    a = pd.read_csv(PROCESSED / "announcements.csv", parse_dates=["announced"])
    a = a[a.announced >= "2015-01-01"]
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    ax.step(a.announced, a.fx_purchase_nok_m / 1000, where="post", color=NAVY)
    zero(ax)
    ax.set_ylabel("Daily FX purchase (NOK bn)")
    ax.text(pd.Timestamp("2015-03-01"), a.fx_purchase_nok_m.max() / 1000 * 0.88, "Above zero: buying FX, selling NOK", fontsize=8, color=MUTED)
    ax.text(pd.Timestamp("2015-03-01"), a.fx_purchase_nok_m.min() / 1000 * 0.9, "Below zero: selling FX, buying NOK", fontsize=8, color=MUTED)
    save(fig, "amount_history")


def scatter() -> None:
    """Same-day EUR/NOK move against each change, with fits with and without 2022."""
    p = pd.read_csv(RESULTS / "event_panel.csv")
    changed = p[p.change != 0]
    fig, ax = plt.subplots(figsize=(6.3, 3.2))
    rest, y22 = changed[changed.year != 2022], changed[changed.year == 2022]
    ax.scatter(rest.change_bn, rest.eurnok_0, s=14, color=NAVY, marker="o", lw=0, label="All other years", zorder=3)
    ax.scatter(y22.change_bn, y22.eurnok_0, s=18, facecolor="white", edgecolor=ORANGE, marker="s", lw=0.9, label="2022", zorder=3)
    xs = np.array([changed.change_bn.min(), changed.change_bn.max()])
    for data, ls, text in [(p, "-", "Fit, all years"), (p[p.year != 2022], "--", "Fit without 2022")]:
        slope, intercept = np.polyfit(data.change_bn, data.eurnok_0, 1)
        ax.plot(xs, intercept + slope * xs, color=INK, lw=0.8, ls=ls)
        ax.text(xs[1] * 1.01, intercept + slope * xs[1], text, fontsize=7.5, va="center", color=MUTED)
    zero(ax)
    zero(ax, "x")
    ax.set_xlim(xs[0] - 0.1, xs[1] * 1.32)
    ax.set_xlabel("Change in announced daily FX purchase (NOK bn)")
    ax.set_ylabel("EUR/NOK on the day (%)")
    ax.legend(loc="upper left")
    save(fig, "scatter")


def leave_one_out() -> None:
    """Day-0 estimate and interval with each year removed, highlighting 2022."""
    d = pd.read_csv(RESULTS / "leave_one_year_out.csv")
    y = np.arange(len(d))[::-1]
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    for yi, row in zip(y, d.itertuples()):
        hit = row.dropped == 2022
        ax.errorbar(row.coef_pct_per_bn, yi, xerr=1.96 * row.se, fmt="s" if hit else "o", color=ORANGE if hit else NAVY,
                    mfc="white" if hit else NAVY, ms=4, elinewidth=0.8, capthick=0.8)
    zero(ax, "x")
    ax.set_yticks(y, [f"Without {v}" for v in d.dropped])
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_xlabel("Day 0 effect (% per NOK 1bn), with 95% interval")
    save(fig, "leave_one_out")


def event_paths() -> None:
    """Average EUR/NOK path over trading days around the release, by direction of change."""
    d = pd.read_csv(RESULTS / "event_time_paths.csv")
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    for i, name in enumerate(GROUPS):
        g = d[d.group == name]
        ax.plot(g.offset, g.cum_pct, **line_kw(i), label=f"{name} ({g.n.iloc[0]})")
    release_line(ax)
    zero(ax)
    ax.set_xlabel("Trading days from the release")
    ax.set_ylabel("Cumulative EUR/NOK (%)")
    ax.legend(loc="best", title="Announced amount (events)", title_fontsize=8)
    save(fig, "event_paths")


def intraday_paths() -> None:
    """Average EUR/NOK path over minutes around the release, by direction of change."""
    d = pd.read_csv(RESULTS / "intraday_paths.csv")
    d["group"] = np.select([d.change_bn > 0, d.change_bn < 0], ["Raised", "Cut"], "Unchanged")
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    for i, name in enumerate(GROUPS):
        g = d[d.group == name].groupby("minutes").pct
        ax.plot(g.mean().index, g.mean().values, **line_kw(i, ms=3), label=f"{name} ({d[d.group == name].announced.nunique()})")
    release_line(ax)
    zero(ax)
    ax.set_xlabel("Minutes from the 10:00 Oslo release")
    ax.set_ylabel("EUR/NOK from release (%)")
    ax.legend(loc="best", title="Announced amount (events)", title_fontsize=8)
    save(fig, "intraday_paths")


def intraday_response() -> None:
    """The estimate at each minute for all events, without 2022 and since 2023."""
    d = pd.read_csv(RESULTS / "intraday_response.csv")
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    full = d[d["sample"] == "All events"]
    ax.fill_between(full.minutes, full.coef_pct_per_bn - 1.96 * full.se, full.coef_pct_per_bn + 1.96 * full.se, color=BAND, lw=0,
                    label="95% interval, all events")
    for i, name in enumerate(["All events", "No 2022", "Since 2023"]):
        g = d[d["sample"] == name]
        ax.plot(g.minutes, g.coef_pct_per_bn, **line_kw(i, ms=3), label=name)
    release_line(ax)
    zero(ax)
    ax.set_xlabel("Minutes from the 10:00 Oslo release")
    ax.set_ylabel("Estimate (% per NOK 1bn)")
    ax.legend(loc="upper left")
    save(fig, "intraday_response")


def placebo_windows() -> None:
    """The same regression on every five-minute window, so the release window can be compared with the rest."""
    d = pd.read_csv(RESULTS / "further_by_window.csv")
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    colours = [ORANGE if start == 0 else NAVY if placebo else LIGHT for start, placebo in zip(d.start, d.is_placebo)]
    ax.bar(d.start + 2.5, d.coef, width=3.6, color=colours, lw=0)
    ax.errorbar(d.start + 2.5, d.coef, yerr=1.96 * d.se, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5, capthick=0.6)
    zero(ax)
    release_line(ax)
    ax.set_xlabel("Minutes from the release (start of each five-minute window)")
    ax.set_ylabel("Estimate (% per NOK 1bn)")
    ax.text(8, d.coef.max() * 0.93, "Release window", fontsize=8, color=MUTED)
    save(fig, "placebo_windows")


def seasonal() -> None:
    """Bars showing how often the amount changes in each calendar month."""
    b = pd.read_csv(RESULTS / "baseline_by_month.csv")
    fig, ax = plt.subplots(figsize=(6.3, 2.3))
    ax.bar(b.calendar_month, b.share_changed * 100, width=0.6, color=NAVY, lw=0)
    ax.set_xticks(b.calendar_month, MONTHS)
    ax.set_ylabel("Years amount changed (%)")
    ax.set_ylim(0, 100)
    save(fig, "baseline")


def forecast() -> None:
    """Announced amounts against the walk-forward forecasts."""
    f = pd.read_csv(RESULTS / "forecasts.csv", parse_dates=["announced"])
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    ax.step(f.announced, f.actual_level / 1000, where="post", color=NAVY, label="Announced")
    ax.plot(f.announced, f.forecast_level / 1000, "o", color=ORANGE, mfc="white", mew=0.7, ms=2.8, label="Walk-forward forecast")
    zero(ax)
    ax.set_ylabel("Daily FX purchase (NOK bn)")
    ax.legend(loc="upper left")
    save(fig, "forecast")


def ppm() -> None:
    """Average EUR/SEK path through December against the other eleven months."""
    d = pd.read_csv(RESULTS / "ppm_paths.csv")
    fig, ax = plt.subplots(figsize=(6.3, 2.7))
    for month, g in d.groupby("month"):
        if month != 12:
            ax.plot(g.business_day, g.cum_pct, color=LIGHT, lw=0.8, zorder=1)
    g = d[d.month == 12]
    ax.plot(g.business_day, g.cum_pct, color=NAVY, lw=1.6, zorder=3)
    ax.text(g.business_day.iloc[-1] + 0.2, g.cum_pct.iloc[-1], "December", color=INK, fontsize=8, va="center")
    ax.text(20.2, d[(d.month != 12) & (d.business_day == 20)].cum_pct.max(), "Other months", color=MUTED, fontsize=8, va="center")
    zero(ax)
    ax.set_xlim(1, 23.2)
    ax.set_xticks(range(1, 21, 2))
    ax.set_xlabel("Business day of the month")
    ax.set_ylabel("Cumulative EUR/SEK (%)")
    save(fig, "ppm")


def main() -> None:
    """Delete old figures and draw every figure."""
    FIG.mkdir(parents=True, exist_ok=True)
    style.apply()
    for old in FIG.glob("*.pdf"):
        old.unlink()
    for draw in (amount_history, scatter, leave_one_out, event_paths, intraday_paths, intraday_response, placebo_windows, seasonal, forecast, ppm):
        draw()


if __name__ == "__main__":
    main()
