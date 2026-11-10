"""Write each report table as LaTeX rows from results/, so no number is retyped by hand."""
from __future__ import annotations

import pandas as pd

from src.config import REPORT, RESULTS

TAB = REPORT / "tables"
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def write_rows(name: str, rows: list[str]) -> None:
    """Save table rows as a .tex file in report/tables/."""
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"{name}.tex").write_text("\n".join(rows) + "\n")


def p_text(p: float) -> str:
    """Format a p-value, showing small ones as <0.01."""
    return "$<$0.01" if p < 0.01 else f"{p:.2f}"


def tex(text: str) -> str:
    """Escape the characters in plain table text that LaTeX treats as commands."""
    return str(text).replace("%", "\\%").replace("&", "\\&").replace("_", "\\_")


def estimate(coef: float, se: float) -> str:
    """Format a coefficient with its standard error in brackets, avoiding '-0.00'."""
    return f"{coef if abs(coef) >= 0.005 else 0.0:.2f} ({se:.2f})"


def regression_rows(frame: pd.DataFrame) -> list[str]:
    """Turn a table of regressions into LaTeX rows."""
    return [f"{r.spec.replace('2015-2026', '2015--2026')} & {r.coef_pct_per_bn:.3f} & {r.se:.3f} & {p_text(r.p)} & {r.n:.0f} & {r.r2:.3f} \\\\"
            for r in frame.itertuples()]


def main() -> None:
    """Turn each results CSV into LaTeX rows, and save the tick-dependent numbers the text quotes as macros."""
    write_rows("daily", regression_rows(pd.read_csv(RESULTS / "daily_regressions.csv")))
    g = pd.read_csv(RESULTS / "day0_by_direction.csv")
    write_rows("direction", [
        f"{r.group.replace('+', ' or more')} & {r.n:.0f} & {r.mean_day0_pct:.3f} & {r.se:.3f} \\\\" for r in g.itertuples()])
    intra = pd.read_csv(RESULTS / "intraday_regressions.csv")
    write_rows("intraday", regression_rows(intra))
    samples = pd.read_csv(RESULTS / "intraday_by_sample.csv")
    write_rows("intraday_samples", [
        f"{r.sample.replace('2015-2019', '2015--2019').replace('2020-2022', '2020--2022')} & {r.n:.0f} & {r.changed:.0f} & "
        f"{estimate(r.post_5m_coef, r.post_5m_se)} & {p_text(r.post_5m_p)} & {estimate(r.post_60m_coef, r.post_60m_se)} & {p_text(r.post_60m_p)} & "
        f"{estimate(r.post_5_to_60m_coef, r.post_5_to_60m_se)} & {p_text(r.post_5_to_60m_p)} \\\\" for r in samples.itertuples()])
    fc = pd.read_csv(RESULTS / "forecast_comparison.csv")
    write_rows("forecast", [
        f"{r.sample} & {r.n:.0f} & {r.naive_mae:.0f} & {r.model_mae:.0f} & {r.gain:.0f} & {r.t_stat:.2f} \\\\" for r in fc.itertuples()])
    write_rows("surprise", regression_rows(pd.read_csv(RESULTS / "surprise_reaction.csv")))
    ppm = pd.read_csv(RESULTS / "ppm_summary.csv")
    write_rows("ppm", [
        f"{r.window.replace('-', '--')} & {r.dec_mean:.2f} & {r.dec_se:.2f} & {r.dec_positive * 100:.0f}\\% & {r.other_mean:.2f} & {r.diff:.2f} & {r.t_stat:.2f} \\\\"
        for r in ppm.itertuples()])

    spreads = pd.read_csv(RESULTS / "further_spreads.csv")
    write_rows("spreads", [f"{r.window} & {r.median_spread_bp:.2f} \\\\" for r in spreads.itertuples()])
    earlier = pd.read_csv(RESULTS / "out_of_sample.csv")
    write_rows("out_of_sample", [f"{r.spec} & {r.n:.0f} & {r.coef_pct_per_bn:.3f} & {r.se:.3f} & {r.one_sided_p:.2f} & {r.studentised_shuffle_p:.2f} \\\\" for r in earlier.itertuples()])
    verdict = pd.read_csv(RESULTS / "further_verdict.csv")
    write_rows("verdict", [f"{tex(r.rule)} & {tex(r.value)} & {'Pass' if r.passed else 'Fail'} \\\\" for r in verdict.itertuples()])
    models = pd.read_csv(RESULTS / "further_forecast_models.csv")
    write_rows("forecast_models", [
        f"{r.model} & {r.sample} & {r.n:.0f} & {r.no_change_mse / 1000:.0f} & {r.model_mse / 1000:.0f} & {r.no_change_mae:.0f} & {r.model_mae:.0f} & {r.mae_t_hac:.2f} & {r.cw_t:.2f} & {r.cw_p:.2f} \\\\"
        for r in models.itertuples()])
    bounds = pd.read_csv(RESULTS / "further_no_effect.csv")
    write_rows("no_effect", [
        f"{tex(r.claim)} & {r.sample.replace('2015-2025', '2015--2025')} & {r.estimate:.2f} & [{r.low90:.2f}, {r.high90:.2f}] & {r.bound:.2f} & {r.verdict} \\\\" for r in bounds.itertuples()])
    size = pd.read_csv(RESULTS / "exploratory_size.csv")
    write_rows("size", [
        f"{r.bucket} & {r.n:.0f} & " + (f"{r.signed_bp:.1f} & {r.se:.1f} & {r.hit_rate * 100:.0f}\\%" if r.bucket != "Unchanged" else " & & ") + f" & {r.spread_bp:.1f} \\\\" for r in size.itertuples()])
    speed = pd.read_csv(RESULTS / "exploratory_speed.csv").pivot(index="seconds", columns="sample", values=["slope_bp_per_bn", "se"])
    write_rows("speed", [
        f"{sec:.0f} & " + " & ".join(f"{speed.loc[sec, ('slope_bp_per_bn', k)]:.1f} ({speed.loc[sec, ('se', k)]:.1f})" for k in ("All releases", "No 2022", "Since 2023")) + " \\\\" for sec in speed.index])
    late = pd.read_csv(RESULTS / "exploratory_late_entry.csv")
    write_rows("late_entry", [
        f"{r.sample} & {r.delay_seconds:.0f} & {r.n:.0f} & {r.mean_bp:.1f} & {r.se:.1f} & {r.median_bp:.1f} & {r.win_rate * 100:.0f}\\% \\\\" for r in late.itertuples()])
    window = pd.read_csv(RESULTS / "exploratory_windows.csv")
    write_rows("windows", [
        f"{r.window} & {r.sample} & {r.slope_bp_per_bn:.1f} & {r.se:.1f} & {r.t:.1f} & {r.r2:.2f} \\\\"
        for r in window[window["sample"].isin(["All releases", "No 2022", "Since 2023"])].itertuples()])
    check = pd.read_csv(RESULTS / "ibkr_check.csv")
    ibkr_rows = [f"{r.pair[:3]}/{r.pair[3:]} & {r.events:.0f} & {round(r.coef, 3) + 0:.3f} & {r.se:.3f} & {p_text(r.p)} & {round(r.placebo_coef, 3) + 0:.3f} & {r.placebo_se:.3f} \\\\" for r in check.itertuples() if pd.notna(r.coef)] if "coef" in check else []
    write_rows("ibkr", ibkr_rows or ["\\multicolumn{7}{l}{Too few releases downloaded when this report was built.} \\\\"])

    events = pd.read_csv(RESULTS / "intraday_events.csv", parse_dates=["announced"])
    get = intra.set_index("spec")
    macros = {
        "intraN": f"{len(events)}", "intraChanged": f"{int((events.change_bn != 0).sum())}",
        "intraFrom": events.announced.min().strftime("%B %Y"), "intraTo": events.announced.max().strftime("%B %Y"),
        "intraFive": f"{get.loc['First 5 minutes after', 'coef_pct_per_bn']:.2f}",
        "intraSixty": f"{get.loc['First 60 minutes after', 'coef_pct_per_bn']:.2f}",
    }
    if "coef" in check:
        c = check.set_index("pair")
        macros |= {"ibkrN": f"{c.loc['EURNOK', 'events']:.0f}", "ibkrNok": f"{c.loc['EURNOK', 'coef']:.2f}", "ibkrUsdNok": f"{c.loc['USDNOK', 'coef']:.2f}",
                   "ibkrPlaceboMax": f"{c.placebo_coef.abs().max():.2f}", "ibkrDuka": f"{c.loc['EURNOK', 'dukascopy_same_events']:.2f}",
                   "ibkrSek": f"{round(c.loc['EURSEK', 'coef'], 2) + 0:.2f}", "ibkrUsdSek": f"{round(c.loc['USDSEK', 'coef'], 2) + 0:.2f}", "ibkrCorr": f"{c.loc['EURNOK', 'correlation_with_dukascopy']:.2f}",
                   "ibkrSpread": f"{c.loc['EURNOK', 'ibkr_median_spread_bp']:.1f}", "dukaSpread": f"{c.loc['EURNOK', 'dukascopy_median_spread_bp']:.1f}"}
    flow = pd.read_csv(RESULTS / "later_implied_flow.csv")
    write_rows("implied_flow", [f"{r.assumption} & {r.months:.1f} & {r.flow_eur_bn_per_nok_bn:.1f} & {r.pct_per_eur_bn:.3f} \\\\" for r in flow.itertuples()])
    cond = pd.read_csv(RESULTS / "later_interactions.csv")
    write_rows("interactions", [f"{r.condition} & {r.sample} & {r.predicted} & {r.slope_otherwise:.2f} & {r.difference:.2f} ({r.se:.2f}) & {r.one_sided_p:.2f} & {r.changes_in_condition:.0f} & {r.changes_otherwise:.0f} \\\\" for r in cond.itertuples()])
    if (RESULTS / "ibkr_early.csv").exists():
        early = pd.read_csv(RESULTS / "ibkr_early.csv")
        names = {"EURNOK": "EUR/NOK", "USDNOK": "USD/NOK", "EURSEK": "EUR/SEK", "USDSEK": "USD/SEK"}
        write_rows("ibkr_early", [f"{names[r.pair]} & {r.window} & {r.releases:.0f} & {r.coef:.3f} & {r.se:.3f} & {r.one_sided_p:.2f} & {r.studentised_shuffle_p:.2f} \\\\"
                                  for r in early.itertuples() if not pd.isna(getattr(r, "coef", float("nan")))])
        s = pd.read_csv(RESULTS / "ibkr_early_shared.csv").iloc[0]
        macros |= {"earlyFrom": pd.Timestamp(early["from"].dropna().min()).strftime("%B %Y"), "earlyN": f"{early.loc[early.pair == 'EURNOK', 'releases'].iloc[0]:.0f}",
                   "earlyBoth": f"{s.releases_both:.0f}", "earlyCorr": f"{s.correlation:.2f}",
                   "earlyIbkrCoef": f"{s.ibkr_coef:.3f}", "earlyDukaCoef": f"{s.dukascopy_coef:.3f}",
                   "earlyIbkrP": f"{s.ibkr_one_sided_p:.2f}", "earlyDukaP": f"{s.dukascopy_one_sided_p:.2f}"}
    review = pd.read_csv(RESULTS / "review_power.csv").iloc[0]
    macros |= {"reviewPower": f"{review.power_at_main:.2f}", "reviewMde": f"{review.mde_80:.2f}", "reviewOosSe": f"{review.oos_se:.3f}",
               "reviewMainSe": f"{review.main_se:.3f}"}
    write_rows("macros", [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()])


if __name__ == "__main__":
    main()
