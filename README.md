# Known Flows in Nordic FX: What Moves EUR/NOK When Norges Bank Changes Its Amount?

By William Pham Grevskott, November 2026. The paper is [`paper.pdf`](paper.pdf); its LaTeX source is in `report/`.

Norges Bank announces each month the amount of foreign currency it will buy or sell every day for the Norwegian government, so the flow is public before it takes place. This project tests whether EUR/NOK responds when that amount changes, how quickly, whether the amount can be forecast from public data, and whether a second known flow, the Swedish pension payout in December, leaves a mark on EUR/SEK.

## Main findings

- The daily headline reproduces but is fragile. A NOK 1bn rise in the daily amount goes with a 0.39% rise in EUR/NOK on the day; without 2022 that falls to 0.15%, and since 2023 it is 0.06%, neither significant.
- Tick data show a quick response that passes pre-set tests. Across all 145 releases, EUR/NOK moves 0.19% per NOK 1bn in the first five minutes (p<0.01), and 0.20% without 2022. It passes all five rules in `reference/test_plan.md`, with a day-before placebo of 0.008% and a EUR/SEK placebo of 0.003%.
- The move belongs to the krone. On IBKR quotes for all 145 releases, EUR/NOK moves 0.19% and USD/NOK 0.18%, while EUR/SEK and USD/SEK do not move, and the same time a day earlier shows nothing in any pair.
- The fresh test on unseen years does not pass. On 85 releases from 2008 to 2014, fixed in advance, the slope is 0.14% with the same sign, but its one-sided p-value is 0.13. That test had only about a 46% chance of passing even if the true slope were the main estimate, so it neither confirms nor refutes it. IBKR quotes for the same years give the same answer (correlation 0.99 with Dukascopy on 70 shared releases, slope 0.18), so the failure reflects noise rather than the data source.
- The response is narrower than the headline. It sits in the larger changes and is complete within two minutes, with no detectable follow-through, although most bounds on that claim are inconclusive. A typical NOK 0.2bn change implies about 4bp, a little over one quoted spread, and in exploratory work changes of at least NOK 0.25bn net about 4bp entering after 15 seconds and under 1bp after 30, on 31 events in 12 years. This is a rough upper bound, not a strategy.
- Free data do not beat a forecast of no change. Models with Brent, gas and seasonality fail the planned test on all months, and just miss an added Clark-West test since 2023.
- There is no sign of the often-quoted December rise in EUR/SEK: the first six business days exclude the cited 1%, although payout dates move each year.

## Repository structure

```
reference/    test plan, release times, logged forecasts and the separate dividend flow
src/data/     downloads announcements, prices, ticks, candles and IBKR bars
src/analysis/ event study, forecast, PPM test, planned and exploratory checks
src/report/   tables, figures and the LaTeX build
results/      output tables
report/       LaTeX source, generated tables and figures
tests/        unit tests
```

## Reproducing the results

```
pip install -r requirements.txt
python -m src.data.announcements
python -m src.data.download_ticks        # slow, because Dukascopy throttles; safe to re-run
python -m src.data.download_candles      # for the placebos
python -m src.data.download_candles --start 2008-01-01 --end 2014-12-31
python -m src.data.download_ibkr         # optional second source; slow, needs IB Gateway
python -m src.data.download_ibkr_early   # optional, for 2008-2014; needs IB Gateway
python run_all.py --skip-download
python -m pytest tests
```

Data come from Norges Bank, Dukascopy, IBKR and Yahoo Finance and are not stored here. The IBKR checks need an IBKR account and run only if those data are present.

This is research, not investment advice.
