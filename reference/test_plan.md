# Further tests: known flows in Nordic FX

## What counts as robust

Fixed on 3 November 2026, before any of these tests was run. A result is called robust only if it passes all of these:

1. **Two kinds of inference agree.** Significant at 5% under both an analytic standard error and a randomisation test.
2. **Multiple testing.** It survives a Holm correction across the main tests listed below, at 5%.
3. **No single year.** Dropping any one year does not flip the sign or take p above 0.10.
4. **No single event.** Dropping the most influential event does not flip the sign.
5. **Clean placebo.** The matching placebo shows no effect of similar size.

A result that passes some of these is called suggestive. Anything else is reported as no evidence. Tests added after seeing results are labelled exploratory and cannot be called robust.

## Main tests

Each concerns the first-5-minute response of EUR/NOK to the change in the amount, for all 145 releases.

1. **Other windows on the same days.** Run the same regression on every other 5-minute window in the tick data. The release window should stand out.
2. **Same clock time the day before.** The change should not explain the 10:00 move on the previous trading day.
3. **EUR/SEK at the same minutes.** A flow specific to NOK should not move SEK by a similar amount.
4. **Rank and robust estimators.** Theil-Sen slope and sign-flip test, so large changes cannot dominate.
5. **Influence.** Remove the five most influential releases.

## Supporting measures

- Spread and volatility around the release.
- Size of the move against the month's total flow and market turnover.

## Added 3 November 2026, before running: can the amount be forecast better?

Norges Bank's worked example divides its remaining conversion need by the trading days left in the year. So the same revenue revision should move the daily amount more late in the year. Budget documents would add only about two useful dates a year, too few for a robust number, so this test uses free market data instead.

- **Model A.** The existing forecast plus the three-month change in the World Bank's monthly European gas price, using only months already published at each release.
- **Model B.** Model A, with the Brent and gas changes scaled by the share of the year's trading days still left.

Both are tested walk-forward against a forecast of no change, using the same sample as the existing model. **A model counts only if it beats no change at the 5% level, using a test that allows for serial correlation in the errors.** Otherwise the report says the amount cannot be forecast better on free data.

## Added 3 November 2026, after seeing the first results

A review of the first-5-minute results prompted the additions below. Everything in the last list was seen in a rough check first, so it is exploratory and cannot be called robust.

**Second forecast test, added after results.** The rule above stays as written. Models A and B had already been run that day on absolute error, with errors allowing for serial correlation, and both lost to no change at the 5% level on all months, so this addition cannot count as a fresh test of them. Mean absolute error rewards the median, and the amount does not change in 52% of months, so a regression that targets the mean starts at a disadvantage. The report therefore also shows mean squared error with the Clark and West (2007) adjustment for a model that nests no change, using errors that allow for serial correlation, one-sided at 5%, and a two-step model: the chance of a change, then its size given a change. The original rule remains the verdict on Models A and B.

**Claims of no effect.** The robustness rules test whether an effect exists, so they cannot support a claim that one is absent. A claim of no effect now needs a 90% interval inside a stated bound (two one-sided tests at 5%). A result inside neither zero's nor the bound's test is called inconclusive. The bounds are:
- Follow-through from minute 5 to 60: 0.135% per NOK 1bn, which is one median quoted spread (2.7bp) at the median change (NOK 0.2bn).
- PPM windows: 0.5%, half of the 1% cited in market notes.

**Exploratory, seen before being written down.**
- The size of the move and the hit rate by size of change.
- The estimate at each horizon from 5 seconds to 5 minutes.
- The window from one minute before to two minutes after the release.
- A rough net result from entering late, paying half the quoted spread each way.
- USD/NOK and USD/SEK from IBKR, and IBKR as a second quote source (not yet seen).

## Added 3 November 2026: release times corrected after the tests first ran

The first run assumed every release was at 10:00 Oslo. Norges Bank's press pages then showed that the three mid-month changes were not (08:00, 09:00 and 12:00), and all 113 monthly pages found said 10:00. The tests were rerun with the published times, using `reference/release_times.csv`. The first-5-minute estimate moved from 0.162 to 0.188, and the verdict did not change. The correction was made because the times were wrong, but it does raise the estimate, so both numbers are reported.

## Added 3 November 2026: an out-of-sample test on earlier years, before downloading the data

All tests above use releases from 2015. The dataset goes back further, and no tick data before 2015 had been downloaded or looked at when this was written, so these releases are unseen. A referee's question prompted the test.

**Test.** The same regression, first 5 minutes after release, on every release from January 2008 to December 2014 with ticks on Dukascopy. Release time is assumed to be 10:00 Oslo unless a press page says otherwise. The prediction is a positive slope, one-sided at 5%, using HC3 standard errors and confirmed by the studentised shuffle. A result is reported whatever it shows. Any pass, fail or change of window made after seeing the data is labelled as such. The sizes of the amounts and of the market were different then, so the size of the slope is only descriptive.

**Change to the data source for this test, made before reading any of it.** Dukascopy throttles tick files too heavily for these years, so the test uses its one-minute bid candles instead, for EUR/NOK and EUR/SEK on each release day and EUR/NOK on the trading day before. The 56 tick files already downloaded were not opened. The regression, the prediction and the test are unchanged, and the two placebos are added on the same terms as the main test plan.

## Added 4 November 2026: IBKR download finished
The second-source check above now covers all 145 releases. A partial result on the 35 latest had been seen during the download. Added after seeing that: the same clock time on the trading day before as a placebo, on all four pairs.

## Added 4 November 2026, before running any of it

These follow a literature check and were written before their results were seen. They are later additions, so they are labelled exploratory and cannot be called robust.

1. **How much flow does a change imply?** A change in the daily amount is only worth pricing for as long as it is expected to last. From the monthly amounts since 2015 I estimate how long a change persists, and restate the first-5-minute slope per EUR 1bn of expected total flow, using an AR(1) in the amount and, as a check, the median number of months until the next change.
2. **When is the response larger?** Pinzon-Puerto and Villamizar-Villegas (2025) find announcement effects of FX intervention are stronger when volatility is high and when policy leans with the wind. On the first-5-minute slope, each one-sided at 5%: (a) the slope is larger after above-median EUR/NOK volatility over the prior 20 trading days; (b) the slope is larger when the change goes the same way as EUR/NOK's move over the prior 20 trading days.
3. **January and February.** The amount changes most in these months and the budget is public by then, so more of the change may already be priced. Prediction: the slope is smaller in January and February than in other months, one-sided at 5%.

## Added 6 November 2026, after rereading the first draft

Exploratory by the rules above, since every result it touches had been seen.

- **Power of the earlier-years test.** `src/analysis/review_checks.py` computes the chance that the one-sided 5% test on 2008-2014 would have passed, with the standard error it actually had, if the true slope were the main first-5-minute estimate, and the smallest slope it could detect with 80% power. This changes no verdict. It says how much the failure should count.
- **What the plan's timestamps show.** The first version of this file was committed on 4 November 2026 (37b9971), after the 3 November tests had run, and the 4 November additions were not in that commit. So the order of plan and results cannot be checked by a reader. Only tests on data that did not exist when they were written can be, such as new releases and the December forecasts in `reference/forecast_log.csv`.

## Added 6 November 2026, before downloading any of its data: IBKR for the earlier years

The 2008-2014 test failed on Dukascopy one-minute candles (slope 0.14, one-sided p 0.13), and that result is known, so this addition is exploratory and cannot be called robust. It asks whether the failure depends on the quote source. A probe of four dates showed only that IBKR serves one-minute EUR/NOK bars from about October 2009 and none for December 2008. No price for any release day had been looked at when this was written.

- **Data.** IBKR one-minute MIDPOINT bars for EUR/NOK, USD/NOK, EUR/SEK and USD/SEK on every release day from January 2008 to December 2014 that IBKR serves, and on the trading day before, saved in `data/raw/ibkr_early/`. Release times as in the main test: 10:00 Oslo unless a press page says otherwise.
- **Test.** The same regression as the planned test, the first-5-minute move on the change in NOK bn with HC3 errors, one-sided at 5%, confirmed by the studentised shuffle with the project's seed.
- **Predictions.** (a) A positive slope in EUR/NOK and in USD/NOK. (b) No slope of similar size in EUR/SEK or USD/SEK at the release, or in any pair at the same clock time the day before. (c) On releases both sources cover, the IBKR and Dukascopy moves are highly correlated and give similar slopes. If (c) holds, the source does not explain the failure. If it fails, the earlier-years test is less informative than reported.
- Whatever it shows is reported in the paper, and the planned test on Dukascopy remains the verdict.

**Result, recorded after running it on 6 November 2026.** IBKR served EUR/NOK bars for 70 of the 85 releases (from March 2009) and USD/NOK for 81. (a) Not supported at 5%: EUR/NOK 0.183 (one-sided p 0.19), USD/NOK 0.139 (p 0.13). (b) Holds: the krona pairs and every day-before placebo are at most about 0.04. (c) Holds: correlation 0.994 with Dukascopy on 70 shared releases, with slopes of 0.183 and 0.180. So the quote source does not explain the failure.
