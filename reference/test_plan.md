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
