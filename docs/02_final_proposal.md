# 02. Final proposal (the design we are building)

This is the agreed design, revised November 30, 2026 and updated after the data audit on December 2. The 9-page PDF `ML_Portfolio_Project_Plan_v2.pdf` in this folder is the version sent to the teammate. This file contains everything in it plus implementation detail for the code. Anything marked "Suggested" is an implementation proposal, not yet agreed. Everything else is agreed.

## 0. One paragraph
Each month we score every S&P 500 member (financial firms excluded) with 19 features, predict its 3-month return minus the average member's, and buy the top 20% by score with equal weights. We compare a ridge baseline against gradient boosting, each with and without PCA, trade the 2016 to 2025 test years once after freezing all settings, charge trading costs, and judge everything against an equal-weighted S&P 500 benchmark. The honest report matters as much as the result.

## 1. Question and what counts as success
Question: can a machine learning model pick S&P 500 stocks better than a simple linear model and a passive portfolio, after trading costs? Three questions the conclusion must answer directly:
1. Did boosting beat ridge?
2. Did either model beat passive investing after costs?
3. Did PCA help either model?
A negative answer is a valid result. Small gaps get a bootstrap test so we do not over-claim. Grading criteria are in `01_assignment_brief.md`.

## 2. Universe
- On every signal date: stocks that were S&P 500 members on that date (daily membership table). This keeps stocks that later left or failed, which handles survivorship bias.
- Drop financial firms (SIC 6000 to 6999), so accounting ratios compare fairly. About 413 stocks remain per day.
- Common shares only. The membership list is already the S&P 500 so this mostly holds. Verify with `crsp_security_info` (securitytype EQTY, subtype COM).
- Require a price of at least $5 and 12 months of return history (original plan rule). These two filters are in `config.yaml`. Expect them to remove very few stock-dates (about 260 member-days are below $1 in the whole sample).
- A stock that delists inside its 3-month window stays in, with its delisting return (see section 10).
- Option B (the 1,000 largest US stocks) was considered and rejected. It cannot be built from this data pull because daily data exists only for the 1,239 S&P 500 stocks. The config switch `universe.name` exists only for the S&P 500 now.

## 3. Data (all in `data_final/`, see `04_data_audit.md`)
CRSP daily prices and returns, CRSP delistings and security info, the daily S&P 500 membership table, Compustat quarterly accounting data with report dates, the Compustat to CRSP link, Fama-French daily and monthly factors with momentum, I/B/E/S consensus forecasts (optional features), and the CRSP S&P 500 equal-weighted and value-weighted index returns (benchmarks). Sample window: January 1996 to December 2025. First signal: January 2001.

## 4. One month, step by step
- Signal day: the second-to-last trading day of the month. Compute features using data up to the close of that day.
- Trade day: the last trading day of the month. Buy at the close.
- Holding window: 3 months. Sell at the close of the last trading day three months later.
- One trading day separates the data we use from the trade, because nobody can trade at the close they just measured.
- Each month we buy a new sleeve. The live portfolio is the average of the three newest sleeves.

## 5. Features
19 core features (11 price, 8 fundamental), 3 optional earnings features (off by default, first thing we cut), and 12 industry dummies. All use only data known on the signal day. The names match `config.yaml`.

| # | Name | Plain description | Group | Data | Owner |
|---|---|---|---|---|---|
| 1 | mom_12_1 | Return from 12 months ago to 1 month ago, skipping the latest month | Momentum | Prices | Shaunak |
| 2 | reversal_1m | Last month's return | Momentum | Prices | Shaunak |
| 3 | resid_mom | The 12-1 return after removing market, size and value effects, divided by its volatility | Momentum | Prices, Fama-French | Shaunak |
| 4 | industry_mom | Past 6-month return of the stock's industry | Momentum | Prices, industry | Shaunak |
| 5 | ma_ratio_50_200 | 50-day average price divided by 200-day average price, minus 1 | Trend | Prices | Shaunak |
| 6 | beta_60m | Sensitivity to the market over 60 months | Risk | Prices, Fama-French | Shaunak |
| 7 | idio_vol | Daily volatility not explained by market, size, value, over the past month | Risk | Prices, Fama-French | Shaunak |
| 8 | vol_12m | Volatility of monthly returns over 12 months | Risk | Prices | Shaunak |
| 9 | turnover | Average shares traded divided by shares outstanding, 12 months | Volume | Prices | Shaunak |
| 10 | abnormal_turnover | Last month's turnover divided by 12-month turnover | Volume | Prices | Shaunak |
| 11 | size | Log of market capitalization | Size | Prices | Shaunak |
| 12 | book_to_market | Book equity divided by market value | Valuation | Fundamentals | Teammate |
| 13 | earnings_yield | Last 12 months of earnings divided by market value | Valuation | Fundamentals | Teammate |
| 14 | sales_to_price | Last 12 months of sales divided by market value | Valuation | Fundamentals | Teammate |
| 15 | gross_profitability | (Revenue minus cost of goods sold) divided by assets | Quality | Fundamentals | Teammate |
| 16 | roe | Latest quarterly earnings divided by prior-quarter equity | Quality | Fundamentals | Teammate |
| 17 | accruals | (Change in working capital minus depreciation) divided by assets | Quality | Fundamentals | Teammate |
| 18 | asset_growth | Yearly percentage change in total assets | Investment | Fundamentals | Teammate |
| 19 | net_share_issuance | 12-month change in shares outstanding (log, split adjusted) | Investment | Fundamentals | Teammate |
| 20 | announcement_return (optional) | Stock return minus market return around the latest earnings report | Earnings | Prices, report dates | Teammate |
| 21 | earnings_surprise (optional) | Latest quarterly earnings against the same quarter last year | Earnings | Fundamentals | Teammate |
| 22 | analyst_revisions (optional) | 3-month change in consensus forecast divided by price | Earnings | I/B/E/S | Teammate |

Industry indicators: twelve Fama-French industry flags (ff12) join the model inputs AFTER PCA, so zero-one columns do not shape the components. Industry comes from the SIC code (`siccd`) in the membership file or security info.

Accounting timing: quarterly figures become usable the day after the company's report date, using the rule in `04_data_audit.md` item 7 (report date, or quarter end plus 90 days if missing or implausible).

Why not more features: short interest only starts in 2006, several extra ratios overlap the ones above or are mostly missing, and each extra feature adds data work and another way to leak the future. Short interest and market regime variables were explicitly dropped.

Suggested implementation details (confirm before relying on them):
- Build a total return index per stock from `DlyRet` (prices are not split adjusted). Use it for momentum, reversal and moving averages. Market cap from `DlyCap` (thousands of dollars), turnover from `DlyVol / (ShrOut * 1000)`.
- mom_12_1: compound returns from about 252 trading days before the signal to about 21 trading days before. reversal_1m: compound the last 21 trading days.
- resid_mom: regress the stock's monthly excess returns on the three Fama-French factors over the trailing 36 months, then take the sum of residuals over months t-12 to t-2 divided by the residual standard deviation.
- industry_mom: equal-weighted average 6-month return of members in the same ff12 industry (excluding or including the stock, decide once and write it down).
- beta_60m: slope on market excess return using monthly returns, minimum 24 to 36 months. idio_vol: standard deviation of residuals from a daily Fama-French three-factor regression over the last 21 trading days.
- book_to_market: latest quarterly common equity (`ceqq`) divided by market cap. earnings_yield and sales_to_price: sum of the last four quarters of `ibq` and `saleq` divided by market cap. gross_profitability: (`revtq` minus `cogsq`, last four quarters) divided by `atq`. roe: `ibq` divided by previous quarter `ceqq`. accruals: (change in (`actq` minus `cheq`) minus change in (`lctq` minus `dlcq`) minus `dpq`) divided by average `atq`. asset_growth: `atq` over `atq` four quarters ago, minus 1. net_share_issuance: log change in split adjusted `cshoq` (use `ajexq`) over four quarters.
- announcement_return: three-day return (day -1 to +1) around `rdq` minus the equal-weighted market return. earnings_surprise: (`epspxq` minus its value four quarters earlier) divided by price. analyst_revisions: change in `MEANEST` from three months earlier divided by price.

## 6. Target
Compound each stock's daily returns over the three months after the trade day, then subtract the average member's return over the same window (cross-sectional demeaning). Clip at the 1st and 99th percentile for TRAINING rows only (the unclipped version is kept for evaluation). We only need a ranking, and subtracting the average removes market ups and downs that no stock pick can capture. The target must never be used in any feature.

## 7. Scaling
Rank each feature across stocks on each date, rescale to run from -0.5 to +0.5, and set missing values to 0 (the middle). This stops extreme values dominating and keeps the scale steady across years. Implemented in `src/lib/standardize.py`.

## 8. Time split and refitting
| Block | Dates | Job |
|---|---|---|
| Train | Jan 2001 to Sep 2011 | Learn the patterns |
| Validation | Jan 2012 to Sep 2015 | Pick the settings |
| Test | Jan 2016 to Sep 2025 (117 monthly signals) | Judge the result, run ONCE |

Three-month gaps at each boundary keep target windows from overlapping across blocks. Refit each model and its PCA every January using only earlier data, with settings frozen after validation. A row enters training only if its 3-month window ended before the fit date. No random splits, and all stocks from one date stay together. Choosing settings: use validation years only. The best average monthly rank correlation wins; a tie goes to the simpler setting. The rule is written down before looking at results.

Settings freeze: after the validation years we write down every setting and tag it (git tag or a frozen settings file). Then we run the test years once. Nobody edits features, settings or dates after that.

## 9. Models, PCA and tuning
A fair 2 by 2 comparison. Same inputs, same target, same portfolio rule. Only the model and the PCA choice change.

| | Original features | With PCA |
|---|---|---|
| Ridge (linear baseline, the bar to clear) | ridge | ridge + PCA |
| Boosting (flexible trees) | boosting | boosting + PCA |

- Ridge: penalty strength alpha in 0.1, 1, 10, 100, 1000.
- Boosting: scikit-learn `HistGradientBoostingRegressor` with `early_stopping=False`. At most 8 combinations: depth 2 or 3, rounds 100 or 300, learning rate 0.03 or 0.05, minimum samples per leaf 200.
- PCA: keep enough components for 80%, 90% or 95% of the variation, chosen on validation. Fitted on training rows only, refit every January. The twelve industry dummies are added after PCA, unchanged. Report the number of components and the variance explained, with an explained-variance plot.
- Optional extras only if time allows: an equal-weight average of the ridge and boosting scores (cheap, nothing new to tune), then random forest or a small neural network after the Dec 7 freeze. A third model was considered and rejected as a core part: it would behave like boosting, adds chances of a lucky result, and costs time. Keep the plan independent of it.

## 10. Portfolio, costs and delistings
Same rules for every model:
- Rank all eligible stocks by predicted score. Buy the top 20% (about 80 to 100 stocks), equal weights, long only.
- Three overlapping 3-month sleeves. The live portfolio is the average of the three newest sleeves, so one third renews each month.
- Net the trades stock by stock, then charge the cost on the dollars traded.
- Base cost: 10 basis points (0.10%) per trade. Sensitivity at 0, 5, 25 and 50 basis points. Also compute the break-even cost where the edge disappears.
- Delistings: a stock that delists inside the window stays in with its delisting return. In this data the final daily return already includes it, so do not add it again. Where the delisting return is missing and the delisting is performance related, use minus 30% (Shumway, 1997). Only 4 of 588 delistings are affected. After a delisting the proceeds stay in cash for the rest of the window.

## 11. Benchmarks
- Main: equal-weighted S&P 500 members (CRSP equal-weighted S&P 500 universe index, and our own build which matches it).
- Also shown: the value-weighted S&P 500 universe index, and a 12-1 momentum top 20% portfolio.
- Baseline model: ridge.

## 12. Metrics and statistical tests
Annualized return, volatility, Sharpe ratio, maximum drawdown, information ratio against the equal-weighted universe, turnover and break-even cost, monthly rank correlation between score and realized target (with a Newey-West t-statistic), out-of-sample R squared, and a paired block bootstrap (6-month blocks, 5,000 draws) for boosting versus ridge, PCA versus no PCA, and ML versus benchmarks. Figures: cumulative wealth for every strategy, drawdowns, original versus PCA results, PCA explained variance, monthly turnover, returns by prediction decile, cost sensitivity. Every number in the report must trace to a file in `outputs/`.

## 13. Five automatic leakage tests (must pass before any model run)
1. Features built from truncated history match the full-history values.
2. The target never appears in any feature.
3. No training label ends after the date we fit the model.
4. Scaling and PCA use training rows only.
5. Random scores earn about the equal-weighted universe return, minus costs. (Needs the portfolio engine from step 08.)

## 14. Deliverables
- Code: runnable end to end from the raw tables in `data_final/` with one command (`python run_all.py`), plus a README.
- Report: about ten pages, written from files in `outputs/`.
- Results: the tables and figures above.
- Slides for the presentation (date not confirmed yet).

## 15. Pipeline map (one job per file in `src/`)
| Step | File | What it does | Owner |
|---|---|---|---|
| 01 | `step01_load_and_clean_data.py` | Clean `data_final/` tables, save parquet | Teammate with Shaunak |
| 02 | `step02_build_universe.py` | Members on each date, trading calendar, data audit table | Shaunak |
| 03 | `step03_price_features.py` | 11 price features | Shaunak |
| 04 | `step04_fundamental_features.py` | 8 fundamental features with safe timing | Teammate |
| 05 | `step05_targets_and_panel.py` | Target, rank scaling, split labels, final panel | Shaunak |
| 06 | `step06_leakage_tests.py` | Five tests | Both |
| 07 | `step07_train_models.py` | Tune, refit each January, save scores | Shaunak (ridge, PCA), teammate (boosting) |
| 08 | `step08_backtest.py` | Sleeves, netted trades, costs, benchmarks | Teammate |
| 09 | `step09_evaluate.py` | Metrics, bootstrap, tables and figures | Teammate, both for figures |

## 16. Schedule to December 10, with gates
Diamonds in the PDF are checkpoints where we stop and verify before moving on.
- G1, Wed Dec 2: all raw data is pulled and saved, fundamentals join to prices, audit table looks sensible.
- G2, Thu Dec 3: price features exist and all leakage tests pass.
- G3, Fri Dec 4: one rebalance checked by hand matches the engine. Random scores earn about the universe return minus costs.
- G4, Mon Dec 7: settings frozen and tagged, then one test run. Results files exist.
- G5, Wed Dec 9: one command on a fresh computer reproduces every number in the report.
- Thu Dec 10: final read of report and slides, submit.

### Roadmap: Shaunak
Owns the price data cleaning rules, the universe, price features, the target, ridge, PCA, and the data and PCA sections of the report.
| Day | What to do | Done when |
|---|---|---|
| Wed Dec 2 | Project folder, config, trading calendar. Universe rule and data audit (stocks per month, missing data, delisted count). | G1 |
| Thu Dec 3 | Build the 11 price features, the target and the split. Rank-scale everything. Write the five leakage tests. | G2, all tests pass |
| Fri Dec 4 | Run ridge with default settings on the first feature table. Check one rebalance by hand with the teammate. | G3 |
| Sat Dec 5 | Tune ridge on validation. PCA study (80%, 90%, 95%, explained-variance plot). | Validation table saved |
| Sun Dec 6 | Ridge with PCA. Draft the frozen settings file. Help merge fundamental features into the feature table. | Settings file ready to review |
| Mon Dec 7 | Freeze meeting. Tag settings. Final ridge models through the test years once. | G4 |
| Tue Dec 8 | Report sections on data, features, target and split, ridge, PCA, limitations. Slides 1 to 5. | Drafts in shared folder |
| Wed Dec 9 | Trace every number in his sections to a results file. Clean rebuild. Rehearse. | G5 |
| Thu Dec 10 | Final read, submit. | Submitted |

### Roadmap: Teammate
Owns the fundamentals data, fundamental features, boosting, the portfolio engine, the metrics, and the model, portfolio and results sections of the report.
| Day | What to do | Done when |
|---|---|---|
| Wed Dec 2 | Check the link table joins correctly. Fix the timing rule for accounting data. Start the portfolio engine on made-up data. | G1, fundamentals join to prices |
| Thu Dec 3 | Build the 8 fundamental features. Keep building the engine: sleeves, netted trades, costs. | Feature table passes leakage tests |
| Fri Dec 4 | Finish the engine. Run the random-score test. Check one rebalance by hand with Shaunak. | G3 |
| Sat Dec 5 | Build boosting on the feature table. At most eight combinations on the validation years. | Validation table saved |
| Sun Dec 6 | Boosting with PCA. Build the metrics (Sharpe, drawdown, information ratio, turnover, break-even cost, rank correlation, bootstrap). | Metrics run on validation output |
| Mon Dec 7 | Freeze meeting. Final models through the test years once. Export every table and figure. | G4 |
| Tue Dec 8 | Report sections on boosting, portfolio rules, results, conclusion. Slides 6 to 9. | Drafts in shared folder |
| Wed Dec 9 | Trace every number to a results file. Write the README. Rehearse. | G5 |
| Thu Dec 10 | Final read, submit. | Submitted |

### If we fall behind, cut in this order
1. Optional models. 2. The three earnings features. 3. Bootstrap and robustness runs. 4. Fundamental features beyond the valuation ratios and gross profitability.
Never cut: price features, book-to-market, earnings yield, both models, the PCA study, the costs backtest, the freeze, and the honest report.

## 17. Things we decided not to do
- No 1,000-stock universe (data does not exist in this pull).
- No short interest, no regime variables, no 1990 start, no features beyond the 22 listed.
- No random train/test splits, no editing settings after the freeze, no second look at the test years.
- No third core model, no deep or complex tuning grids.
- No version of the S&P 500 list that is only today's members.
