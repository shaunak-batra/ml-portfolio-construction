# Project update: where we are and how to continue

Last updated: Thursday, December 10, 2026. Read this first, then `docs/00_project_rules.md` (the rules we agreed) and `docs/02_final_proposal.md` (the full design).

## 1. Status in one look

| Part | State |
|---|---|
| Design, data pull, data audit | Done (Dec 2) |
| Step 0: environment, repository layout, code style | Done (Dec 5) |
| Step 01: clean every raw table | Done (Dec 5), all 12 checks pass |
| Open questions | All settled Dec 6; each answer is a setting in `config.yaml` (log: `docs/03_history_and_decisions.md`) |
| Step 02: universe and calendar | Done (Dec 6), all 10 checks pass. 300 signals (train 129, validation 45, test 117); universe 381 to 420 stocks, mean 405 |
| Step 03: price features | Done (Dec 10), all 8 checks pass. 121,534 rows; truncated-history test exact; missing: beta 1.5%, resid_mom 0.7%, others 0% |
| Step 04: fundamental features | Done (Dec 10), all 9 checks pass. 99.7% of rows linked; truncated-history test exact on all 300 dates; missing at most 5.4% (accruals) |
| Step 05: target and panel | Done (Dec 10), all 9 checks pass. `build/processed/panel.parquet` 121,534 rows; models fit on `y_fit`, evaluate on `y_demeaned` / `y_raw` |
| Step 06: leakage tests | Done (Dec 10): tests 1 to 4 pass, test 5 pending until step 08. Refit rule in `src/lib/splits.Splits.refit_plan` and `train_mask` (step 07 must use them) |
| Step 08: portfolio engine and backtest | Done (Dec 10): 5 checks pass, leakage test 5 passes, hand recomputation exact. Benchmarks run on all blocks; models are added automatically once step 07 writes `outputs/predictions/scores_<model>.parquet` |
| Step 07: models | Validation done (Dec 10): 52 settings tuned on validation, 11 checks pass, validation scores saved, step 08 re-run with them. Frozen (tag `freeze`, Dec 10) and test years run once: all checks pass. Test net returns: universe_ew 12.4%, boosting_pca 10.5%, ridge_pca 9.8%, ridge 9.8%, boosting 9.2%. Copy before the freeze: tag `pre-freeze` |
| Step 09: evaluation | Done (Dec 10), all 13 checks pass. Sharpe, drawdown, IR vs universe and vs ridge, cost sensitivity and break-even, rank correlation, deciles, bootstrap (Holm), White's Reality Check, single-feature rank IC by block, score exposure to each feature and ridge coefficients at every refit, return dispersion per signal date (Dec 12), 9 figures. No model beats the universe or ridge by more than noise |
| Share-class sensitivity run | Done (Dec 12): `src/robustness_share_class.py` reruns steps 04 to 09 in `build/robustness_share_class/` with firm cap scaled to Compustat shares x price; frozen outputs unchanged. 4.4% of stock-months change; test net returns move at most 0.26 points (boosting_pca 10.28% vs 10.54%); no conclusion changes. `outputs/tables/robustness_share_class.csv` |
| G5 clean rebuild | Done (Dec 10): fresh clone, empty outputs, `run_all.py` from step 01 reproduces all 37 tables and 4 score files byte-identical |
| Presentation animations | Done (Dec 10): `outputs/animations/*.mp4` (split and refits, sleeves, test results), made with manimgl in its own `.venv-anim` from `presentation/scenes.py`; every number read from `outputs/tables/` |
| Report and 15-minute slides | Done (Dec 10). `report/ML_Portfolio_Report.docx` (10 pages plus references, contributions in Section 11) and `report/ML_Portfolio_Slides.pptx` (15 slides, animations embedded, speaker notes) |
| Deadline | Hard stop Dec 12; presentation after that |

## 2. Getting set up (once)

Follow `README.md`, section "Set up and rebuild every number". In short:

1. Clone the repository.
2. Create `.venv` with Python 3.12 and run `.venv/bin/pip install -r requirements.txt`. The versions are pinned so the rebuild is byte-identical.
3. Unzip `data_final.zip` from Google Drive, so that `data_final/` holds 17 parquet files plus `MANIFEST.csv` and `README.txt`, directly in the project root.
4. Run `.venv/bin/python run_all.py`:
   - It checks every raw file against `MANIFEST.csv` first.
   - It then runs steps 01 to 09 in about 2 minutes.
   - Afterwards, `git status` should show no changed files.

## 3. How the code is organised

```
config.yaml              every setting (dates, rules, grids, costs). Change numbers here, never in code
run_all.py               runs the steps in order:  python run_all.py --from 2 --to 5
src/common.py            folder paths, load_config(), read_raw(), save(), load()
src/utils/logger.py      the course Logger and Color (same as the lectures)
src/stepNN_*.py          one step per file, one class per step
src/lib/                 shared helpers: splits, standardize, models, metrics, portfolio
data_final/              raw WRDS parquet (not in git, read-only)
build/interim/           clean tables and features (not in git, rebuilt by the code)
build/processed/         panel.parquet, the table the models read (not in git)
outputs/tables, figures  every number and chart in the report comes from here
outputs/animations       presentation videos, rendered by presentation/scenes.py (own venv: .venv-anim)
log/                     one log file per run (not in git)
docs/                    brief, proposal, decisions log, data audit, plan PDF
notebooks/               for looking only, never for producing results
```

**Code style.** We write the code the way the professor writes his course code (see `../Python Code/` and `../Lecture 4/Code/random_forest.py`, course files outside the repository):
- One class per step file. Class attributes are listed at the top with their types, `__init__` loads the config, methods do the work.
- At the bottom, an `if __name__ == '__main__':` block calls the methods in order. Before each call, a triple-quoted paragraph says in plain words what is being done and why.
- Logging: `self.log.info(Color.apply(f'...', Color.BLUE))`. Every table written logs its row count.
- pandas only. Vectorised code (groupby, merge, rolling), never row-by-row loops on the 5.8 million-row daily table.

`src/step01_load_and_clean_data.py` is the reference example. Copy its shape for every new step.

## 4. What step 01 did, with the numbers

Step 01 makes the raw data correct and easy to use. It does not build features or pick the universe. Four principles, because the data feeds a backtest:
1. **Point in time**: every row keeps the date it became known.
2. **No survivorship bias**: delisted stocks and non-member days are kept.
3. **No invented numbers**: missing stays missing, except the delisting rule below.
4. **Every rule is a setting** in `config.yaml` (sections `cleaning` and `checks`).

### Rows before and after (`outputs/tables/step01_row_counts.csv`)

| Table | Raw rows | Clean rows | What changed |
|---|---|---|---|
| sp500_membership | 3,786,604 | 3,786,604 | Renamed only; already clean |
| crsp_daily | 5,823,915 | 5,823,398 | 517 exact duplicate rows removed (489 stock-days appeared 2 or 3 times) |
| crsp_monthly | 2,858,636 | 278,039 | Kept our 1,239 stocks only, duplicates removed (checks only) |
| crsp_delists | 18,196 | 588 | Our stocks only: one row per delisting |
| crsp_security_info | 191,048 | 10,933 | Our stocks only |
| ccm_link | 110,597 | 1,530 | LC and LU links to our stocks (1,236 of 1,239 stocks linked) |
| compustat_q | 1,503,920 | 106,849 | Firms linked to our stocks, US dollars, one row per quarter |
| compustat_a | 376,293 | 26,585 | Same filters (backup only) |
| ibes_link / ibes_statsum | 37,662 / 1,442,324 | 1,945 / 236,237 | Good links (score 1 or 2), US dollar estimates |
| ff_daily / ff_monthly | 7,550 / 360 | 7,550 / 360 | Renamed; monthly dates moved to month end |
| index_ew / index_vw | 7,550 each | 7,550 each | Date and total return only |

### The rules, and why

| Rule | Detail | Why it matters |
|---|---|---|
| Prices | Price 0 becomes missing (it means "no price", 88% of delisting days). Negative prices (bid/ask midpoints) become positive. | A 0 price would create a fake -100% move. |
| Units | `mktcap_mil` in $ millions, `shares` in actual shares (CRSP stores thousands). | Turnover is simply `vol / shares`. No unit mistakes later. |
| Nasdaq volume | Divided by 2.0 up to Jan 2001, 1.8 for the rest of 2001, 1.6 in 2002 and 2003 (Gao and Ritter, 2010). Original kept as `vol_raw`. | Nasdaq counted dealer trades twice. Without this, Nasdaq stocks look about twice as liquid as NYSE stocks before 2004. |
| Delisting returns | The delisting-day row already holds the delisting return in CRSP, so nothing is added. Only 4 delistings have no return: -30% if the exchange dropped the stock (performance related, Shumway 1997), else 0%. Flag: `ret_filled`. Two of the four are SVB and Signature Bank, outside our universe anyway. | Without the fill, a bankrupt stock's last loss would disappear. Done once here so the target and the backtest agree. |
| Report dates (fundamentals) | `report_date` = rdq if 0 to 180 days after quarter end (102,841 quarters); quarter end + 90 days if rdq is missing or before quarter end (3,757); rdq itself if more than 180 days late (251). `available_date` = report_date + 1 day. | A quarter may be used only after it was public. Using quarter end + 90 for late reports would use numbers before their release (look-ahead). |
| Duplicate quarters | Keep the most complete row. | They come from fiscal-year changes; one copy is usually empty. |
| CCM link | Keep LC and LU links of every priority, ranked P, C, J, N in `prim_rank`. Step 04 picks the best link valid on each date. 3 stocks have no link (permnos 11762, 16267, 17700). | Keeping only primary links would lose 6 stocks. |
| Currency | US dollar accounts and estimates only (drops 5 quarters from 1994 to 1995). | Market cap is in dollars. |

### Checks (`outputs/tables/step01_checks.csv`, all pass)

| Check | Result | Limit |
|---|---|---|
| Duplicate (permno, date) in daily and membership | 0 and 0 | 0 |
| Members per day | 498 to 508 | 495 to 510 |
| Member-days with no daily row | 0 | 0 |
| Our equal-weighted member return vs CRSP equal-weighted S&P 500 index | correlation 0.999996; 11.42% vs 11.45% a year | > 0.999 |
| Our value-weighted return (previous-day market cap) vs CRSP value-weighted index | correlation 1.000000; 10.40% vs 10.40% a year | > 0.999 |
| Trading days with no Fama-French row | 0 | 0 |

Rebuilding CRSP's own indexes from our membership and returns is the strongest check: it only works if both are right. Note that value weights must use the previous day's market cap; same-day weights do not match.

Run time about 7 seconds, peak memory about 4 GB.

## 5. Decisions (also in `docs/03_history_and_decisions.md`)

- Code follows the professor's style; pandas, not polars.
- Nasdaq volume: Gao and Ritter factors instead of "halve before 2004".
- Missing delisting returns filled once in step 01.
- Late report dates keep rdq (`cleaning.late_rdq_rule: rdq`), agreed Dec 6. The original plan said quarter end + 90 days.
- Step 02 uses the SIC code valid on each signal date (CRSP security history), not today's code from the membership table.

Settled Dec 6 (each is now a setting in `config.yaml`):

| Question | Decision | Used in |
|---|---|---|
| "Average member" for demeaning the target | The step 02 universe, equal weighted | Step 05 |
| Target clipping at 1% and 99% | Per date, training rows only | Step 05 |
| Refits | Every January from 2012, expanding window | Step 07 |
| industry_mom | Include the stock itself | Step 03 |
| beta_60m minimum history | 36 months | Step 03 |
| Fama-French group 11 (Money) | Always empty after dropping financials: 10 dummies, Other (12) is the base group | Step 02 |
| Cash after a delisting | Earns 0 | Steps 05, 08 |
| Sharpe ratio | On excess return over the risk-free rate | Step 09 |
| Break-even cost | Cost at which the strategy matches the equal-weighted benchmark | Steps 08, 09 |

## 6. What each step does

Every step is done. Each step file has its inputs, outputs and checklist in its top docstring. Short version:

**Step 02, universe and calendar.** DONE Dec 6: `build/interim/calendar.parquet` [month, signal_date, trade_date, window_end, block] and `universe.parquet` (use rows with `in_universe`; `ff12` is the industry). Members on each date (never today's list), drop SIC 6000 to 6999, common shares, price at least $5 and 12 months of history on the signal day. Signal day = second-to-last trading day of the month, trade day = last trading day, `window_end` = last trading day three months later. Map SIC to the 12 Fama-French industries. Done when the audit shows about 400 to 430 stocks per month.

**Step 03, 11 price features.** DONE Dec 10: `build/interim/features_price.parquet` [date, permno, 11 features], unscaled, universe rows only. Definitions in the step 03 docstring. Build a return index per stock from `ret` (prices are not split adjusted). mom_12_1, reversal_1m, resid_mom, industry_mom, ma_ratio_50_200, beta_60m, idio_vol, vol_12m, turnover, abnormal_turnover, size. Only data up to the signal-day close.

**Step 04, 8 fundamental features.** DONE Dec 10: `build/interim/features_fund.parquet` [date, permno, 8 features], unscaled, universe rows only. Timing rules in the step 04 docstring. Join `clean_compustat_q` to stocks with `clean_ccm_link` (best `prim_rank` valid on the date). Use a quarter only on or after its `available_date`. book_to_market (`ceqq` / market cap), earnings_yield and sales_to_price (last four quarters of `ibq` and `saleq` / market cap), gross_profitability ((`revtq` - `cogsq`) last four quarters / `atq`), roe (`ibq` / previous `ceqq`), accruals, asset_growth (`atq` vs four quarters ago), net_share_issuance (log change of split-adjusted `cshoq`, use `ajexq`). Do not use deferred taxes.

**Step 05, target and panel.** DONE Dec 10: panel columns date, permno, trade_date, window_end, split, y_raw, y_demeaned, y_fit (fitting target only), 19 scaled features, 11 `ind_` dummies. 3-month compounded return after the trade day minus the average member; `y_fit` is clipped per date and used only for fitting. Rank-scale the 19 features with `src/lib/standardize.Standardize.rank_scale`. Label train, validation, test with `src/lib/splits.Splits.block_masks`. Industry dummies added unscaled.

**Step 06, five leakage tests.** DONE Dec 10: tests 1 to 4 here, test 5 (random scores) in step 08; all pass (`outputs/tables/leakage_tests.csv`).

**Step 07, models.** DONE Dec 10. Tune on validation only; best mean monthly rank correlation wins, tie goes to the simpler setting. Refit every January using only rows whose label has ended. Uses `src/lib/models.Models.make_model`.

**Step 08, portfolio engine and backtest.** Top 20%, equal weight, three overlapping 3-month sleeves, net trades, 10 bps on traded dollars (also 0, 5, 25, 50 and break-even). DONE Dec 10: engine in `src/lib/portfolio.Portfolio`; outputs `backtest_returns.csv`, `backtest_summary.csv`, `random_score_test.csv`, `hand_check_rebalance.csv`. Benchmarks: equal-weighted members, value-weighted index, 12-1 momentum top 20%.

**Step 09, evaluation.** DONE Dec 10. Return, volatility, Sharpe, drawdown, information ratio, turnover, rank correlation with Newey-West t-stat, bootstrap tests, all figures. Helpers already in `src/lib/metrics.py`.

## 7. What is left (hard stop Dec 12)

| Item | Notes |
|---|---|
| Report, about 10 pages | Built only from `outputs/`. The syllabus requires a detailed account of each member's contributions, written as what each person actually did. Cover the restated-Compustat limitation, the ridge alpha grid finding, the 2012 to 2015 factor regime flip, and why White's Reality Check is moot (no model beats the benchmark). |
| Slides for the 15-minute talk | Figures from `outputs/figures/`; videos from `outputs/animations/`. |
| Submit | Check every number against `outputs/tables/` one last time. |

**The freeze (done Dec 10):** every setting is in `outputs/tables/frozen_settings.yaml`, under git tag `freeze`. The test years (Jan 2016 to Sep 2025) were run once. Nothing about features, settings or dates changes after that.

## 8. Working together on GitHub

- Pull before you start: `git pull`. Commit small and often, push when a step works.
- One person per file at a time. Tell the other person before changing `config.yaml` or anything in `src/lib/`.
- After finishing a step: tick its checklist in the file, update the status list in `docs/00_project_rules.md`, add a line to this file if a number or decision changed.
- Never commit data or stock-level rows. `.gitignore` already keeps out `data_final/`, `build/`, `outputs/predictions/`, `outputs/tables/hand_check_rebalance.csv`, `log/` and the two venvs.
