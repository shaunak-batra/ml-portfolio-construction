# 03. History and decisions: how we got here

Our running log of the project, from the first plans (Nov 19) to submission (Dec 10). We started it on the night of December 2 and added a section each time a step finished. For each choice it records what we knew at that point and why we chose as we did, so that neither of us reopens a settled question by accident and so the reasoning can be explained later. The design itself is in `02_final_proposal.md`.

## People and course
- Two students: Shaunak Batra (MS Financial Engineering, NYU Tandon) and his teammate Denis Adzhima.
- Course FRE-GY 7773 (machine learning for financial engineering), Prof. Andrey Itkin. The project is worth 40% of the grade.
- Deadline: December 10, 2026. The presentation date is not confirmed.
- We agreed early that we wanted a project that is efficient and high impact, not over-engineered: the smallest design that answers the brief honestly and that we can defend line by line in front of the professor.

## Starting material
When we sat down to merge our ideas, three plans already existed, all drafted with ChatGPT, plus the brief.
1. The brief (`project desc.pdf`, summarized in `01_assignment_brief.md`).
2. Shaunak's own plan: `ML_Portfolio_Construction_Project_Plan.pdf` (11 pages, Nov 19) and `ML_Portfolio_Construction_Build_Guide.pdf` (37 pages, Nov 21). Both are in our planning folder outside the repository.
3. The teammate's plan: `Project_Setup.pdf` (11 pages) and a longer 39-page Project Plan. Their content is absorbed into the final proposal; they are not stored in this folder.

Our first job was to read all of that, including the shared ChatGPT conversation, and merge the two sets of ideas into one plan.

## What was wrong with the first plans
Reading the two plans side by side, we saw that both were over-scoped for a project due in about two weeks. Together they proposed 30 to 36 features, short interest, market regime variables, a start date in 1990, and many optional extras. Our reasoning was that each extra feature adds data work, missing values and one more way to leak the future, while the brief grades a clean, honest comparison rather than a long feature list. So the merged plan keeps what the brief demands and cuts the rest.

## Decisions log
| Topic | Decision | Reason | Rejected |
|---|---|---|---|
| Question | Does ML beat a linear baseline and a passive portfolio after costs, and does PCA help? | These are exactly the three judgments the brief asks for. | Open-ended exploration |
| Features | 19 core plus 3 optional earnings features plus 12 industry dummies | Covers every category the brief lists (momentum, moving averages, volatility, volume, valuation, market and sector factors). | 30 to 36 features, short interest (starts 2006), regime variables |
| Start of data | Data from 1996, first signal Jan 2001 | 5 years of history are needed for the 60-month beta and the 12-month features. | 1990 start |
| Target | 3-month return minus the average member | We only need a ranking, and demeaning removes market moves. | Raw return, many horizons |
| Scaling | Rank within each date, rescale to -0.5 to +0.5, missing is 0 | Robust to outliers, stable through time, brief recommends it. | Z-scores |
| Models | Ridge baseline and boosting, each with and without PCA (2 by 2) | A fair, readable comparison that answers all three questions. | More models, neural nets as core |
| PCA | Fit on training only, keep 80/90/95% variance, choose on validation, refit each January, dummies added after | Brief requires no future information in the components. | PCA on all data |
| Split | Train 2001 to Sep 2011, validate 2012 to Sep 2015, test 2016 to Sep 2025, three-month gaps, annual January refit, settings frozen | Chronological, no leakage, 117 test signals. | Random split, rolling retuning |
| Portfolio | Top 20% (about 80 to 100 stocks), equal weight, long only, three overlapping 3-month sleeves, trades netted | One rule for every model so differences come from predictions alone. | Long-short, optimizer, risk weighting |
| Costs | 10 basis points base, sensitivity 0, 5, 25, 50, plus break-even | Large liquid stocks make 10 basis points realistic. | Ignoring costs |
| Delistings | Delisted stocks stay in with their delisting return; minus 30% only when missing and performance related | Handles survivorship bias (Shumway, 1997). | Using today's S&P 500 list |
| Timing | Signal on second-to-last trading day, trade at the last close, 3-month window | One day between data used and trade. | Trading at the measured close |
| Benchmarks | Equal-weighted S&P 500 members (main), value-weighted index, 12-1 momentum top 20%, ridge as baseline | Fair and easy to defend. | Only the index |
| Honesty | Five automatic leakage tests, freeze before the test years, bootstrap for small gaps, report what did not work | The brief grades honest reporting and leak-free construction. | |

## The universe question (S&P 500 versus 1,000 stocks)
Our first merged plan used the 1,000 largest US stocks and a top 10% portfolio. We then checked whether the brief allows the S&P 500, and it does (it names the S&P 500 as a common choice). We laid out the two options side by side (page 3 of the plan PDF) and chose the S&P 500 because:
- it is lighter, the brief names it, and a grader will not question it;
- the membership table gives survivorship-free universes directly and the S&P 500 index is a ready benchmark;
- the 1,000-stock option needs a bigger pull and a custom universe to defend, with fewer fundamentals and more cost uncertainty.
The WRDS pull the teammate made later holds daily data only for the 1,239 S&P 500 stocks, so the 1,000-stock option is no longer possible anyway. With about 400 eligible stocks, top 20% (about 80 to 100 stocks) keeps roughly the number of names that top 10% of 1,000 stocks would have held, so we moved the portfolio rule to top 20%.

## Data access (how the data was obtained)
We planned on WRDS through NYU. What we learned along the way: a personal WRDS account takes 5 to 10 business days; the NYU Day Pass works only on wired computers in Bobst Library or the Stern buildings; module access at NYU is not guaranteed; Compustat's S&P index tables were removed in July 2020. Fallbacks that were listed but are not needed now: the 500 largest stocks by market value, GitHub membership lists with yfinance (keeps survivorship bias), the Bloomberg terminal in the Tandon Data Lab. The teammate pulled everything and saved it as the original files, now stored as parquet in `data_final/` (see `04_data_audit.md`). We do not know which access route he used, and it does not matter now.

## The third model question
On Dec 1 the teammate raised whether one flexible model would be enough. We settled on two models (ridge and boosting), each with and without PCA, so four combinations: ridge is the linear baseline the brief asks for, boosting is the flexible model, and the 2 by 2 layout answers "does ML beat linear" and "does PCA help" with the same runs. We considered a third model and kept it out of the core: it would behave like boosting, every extra model is one more chance of a lucky result in a noisy problem, and it costs time we did not have. A cheap average of ridge and boosting scores is allowed as one extra strategy, and a small neural net only after the December 7 freeze if everything else is done.

## Deliverables produced so far
- `ML_Portfolio_Project_Plan_Simple.pdf` (v1, 5 pages) and `ML_Portfolio_Project_Plan_v2.pdf` (9 pages) in our planning folder outside the repository. The v2 copy is in this folder at `docs/`. It has the S&P 500 universe, top 20%, December 10 schedule, data table, two universe-option tables, full feature table, methodology, 2 by 2 models, sleeve diagram, metrics, Gantt chart, day-by-day roadmap for each person, cut order and checklist.
- A merged spec as an online shared document. It is outdated (still shows the 1,000-stock, top 10%, December 2 version). This folder supersedes it.
- The code skeleton in this repository (December 2): `config.yaml`, nine documented step files, tested helper modules, README, this documentation.
- The data audit (December 2), in `04_data_audit.md`.

## Timeline
- Nov 19 to 21: Shaunak drafted his plan and build guide with ChatGPT; the teammate drafted his own.
- Nov 30: we merged the plans. Shaunak wrote the v1 PDF and then the v2 PDF (revised Nov 30) and sent v2 to the teammate that night.
- Dec 1: the teammate read it and we discussed whether one flexible model is enough (decision: two models, with and without PCA, see above).
- Dec 2: the teammate's WRDS files finished downloading (file timestamps are the afternoon of Dec 2). They were then converted to parquet in `data_final/` without any cleaning, and the original files were moved out of the project to `../DATA_backup`. Code skeleton built. Data audited. Project moved into this folder (`ML Project Final`).

## Where things stand (night of Dec 2)
Done:
- Design agreed and documented.
- All raw data available and audited.
- Repository skeleton with config, step stubs and tested helpers: `src/common.py` (paths, config, `read_raw`), `src/lib/splits.py` (windows, gap check, January refit dates), `src/lib/standardize.py` (rank scaling), `src/lib/metrics.py` (return, volatility, Sharpe, drawdown, information ratio, rank correlation, Newey-West t-stat, out-of-sample R squared, paired block bootstrap), `src/lib/models.py` (ridge and boosting pipelines with optional PCA and passthrough dummies), `src/lib/portfolio.py` (`select_top` only). These helpers were smoke tested on synthetic data: the splits give 129 train, 45 validation and 117 test signals, the four model combinations fit, and the top-20% selection sums to weight 1.

Not done (nothing below exists yet):
- Step 01 code (cleaning and parquet), step 02 universe and calendar, all features, the target and panel, the leakage tests, model training, the portfolio engine (sleeves, netting, costs, window returns), the backtest, evaluation, the report and the slides.

Next steps, in order: step 01, step 02 (gate G1), then steps 03 to 06 (gate G2). Schedule and gates are in `02_final_proposal.md` section 16.

## Open items on Dec 2 (how each was settled is in the later sections)
- Presentation date and format (not confirmed). To confirm with Prof. Itkin.
- Whether either of us already has code or data beyond what is in `data_final/`.
- Whether to keep the optional earnings features (data supports them: I/B/E/S covers 99.6 to 100% of members).
- Who writes which step. The roadmaps had a plan; the teammate had pulled all the data, so step 01 was to be shared. (In the end Shaunak wrote the code for every step; see `00_project_rules.md`.)
- The online spec document is outdated; this folder replaces it.

## Conventions the team agreed
- One person per file at a time. Settings live in `config.yaml`. Raw data in `data_final/` is never edited.
- Test years run once, after the freeze on December 7.
- Plain, human-sounding writing in the report and docs: active voice, no unnecessary jargon, spelled-out terms.

## Dec 5: setup and step 01 (cleaning) done
State at the end of the session: `.venv` built (Python 3.12, packages in `requirements.txt`), every step file uses the course code style (one class per file, `src/utils/logger.py`), step 01 written and passing all checks. Steps 02 to 09 are class skeletons with their checklists. Next: step 02 (universe and calendar).

Decisions taken while writing step 01 (all settings are in `config.yaml` under `cleaning:` and `checks:`):
| Topic | Decision | Reason |
|---|---|---|
| Code style | Follow the professor's course code: class per step, `Logger`/`Color` logging, triple-quoted prose before each step in `__main__`. pandas, not polars. | The grader knows this style; pandas works with scikit-learn and the existing helpers. |
| Nasdaq volume | Gao and Ritter (2010) divisors: 2.0 to Jan 2001, 1.8 rest of 2001, 1.6 in 2002 and 2003, none after. Original kept as `vol_raw`. | The standard correction in the literature, more precise than "halve before 2004". |
| Missing delisting returns | Filled once in step 01 on the delisting day (`ret_filled`): -30% if CRSP action is GDR (dropped by exchange), else 0%. Affects 4 stocks, 2 of them financials. | One place for the rule, so the target and the backtest cannot disagree. |
| Late report dates | rdq more than 180 days after quarter end: use rdq itself (251 quarters), not quarter end + 90. Switch: `cleaning.late_rdq_rule`. | Quarter end + 90 could use a number before its recorded release, which is look-ahead. Needs both people's OK. |
| Duplicate Compustat quarters | Keep the most complete row, not the last. | Duplicates come from fiscal-year changes; one copy is usually empty. |
| CCM link | Keep LC/LU links of every priority, ranked P, C, J, N (`prim_rank`); step 04 picks the best valid link on each date. | Keeping only P/C would lose 6 stocks. |
| Currency | US dollar Compustat quarters and I/B/E/S estimates only. | Market cap is in dollars. Drops 5 quarters from 1994 to 1995. |
| Check results | Equal-weighted members vs CRSP EW index: corr 0.999996 (11.42% vs 11.45% a year). Value-weighted with previous-day cap vs CRSP VW: corr 1.0 (10.4% both). 498 to 508 members a day. | Proves the membership table and the returns line up. |

## Dec 6: open questions settled, step 02 (universe and calendar) done
Before writing step 02 we went through the open questions listed in `update.md` and agreed an answer to each. We wrote each answer down as a setting in `config.yaml`, so that the choice is visible, made once, and cannot drift between steps.
| Topic | Decision | Setting |
|---|---|---|
| Late report dates | Keep rdq when it is more than 180 days late (no look-ahead) | `cleaning.late_rdq_rule: rdq` |
| Target demeaning | Equal-weighted average of the step 02 universe on that date | `target.demean_universe: eligible` |
| Target clipping | 1st/99th percentile per signal date, training rows only | `target.winsorize_by: date` |
| Refits | Every January from 2012, expanding window, only rows whose label has ended | `dates.first_refit`, `dates.refit_window` |
| industry_mom | Includes the stock itself (Moskowitz and Grinblatt 1999) | `features.industry_mom_include_self` |
| beta_60m | At least 36 monthly returns | `features.beta_min_months: 36` |
| FF12 group 11 (Money) | Always empty after the financial filter: 11 dummies in practice | `universe.ff12` |
| Cash after a delisting | Earns 0 until the next rebalance | `portfolio.cash_after_delisting: 0.0` |
| Sharpe ratio | On excess return over the Fama-French risk-free rate | `evaluation.sharpe: excess_rf` |
| Break-even cost | Cost at which net return equals the equal-weighted universe | `evaluation.breakeven_vs` |

Decisions taken while writing step 02:
| Topic | Decision | Reason |
|---|---|---|
| SIC code | The SIC valid on the signal date, from the CRSP security history. The membership table's SIC is today's code for every past day (it differs on about a third of member-days). | Point in time: firms change industry (e.g. permno 10225 was tobacco, SIC 2111, in 1996). |
| History rule | First non-missing daily return at least 12 months before the signal date. | Simple and checkable; gaps after that are handled by each feature's own minimum. |
| Universe check range | 370 to 450 stocks per signal date. | Observed 381 to 420; the low (Feb 2003) is the bear-market bottom, when many members traded under $5. |

Step 02 results: 300 monthly signals (Jan 2001 to Dec 2025): train 129, validation 45, test 117. Universe averages 405 stocks (381 to 420), 858 distinct stocks overall. Members dropped per month on average: about 90 financials, 0 non-common, 0 to 18 under $5 (peaks 2002 to 2003 and 2009), 1 to 6 short history. All 10 checks pass (`outputs/tables/step02_checks.csv`); audit in `outputs/tables/data_audit.csv`.

## Dec 10: step 03 (price features) done
| Topic | Decision | Reason |
|---|---|---|
| Monthly returns | A "month" is a block of 21 trading days ending on the signal day (`features.windows.month`). Used for vol_12m, beta_60m and resid_mom. | Monthly returns then end exactly on the signal day and never wait for the calendar month to close. |
| Prices | All price features use the return index built from `ret`, never the raw price. | CRSP prices are not split adjusted. |
| Missing data | A window counts only if at least 80% of its days (or months) have data (`features.min_obs_frac`). | Avoids features from a handful of days. |
| resid_mom | 3-factor regression on 36 monthly excess returns (at least 24), sum of residuals over months 2 to 12 divided by their standard deviation (Blitz, Huij and Martens 2011). | Plan definition; months 2 to 12 must all have data. |
| idio_vol | Residual standard deviation of a daily 3-factor regression over the last 21 days (at least 17 days). | Plan definition. |
| industry_mom | Equal-weighted 126-day return of universe stocks in the same FF12 industry, the stock included. | Agreed Dec 6. |

Step 03 results: 121,534 rows (every universe stock on every signal date). Missing: beta_60m 1.5%, resid_mom 0.7%, every other feature 0%. Average beta per date 0.77 to 1.15 (overall 1.00). All 8 checks pass (`outputs/tables/step03_checks.csv`), including the truncated-history test on one date per block (difference exactly 0) and a hand recomputation from the daily rows (difference 3e-15). Run time 10 seconds, peak memory 4 GB.

## Dec 10: step 04 (fundamental features) done
| Topic | Decision | Reason |
|---|---|---|
| When a quarter is usable | From the latest `available_date` among all quarters a feature reads (up to 4 back). On each signal date a stock takes the newest fiscal quarter public by then; two quarters public the same day: the newer one. | A feature is exactly what an investor could compute that day. |
| Late filings | 236 quarters (0.2%) were published before an earlier quarter. For those firms the features are recomputed on each signal date from only the quarters public then. | The one-pass method is exact only when filings come in fiscal order. Found by the truncated-history test. |
| Stale data | Accounting data usable more than 12 months before the signal date counts as missing (`features.fund_max_age_months`). | Avoids carrying dead numbers forward. |
| Market cap for ratios | Firm market cap: sum of all share classes (permco) at the signal-day close. | Compustat amounts cover the whole firm (matters for the 5 two-class companies). |
| TTM sums | Four consecutive fiscal quarters, checked by fiscal dates. | A fiscal-year change cannot double count a quarter. |
| Signs | book equity <= 0 and previous book equity <= 0 (roe) are missing; missing dlcq counts as 0 in accruals. | Fama-French convention; short-term debt is usually blank when zero. |
| Known limit | Compustat values are the latest restated numbers, not the first-reported ones. | No point-in-time Compustat in the pull; state it in the report. |

Step 04 results: 121,534 rows, 99.7% of universe rows linked. Missing: accruals 5.4%, roe 4.1%, book_to_market 4.0%, others under 2%. Medians: book_to_market 0.32, earnings_yield 0.046, sales_to_price 0.53, gross_profitability 0.28. All 9 checks pass (`outputs/tables/step04_checks.csv`); the truncated-history test was run once on all 300 signal dates with 0 differences, and runs on every 10th date in the pipeline. Run time 6 seconds.

## Dec 10: step 05 (target and panel) done
| Topic | Decision | Reason |
|---|---|---|
| Target window | Compound daily returns of the days after the trade day, up to and including window_end. Trade-day return excluded. | The portfolio buys at the trade-day close. |
| Delisting inside the window | The last return already holds the delisting return (step 01); money earns 0 afterwards. Missing daily returns count as 0. | Agreed Dec 6 (`portfolio.cash_after_delisting`). |
| Clipping | `y_fit` = y_demeaned clipped at the 1st/99th percentile of its own date, computed for every row. Models fit on `y_fit`; every evaluation uses unclipped `y_demeaned` or `y_raw`. | Validation rows become training rows when the test years are refit, so the fitting target must exist for them too. Per-date cut-offs use only that date's stocks: nothing moves between dates. |
| Industry dummies | 11 columns `ind_<name>`, Money left out. | Empty after the financial filter. |
| Last 3 months (Oct to Dec 2025) | Kept with split "gap" and no target. | Their 3-month window runs past the data. |

Step 05 results: panel 121,534 rows x 37 columns (`build/processed/panel.parquet`). Signals: train 129, validation 45, test 117. Mean 3-month return: train 2.1%, validation 3.4%, test 3.2%. Average y_raw per date vs CRSP equal-weighted index over the same windows: correlation 0.993. Hand recomputation of the target from daily rows: difference 2e-15. All 9 checks pass (`outputs/tables/step05_checks.csv`).

## Dec 10: step 06 (leakage tests) done, tests 1 to 4 pass
| Topic | Decision | Reason |
|---|---|---|
| Refit rule (code) | `src/lib/splits.Splits.refit_plan`: every validation and test date is scored by the model fitted on the January signal date of its year. `Splits.train_mask`: a refit learns from every row whose `window_end` is before the fit date (any split label: expanding window). Step 07 must use these two functions. | One definition, tested in step 06 and used in step 07. |
| Validation refits | Refits in 2013 to 2015 learn from earlier validation rows whose labels have ended. Settings are still chosen only on out-of-sample predictions. | Standard walk-forward; matches "refit every January with only earlier data". |
| Test 1 dates | Price features: 2 dates per block (quarter and three-quarter points, different from step 03's). Accounting features: every 5th signal date (60 dates). Compared with the saved feature files. | Tests the actual files the panel is built from. |
| Test 2 | No target column among the features; largest average same-date rank correlation of any feature with the target on training rows must stay under 0.2. | A leaked target would correlate near 1; real signals are around 0.05. |
| Test 4 (PCA) | Fit ridge + PCA (90%) on the 2025 refit's training rows, then replace every non-training row with random numbers and refit: PCA axes and coefficients must be identical. | Proves the fitting path reads training rows only. |
| Test 5 | Recorded as PENDING; run in step 08 with the portfolio engine. | Needs the engine. |

Step 06 results (`outputs/tables/leakage_tests.csv`): test 1 differences exactly 0 on 6 price dates (2,425 stock-dates) and 60 accounting dates (24,326 stock-dates); test 2 largest feature-target rank correlation 0.048 (earnings_yield); test 3: 162 of 162 validation and test dates scored once, 14 refits, 0 late labels, 0 overlaps (`refit_plan.csv`); test 4: rescaling identical, PCA and ridge identical. Feature-target correlations on training rows (`leakage_test2_feature_target_corr.csv`) have the signs the literature expects: value positive, size, volatility, asset growth, issuance and reversal negative. Run time 15 seconds.

## Dec 10: code style aligned with the course code; step 08 (portfolio engine and backtest) done
Style: every `src/lib/` file is now one class of `@staticmethod` helpers, as in the course code (`Plots2D`, `Plots`): `Splits`, `Standardize`, `Models`, `Metrics`, `Portfolio`. Step 03's three helpers (`span`, `running`, `wls`) are static methods of `PriceFeatures`. Callers updated; a rebuild of steps 02 to 06 gave identical files. The unused `refit_dates` helper was removed (`Splits.refit_plan` replaces it).

The project description asks for fundamentals "actually public on the date you use them, not figures that were later restated". The timing part is met (report date + 1 day, exact point-in-time join, tested); the restatement part is not possible with this Compustat pull (it holds restated values). The report must say so.

| Topic | Decision | Reason |
|---|---|---|
| Sleeves | Each month a sleeve buys the top 20% equal weight and holds it 3 months, buy and hold (weights drift). The money is split equally over the live sleeves each month (Jegadeesh and Titman 1993); fewer than 3 at the start and end of a block. | Plan section 10; standard overlapping-portfolio method. |
| Trades and costs | Target weights of all sleeves are summed per stock and compared with the drifted holdings: turnover = sum of absolute differences (buys plus sells). Net = gross - cost x turnover. | Netting stock by stock; linear costs let step 09 apply 0, 5, 25, 50 bps and the break-even cost to the same run. |
| Delisted stocks | Money left in a delisted stock is cash at 0% inside its sleeve, and moving it costs nothing. | Agreed Dec 6; the delisting return is already in the daily return. |
| Blocks | Each block (train, validation, test) is run on its own, so no sleeve crosses a block boundary. | Keeps validation and test results separate. |
| Benchmarks | `universe_ew` (all universe stocks through the same engine, main benchmark), `momentum_12_1` (top 20%), and the CRSP EW and VW indexes over the same months (no costs). | Plan section 11. |
| Test 5 | 20 random-score portfolios per block; their mean gross return (monthly mean x 12) must be within 0.5% a year of `universe_ew`. | Random picks have no edge; this catches any bias in the engine. |
| Hand check (G3) | A separate plain loop (dictionaries, returns compounded from daily rows) recomputes the momentum portfolio for validation; one rebalance is written stock by stock to `hand_check_rebalance.csv`. | Independent code path for the engine. |

Step 08 results (`outputs/tables/backtest_summary.csv`), annual net returns:
| Strategy | Train 2001-11 | Validation 2012-15 | Test 2016-25 |
|---|---|---|---|
| universe_ew | 6.0% | 13.6% | 12.4% |
| momentum_12_1 | 4.2% | 17.3% | 12.4% |
| CRSP EW index | 6.2% | 14.5% | 13.1% |
| CRSP VW index | 1.2% | 14.4% | 15.6% |
Turnover per month: universe 5%, momentum 30%, random 55%. Random vs universe gross difference at most 0.06% a year (test 5 PASS). Universe portfolio vs CRSP EW index: monthly correlation 0.993. Hand recomputation: differences 3e-16 (returns) and 2e-15 (turnover) over 47 of 47 months. All 5 checks pass. Run time 3 seconds.

## Dec 10: full alignment pass against the course code and the project description

Checked every file in `src/`, `run_all.py`, `config.yaml` and the notebooks against the professor's code (`../Python Code/`, `../Lecture 4/Code/`, the provided assignment files such as `Assignments/9/regime_detection_original.py` and `rs_test_original.py`) and against `../Course Projects/project desc.pdf` and the PCA lecture (`../Lecture 12/Lecture 12-PCA.pdf`).

| Item | Finding | Action |
|---|---|---|
| Step classes | One class per step, typed aligned attributes, `__init__` stores settings, prose blocks in `__main__`: matches `random_forest.py` / `rs_test_original.py`. | Declared the attributes that were set in methods but missing from the class header (step 03: `ff`, `universe`, `calendar`; step 04: `full`; step 08: `month`, `returns`). |
| Docstrings | His methods use `Input:` / `Output:` where useful. | Added the missing method docstrings (step 06: `add`, `load_inputs`, `test_random_scores`, `save`; step 08: `block_scores`, `add`). |
| `src/lib/` | Classes of `@staticmethod`s, like `Plots` / `Plots2D`. `src/common.py` stays a module of plain functions, like his `utils/dataManager.py`. | None. |
| Logging | Every message goes through `Logger` / `Color.apply`, except `run_all.py`, which used `print`. | `run_all.py` now logs with the course logger and has a prose block like his driver files. |
| Comments | No comment says who did what, except two config.yaml lines. | Removed the owner names from config.yaml; fixed the winsorize comment (y_fit is used only to fit models). |
| PCA | The lecture centres the data and keeps the top eigenvectors of the covariance matrix; sklearn PCA does the same on the training rows. Our features share one scale (-0.5..0.5), so covariance PCA needs no extra scaling. | None. |
| Project description | All graded points are covered or planned; the restated-Compustat limitation stays a report item. | None. |

After the changes, `run_all.py --from 1 --to 6` and step 08 reproduce all 39 output files byte for byte; every check and leakage test still passes.

## Dec 10: step 07, models tuned on the validation years (test years not run)

Written into config.yaml before the first run: the tie rule (`models.tie_tolerance: 0.001`; simpler = fewer PCA components, then larger ridge alpha, then smaller boosting depth, fewer rounds, lower learning rate), the shuffled-target check (`models.shuffle_seeds: 10`, `checks.shuffled_target_max_rank_corr: 0.02`) and `evaluation.newey_west_lags: 3`.

| Topic | Decision | Reason |
|---|---|---|
| Refits | `Splits.refit_plan` / `Splits.train_mask`: 4 validation refits (Jan 2012 to Jan 2015, 51,986 to 66,697 training rows), 10 test refits (71,637 to 115,457). PCA sits inside the model pipeline, so it is refitted on the same training rows. | One definition, tested in step 06. |
| Grids | ridge 5 alphas; boosting 8 combinations; each PCA model crosses its grid with 80 / 90 / 95%: 52 settings in all (5 + 15 + 8 + 24). | Plan section 9. |
| Test gate | The test years are scored only when `outputs/tables/frozen_settings.yaml` exists (written by `--freeze`), always with the frozen settings; the tuning re-runs on validation and must pick the same settings. | Test run once; a clean rebuild reproduces it. |
| Dummy count | 10 dummy columns, not 11: Money is empty and Other (12) is the base group, which the model intercept absorbs. Docs corrected. | Found while building step 07. |

Validation results (`outputs/tables/validation_results.csv`), mean monthly rank correlation with y_demeaned over 45 months:

| Model | Picked setting | Mean rank corr | NW t | Best in grid |
|---|---|---|---|---|
| ridge | alpha=1000 | -0.029 | -1.32 | -0.029 |
| ridge_pca | pca=0.9 (13 components), alpha=1000 | -0.024 | -1.00 | -0.024 |
| boosting | depth 2, 100 rounds, lr 0.03 (tie with depth 3 at 0.0046) | 0.004 | 0.25 | 0.005 |
| boosting_pca | pca=0.8 (10 components), depth 3, 100 rounds, lr 0.03 | -0.009 | -0.44 | -0.009 |

Validation portfolios (step 08, net of 10 bps, annual): boosting 11.8%, boosting_pca 10.5%, ridge_pca 8.6%, ridge 7.8%, universe_ew 13.6%, momentum_12_1 17.3%.

What the numbers mean (checked, not a bug):
- Ridge ranks its own training rows well (in-sample rank correlation 0.080) and its coefficient signs match each feature's 2001-2011 rank correlation. In 2012-2015 several of those signs flipped: 12-1 momentum -0.009 to +0.074, book-to-market +0.035 to -0.034, size -0.037 to +0.008, earnings yield +0.048 to -0.009. The linear model learned value, small size and reversal, which failed in the validation years.
- Ridge alphas from 0.1 to 1000 give almost the same scores: with 52,000 to 67,000 rows of features with variance 1/12, X'X has diagonal near 4,300 to 5,600, so alpha = 1000 is light shrinkage. The grid is frozen design and was not widened after seeing validation; the report states this.
- PCA: 10 components for 80%, 13 for 90%, 16 for 95% of the variance of the 19 features, the same at every validation refit (`pca_variance_study.csv`). PCA helped ridge a little and hurt boosting on validation.
- Shuffled target: ridge fitted on a target shuffled within each date scores between -0.039 and +0.049 per seed (mean 0.012): a random mix of these features lines up with returns by chance at about the size of every model's validation result, so none of the validation differences is large against noise.
- All 11 step 07 checks pass; step 08 re-run with the validation scores, all 5 checks pass.

## Dec 10: settings frozen, test years run once

- Copy of the validation-only version: git tag `pre-freeze` (commit 4ade6da at the time; the id changed in the history cleanups below, the tag did not).
- `python -m src.step07_train_models --freeze` wrote `outputs/tables/frozen_settings.yaml` (the validation picks, unchanged); committed as 9f9e261 and tagged `freeze` before any test year was scored.
- Then step 07 scored the test years (Jan 2016 to Sep 2025, 117 signals, 10 January refits) with the frozen settings, and step 08 traded them. All 12 step 07 checks pass (including "re-run of the validation tuning picks the frozen settings") and all 5 step 08 checks pass.
- Nothing about features, settings or dates changes after this point. A clean rebuild re-runs the same frozen settings and must reproduce the same numbers (G5); that is not a second look.

Test years, net of 10 bps (outputs/tables/backtest_returns.csv; rank correlation with y_demeaned from outputs/predictions):

| Strategy | Annual net | Volatility | Max drawdown | IR vs universe_ew | Turnover / month | Mean rank corr (NW t) |
|---|---|---|---|---|---|---|
| crsp_vw_index | 15.6% | 15.1% | -23.7% | 0.51 | 0 | |
| crsp_ew_index | 13.1% | 16.9% | -27.3% | 0.42 | 0 | |
| universe_ew (main benchmark) | 12.4% | 16.4% | -26.1% | | 4.6% | |
| momentum_12_1 | 12.4% | 16.1% | -21.3% | -0.01 | 30.0% | |
| boosting_pca | 10.5% | 18.0% | -29.8% | -0.33 | 33.3% | -0.013 (-1.06) |
| ridge_pca | 9.8% | 18.1% | -30.0% | -0.44 | 26.0% | -0.012 (-0.93) |
| ridge | 9.8% | 18.0% | -29.5% | -0.50 | 29.1% | -0.012 (-0.95) |
| boosting | 9.2% | 18.3% | -30.2% | -0.52 | 29.9% | -0.025 (-2.07) |

Reading: no model beats the equal-weighted universe or the linear baseline by a margin larger than noise; boosting does not beat ridge (it is the worst, and its negative rank correlation is the only one near significance); PCA changes ridge by almost nothing and helps boosting by 1.3% a year. Step 09 adds Sharpe on excess return, cost sensitivity, break-even cost and the bootstrap tests.

## Dec 10: step 09 evaluation and the clean rebuild (G5)

Step 09 (`src/step09_evaluate.py`, figures through `src/lib/plots.Plots`) fits nothing and changes no setting. It measures the frozen runs and writes every report number to `outputs/tables/` and every chart to `outputs/figures/`. All 8 checks pass (`step09_checks.csv`), including "annual net return agrees with step 08" and "cost table at 10 bps equals the main result".

Test years (Jan 2016 to Dec 2025, 119 holding months), net of 10 bps, Sharpe on excess return over the Fama-French rf (`performance.csv`):

| Strategy | Net | Sharpe | Max DD | IR vs universe | IR vs ridge |
|---|---|---|---|---|---|
| crsp_vw_index | 15.6% | 0.90 | -23.7% | 0.51 | 0.62 |
| universe_ew | 12.4% | 0.67 | -26.1% | | 0.50 |
| momentum_12_1 | 12.4% | 0.68 | -21.3% | -0.01 | 0.22 |
| boosting_pca | 10.5% | 0.53 | -29.8% | -0.33 | 0.30 |
| ridge_pca | 9.8% | 0.49 | -30.0% | -0.44 | 0.07 |
| ridge | 9.8% | 0.49 | -29.5% | -0.50 | |
| boosting | 9.2% | 0.46 | -30.2% | -0.52 | -0.11 |

- Costs (`cost_sensitivity.csv`, `breakeven_cost.csv`): every model trails the universe already at 0 bps (gross gap -1.5% to -2.8% a year), so there is no break-even cost. Momentum is 0.3% ahead gross and breaks even at 8.9 bps.
- Prediction quality (`rank_correlation.csv`, `decile_spread.csv`): test mean rank correlations -0.012 to -0.025; the top-minus-bottom decile spread is negative for all four models (-0.9% to -1.9% per 3 months, NW t -1.2 to -2.2). The rankings were weakly backwards in the test years, as in validation.
- Bootstrap (`bootstrap_tests.csv`, 6-month blocks, 5,000 draws, two-sided, Holm over the 12 test comparisons): boosting vs ridge and PCA vs no PCA are all far from significant (raw p 0.37 to 0.88). Models vs the universe: -1.4% to -2.5% a year, raw p 0.05 to 0.13, Holm p 0.56 or more. No difference survives the multiple-testing adjustment.
- Information ratio against the ridge baseline added to `performance.csv`, because the project description asks to compare every strategy against the passive benchmark and the linear baseline.

G5, clean rebuild: the repository was cloned into a scratch folder, `outputs/` emptied except `frozen_settings.yaml`, `data_final/` linked read-only, and `run_all.py` run from step 01 with the project `.venv` (1 min 50 s). All 9 steps passed and all 37 tables and the 4 score files came out byte-identical to the project copies.

Data licence: `outputs/tables/hand_check_rebalance.csv` holds stock-level CRSP returns, so it is no longer tracked by git (it stays local and step 08 rebuilds it). Earlier commits also held it; they were rewritten the same day (next section).

## Dec 10: presentation animations (manimgl) and the two environments

Decision: three short animations for the 15-minute presentation, made with manimgl (the 3b1b library, github.com/3b1b/manim), only after step 09 and the clean rebuild were done. They explain what a static chart cannot: the time order of the split and the expanding refits, how the overlapping sleeves renew a third of the money each month, and the test-year results drawn month by month.

- Why manimgl and not the community fork (ManimCE): ManimCE needs pycairo, which has no Mac wheel and would need Homebrew cairo installed system-wide. manimgl installs completely from wheels; ffmpeg comes from the imageio-ffmpeg wheel inside the venv; the scenes use plain text, so no LaTeX is needed.
- Separate environment `.venv-anim/` (`presentation/requirements-anim.txt`), so the graded pipeline's `.venv` and `requirements.txt` stay small and unchanged. Nothing is installed outside the two venvs.
- `presentation/scenes.py` reads every number from config.yaml and outputs/tables (model_fits, backtest_returns, performance, bootstrap_tests) and takes colors and names from `src/lib/plots.Plots`, so the videos always agree with the report and the figures. Nothing in the pipeline depends on the animations.
- Output: `outputs/animations/SplitAndRefit.mp4` (24 s), `Sleeves.mp4` (19 s), `TestResults.mp4` (25 s), 1920x1080, 30 fps.
- `.vscode/settings.json` points VS Code (terminal and notebooks) at `.venv/bin/python`.

## Dec 10: repository cleaned for a fresh clone

Goal: one public repository that holds everything needed, contains no WRDS data, and that the teammate can clone and rebuild from the `data_final.zip` on Google Drive.

- History rewrite: `outputs/tables/hand_check_rebalance.csv` (stock-level CRSP returns) was removed from every commit with `git filter-branch` and force-pushed. No other WRDS file was ever committed; every other tracked table is an aggregate (portfolio returns, checks, statistics). Content is unchanged otherwise, but the commit ids changed:

  | Ref | Original id | After the data purge | Current id (after the notes cleanup below) |
  |---|---|---|---|
  | tag `pre-freeze` | 4ade6da | 7b84484 | a83b57a |
  | tag `freeze` | 9f9e261 | 2332d7d | cf84f75 |
  | test-year run | 71e6ced | 4a499a7 | c6099df |

  The freeze order is unchanged. The settings commit still comes before the test-year commit, and `frozen_settings.yaml` is byte-identical (its `from_commit: 4ade6da` is the original id of `pre-freeze`).
- `requirements.txt` is pinned to the exact versions that produced the frozen results (pandas 3.1.2, numpy 2.5.5, scikit-learn 1.9.1 and others), so a fresh install rebuilds byte-identical. No package was added.
- `run_all.py` checks every raw file in `data_final/` against `data_final/MANIFEST.csv` (present, same row count) before step 01, and says so plainly if the zip was unpacked one folder too deep.
- `README.md` rewritten as the entry point: question, result, setup in five steps, layout, steps. The check after a rebuild is that `git status` shows no changed files.
- The planned owner labels were taken out of README and `update.md`, because they described the plan, not the work. `docs/00_project_rules.md` keeps the plan labelled as a plan. The report's contributions section must state what each person actually did.
- Course files the docs mention (`../Course Projects/project desc.pdf`, `../Python Code/`) are marked as outside the repository. They are course material and are not published.

## Dec 10: code review against the course material; White's Reality Check added

The code was reviewed again against the professor's lectures (his own decks: 1-2 foundations, 2-1 regularization and bias-variance, 3-1 ridge, 4-1 trees, 7 network design and evaluation, 9-1 unsupervised learning; plus the course decks on ensembles (4-3) and PCA (12)) and the syllabus. Nothing changes a feature, a setting, a date or a test-year number: every score file, return and result table was rebuilt byte-identical. What changed:

| Change | Why (course source) |
|---|---|
| `reality_check.csv`: White's Reality Check, the best of the four models vs the universe, and the best of the three others vs ridge, on validation and test | The syllabus lists it among the metrics; Lecture 1-2: "Count how many things you tried before you believe the one that worked." |
| Step 07 check: boosting refitted with a second random seed gives identical scores | Lecture 7: "Repeat promising configurations with several random seeds." Our boosting has no row sampling and no early stopping, so it uses no randomness; the check proves it. |
| Step 07 `--freeze` refuses to overwrite `frozen_settings.yaml` | Lecture 7: "Freeze the design before using the test set." The freeze happens once. |
| Step 01 check: no daily return of -100% or less | Steps 03, 05 and 08 compound returns as log(1 + r), which such a return would break. None exists (lowest -94%). |
| Step 09 checks read the month counts from the calendar instead of typing 45 and 117 | Project rule: no hard-coded numbers. |
| `Metrics.block_indices`: one moving-block sampler shared by the paired bootstrap and the Reality Check, with a clear error for a series shorter than one block | Same draws as before (verified identical). |
| Names: the rank correlation is the rank information coefficient (IC), the annual return is the CAGR | The syllabus's own terms. |

Reality Check results (test): best model vs the universe is boosting_pca, -1.4% a year, p = 0.98; best model vs ridge is boosting_pca, +0.7% a year, p = 0.27. On the validation years boosting vs ridge gives p = 0.052, the years the settings were tuned on, and the edge did not carry over to the test years.

Security sweep of every tracked file: no credentials, paths or emails; YAML read with `safe_load`; no `eval`, `exec` or `pickle`; the two `subprocess` calls take fixed argument lists without a shell.

## Dec 10: project rules moved into `docs/`; the decision log in our own words

- The project rules (frozen design, code rules, data findings, environment) had lived in a local notes file at the top of the folder. We moved them to `docs/00_project_rules.md`, next to the other documents, and wrote them out with the reason for each rule. The local notes file was removed from every commit with a second `git filter-branch` run (backup bundle kept outside the repository); file contents are otherwise unchanged and every output file is byte-identical. New commit ids are in the table above.
- We went through this log and rewrote the entries that read like outside notes, so each decision says what we knew at that point and why we chose as we did.
- The Tuning animation's ridge text was corrected: the validation IC improves as alpha grows, and alpha = 1000 is still light shrinkage (X'X diagonal near 4,300 to 5,600), as the step 07 section says.

## Dec 10: single-feature rank IC, and the report

- While writing the "why did the models fail" section we needed evidence, not a guess. Step 09 now scores each of the 19 features on its own: the mean monthly rank IC of the raw feature with the realised 3-month return, in train, validation and test (`outputs/tables/feature_rank_corr.csv`). Nothing is fitted and no setting changes; it reads the panel step 05 already built.
- It does look at the test years, after the fact. We kept the test column because it only describes what happened (value, small size and low risk paid in 2001 to 2011, then reversed), and it cannot change any frozen setting or result. Every other output file is byte-identical after the rerun; step 09 now has 10 checks.
- The report (`report/ML_Portfolio_Report.docx`, 10 pages plus references) takes every number from `outputs/tables` and names the file under each table and figure.

## Dec 12: what the models bet on, and the share-class gap in firm market value

- Section 6.5 of the report showed that the strongest single-feature relations of 2001 to 2011 reversed later, but not that our models relied on them. Step 09 now measures it. For each model and month it takes the rank correlation of the scores with each of the 19 scaled features and averages it per block (`outputs/tables/score_feature_exposure.csv`). It also compares those exposures with the training-period and same-block feature rank ICs (`score_exposure_summary.csv`). This works for boosting too, which has no coefficients. For ridge it also saves the coefficient of each feature at every refit (`ridge_coefficients.csv`). These come from refitting the frozen setting on the same rows, and a check requires the refits to reproduce the stored step 07 scores exactly (they match to 0.0).
- Result, test years: every model tilted toward small stocks (size exposure −0.37 to −0.46) and high earnings yield and sales-to-price (+0.30 to +0.41). Across the 19 features, the exposures have a rank correlation of 0.80 to 0.84 with the training-period feature ICs. Both main tilts reversed in the test. Ridge's size coefficient is the largest at every refit, falling from −19.8 to −9.8 (×10⁻³) without changing sign. Its earnings-yield coefficient reaches zero only in 2022. Book-to-market reversed the most but carried almost no weight in the scores. The tilts toward low share issuance, profitability and low idiosyncratic volatility paid off, which offsets much of ridge's loss, so the exposures explain boosting's negative IC better than ridge's.
- Like the single-feature table, this looks at the test years only after the fact, fits no new model and changes no setting. Every other output file is byte-identical after the rerun; step 09 now has 12 checks.
- Denis found that firm market value in step 04 sums only the share classes in our CRSP pull, which holds S&P 500 members only. Firms with a second class that is unlisted or outside the index (Nike, Visa, UPS, Hershey, Estée Lauder, Brown-Forman and about 28 more) get a value 20 to 60% too low, so their three value ratios look too cheap. This affects about 4% of stock-months.
- We did not change the frozen run: the test years run once, and replacing results after the freeze is harder to defend than the error. Instead `src/robustness_share_class.py` reruns steps 04 to 09 in its own copy (`build/robustness_share_class/`) with the frozen settings. It scales each firm's cap by Compustat cshoq × prccq ÷ our CRSP firm cap at the latest public quarter end, where that ratio is between 1.10 and 10 (`config.yaml`, `robustness.share_class`; the frozen run keeps `firm_cap: crsp`). Every frozen output stays byte-identical; the comparison is in `outputs/tables/robustness_share_class.csv`.
- Result: 4.4% of stock-months change (about 18 stocks a month, 107 stocks at least once). In those stock-months the median rank moves 6.5 percentile points for book-to-market, 10.2 for earnings yield and 6.9 for sales-to-price. Every check and all five leakage tests pass. The one exception is the step 07 check that a new validation tuning picks the frozen settings: it would pick PCA 80% for ridge + PCA and learning rate 0.05 for boosting + PCA. Test-year net returns move by at most 0.26 points (boosting + PCA 10.28% instead of 10.54%; ridge 9.78%, ridge + PCA 9.80%, boosting 9.06%; universe 12.40%). Boosting's test IC is −0.025 (t −2.10). No test comparison survives Holm, the test Reality Check p is 0.99 against the universe and 0.41 against ridge, and PCA has no reliable effect. One validation number moves: the Reality Check of the best model against ridge falls from 0.052 to 0.017, but this is the tuning block, not the test. No conclusion changes, and the report states this as a limitation with these numbers.

## Dec 12: return dispersion in each block

- The report explains part of the weak validation results by how close together the members' returns were in 2012 to 2015. Step 09 now measures it (`return_dispersion.csv`, `return_dispersion_summary.csv`). On each signal date it takes the cross-sectional standard deviation of the realised 3-month demeaned return and its percentile rank among all 297 signal dates. The validation block averages the 28th percentile (train 58th, test 50th). Every 2013 month lies between the 3rd and 37th percentile. This measures the realised returns after the fact and fits nothing. Step 09 now has 13 checks, and every other output file is byte-identical.

## Dec 12: the submitted repository

- The final report and slides are the LaTeX versions (`ML_Portfolio_Report.pdf`, `ML_Portfolio_Slides.pdf`), submitted next to the code. The earlier Word report and PowerPoint drafts, the manimgl animations for the first talk, the working status notes (`update.md`) and the editor settings left the repository; they are kept on our own computers. Nothing the pipeline reads or writes changed, and every table and figure in `outputs/` is the same as before.
- Removed what nothing used: the two notebooks (empty placeholders from the Dec 5 setup), the helpers `Splits.check_gaps` and `Splits.label_end` (never called; step 02 checks the block gaps and steps 06 and 07 use the exact `window_end`), and an unused import. A full rebuild afterwards reproduced every table, figure and score byte-identical.
