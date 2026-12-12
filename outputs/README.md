# What is in `outputs/`

Every number and chart in the report and slides comes from a file in this folder, and every file here is written by the pipeline (`run_all.py`, steps 01 to 09) or by the share-class sensitivity run. The raw WRDS data (`data_final/`) cannot be shared under the WRDS licence, so the pipeline cannot be rerun without it. This folder is how the results can be checked without rerunning anything.

How to read it:
- **block** means train (signals Jan 2001 to Sep 2011), validation (Jan 2012 to Sep 2015) or test (Jan 2016 to Sep 2025). The test years were run once, after the settings were frozen (`tables/frozen_settings.yaml`).
- **Returns** are decimals (0.124 = 12.4%). Annual figures are compounded (CAGR). Net means after 10 bps per dollar traded.
- **Strategies:** `ridge`, `ridge_pca`, `boosting`, `boosting_pca` (the four models), `universe_ew` (equal-weighted universe, the main benchmark), `momentum_12_1`, and `crsp_vw_index` / `crsp_ew_index` (CRSP S&P 500 indexes).
- **permno** is the CRSP identifier of a stock.

## Start here

| File | What it shows | Report / slides |
|---|---|---|
| `tables/performance.csv` | Per strategy and block: annual gross and net return, volatility, Sharpe, max drawdown, information ratio vs the universe and vs ridge, turnover | Table 6, slides 12 and A1 |
| `tables/bootstrap_tests.csv` | Paired block bootstrap of monthly net return differences: mean, 95% interval, p and Holm-adjusted p | Table 7, slide A2 |
| `tables/reality_check.csv` | White's Reality Check: does the best model beat the universe / ridge once the choice of the best is accounted for? | Table 7 |
| `tables/rank_correlation.csv` | Per model and block: mean monthly rank correlation of scores with realised returns (IC), Newey-West t, share of positive months, out-of-sample R squared | Table 5, slide 11 |
| `tables/frozen_settings.yaml` | The settings chosen on validation and frozen before the test years, with the date and commit | Table 4, slide A3 |

## Tables, by pipeline step

**Data and universe (steps 01 to 02)**
| File | Contents |
|---|---|
| `step01_row_counts.csv` | Rows of every raw table before and after cleaning, and its date range |
| `step01_checks.csv` | Cleaning checks, including our rebuilt equal- and value-weighted returns against CRSP's own S&P 500 indexes (Table 2) |
| `data_audit.csv` | Per signal date: index members, how many each filter removes (financials, non-common, price below $5, short history), the final universe |
| `step02_checks.csv` | Universe and calendar checks |

**Features and target (steps 03 to 05)**
| File | Contents |
|---|---|
| `step03_feature_summary.csv`, `step04_feature_summary.csv` | Missing share and distribution of each price and accounting feature |
| `step03_missing_by_year.csv`, `step04_missing_by_year.csv` | Missing share of each feature by year |
| `step03_checks.csv`, `step04_checks.csv` | Feature checks, including the truncated-history test (no feature uses data from after the signal day) |
| `step05_target_summary.csv` | The 3-month target per block: raw, demeaned and clipped (training only) |
| `step05_checks.csv` | Panel checks, including the target against the CRSP equal-weighted index |

**Leakage tests (step 06, test 5 in step 08)**
| File | Contents |
|---|---|
| `leakage_tests.csv` | The five leakage tests, each with its value, limit and PASS |
| `leakage_test2_feature_target_corr.csv` | Each feature's same-date rank correlation with the target on training rows (largest 0.048) |
| `refit_plan.csv` | Every January refit: training rows, last label end (always before the fit date), the dates it scores |
| `random_score_test.csv` | Portfolios from 20 random scores earn the universe return before costs |

**Models (step 07)**
| File | Contents |
|---|---|
| `validation_results.csv` | All 52 settings with their validation rank correlation: the tuning |
| `proposed_settings.yaml` | The settings the tuning rule picks (the same settings as `frozen_settings.yaml`) |
| `model_fits.csv` | Every fit: model, fit date, training rows, last label end, PCA components kept |
| `pca_variance_study.csv`, `pca_loadings.csv` | Components needed for 80/90/95% of the variance at every refit; loadings of the 2012 refit |
| `shuffled_target_test.csv` | Ridge fitted on targets shuffled within each date: how large a validation correlation chance alone produces |
| `step07_checks.csv` | Model checks: no training label after the fit date, every stock scored once, seed check |

**Portfolios and evaluation (steps 08 to 09)**
| File | Contents |
|---|---|
| `backtest_returns.csv` | Every strategy's monthly gross and net return, turnover, sleeves and stocks held |
| `backtest_summary.csv` | Annual summary of the same |
| `cost_sensitivity.csv`, `breakeven_cost.csv` | Net return and Sharpe at 0 to 50 bps; the cost at which a model would match the universe (Figure 5, slide 13) |
| `decile_returns.csv`, `decile_spread.csv` | Average 3-month relative return by score decile; top minus bottom with Newey-West t (Figure 3) |
| `rank_correlation_monthly.csv` | The monthly rank correlations behind `rank_correlation.csv` |
| `feature_rank_corr.csv` | Each feature on its own as a score, per block (Table 8, slide 15) |
| `score_feature_exposure.csv`, `score_exposure_summary.csv` | What each model bet on: rank correlation of its scores with each feature, and how closely that follows the training-period relations (Table 9, slide 16) |
| `ridge_coefficients.csv` | Ridge coefficient of each feature at every refit (slide A4) |
| `return_dispersion.csv`, `return_dispersion_summary.csv` | Spread of members' 3-month returns on each date and its percentile (Section 6.1) |
| `step08_checks.csv`, `step09_checks.csv` | Backtest and evaluation checks, including a rebalance recomputed by hand |
| `hand_check_rebalance.csv` | That rebalance, stock by stock (submitted copy only, see below) |

**Sensitivity run (`src/robustness_share_class.py`)**
| File | Contents |
|---|---|
| `robustness_share_class.csv` | Frozen run against the run with the missing share classes added to firm market value: stock-months affected, returns, rank IC, tests, failed checks (Limitations) |

## Figures (`figures/`)
| File | Report |
|---|---|
| `cumulative_return_test.png`, `cumulative_return_validation.png` | Growth of $1 net of costs (Figure 4, slide 12) |
| `drawdowns_test.png` | Drawdowns, test years |
| `pca_explained_variance.png` | Explained variance of the 19 features (Figure 6) |
| `pca_vs_full_test.png` | Wealth relative to the universe with and without PCA (Figure 7, slide 14) |
| `decile_returns_test.png` | Return by score decile (Figure 3, slide 11) |
| `cost_sensitivity_test.png`, `turnover_test.png` | Net return by cost, and turnover (Figure 5, slide 13) |
| `rank_correlation_test.png` | Monthly rank correlation over the test years |

## Model scores (`predictions/`)
`scores_<model>.parquet`: one row per stock and signal date in validation and test (`date`, `permno`, `block`, `fit_date` of the refit that made it, `score`). The portfolio buys the top 20% by score. `scores_all_models.csv` holds the same four files side by side for reading without Python. These are stock-level, so they are in the submitted copy but not on the public GitHub repository; `hand_check_rebalance.csv` (stock-level CRSP returns) is treated the same way.

## Animations (`animations/`, submitted copy only)
Short videos made for the first version of the talk with manimgl (`presentation/scenes.py`, which reads every number from `outputs/tables/`): the pipeline, the split with purging and embargo, rank scaling, tuning, the three sleeves, and the test results.
