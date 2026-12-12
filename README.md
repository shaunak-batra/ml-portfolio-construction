# Machine Learning for Portfolio Construction and Trading (FRE-GY 7773)

**Question:** do machine learning stock rankings beat simple benchmarks after trading costs, and does PCA help?

- **Universe:** S&P 500 members on each date, financials dropped (about 405 stocks).
- **Models:** ridge and gradient boosting, each with and without PCA. Every model is refit each January using only labels that had already ended.
- **Portfolio:** top 20% by predicted 3-month return, equal weight, long only, three overlapping 3-month sleeves, 10 bps cost on traded dollars.
- **Split:**
  - Train: Jan 2001 to Sep 2011.
  - Validation: Jan 2012 to Sep 2015.
  - Test: Jan 2016 to Sep 2025, run once after the settings were frozen (git tag `freeze`).

## Result (test years, net of 10 bps; `outputs/tables/performance.csv`)

| Strategy | Net return / yr | Sharpe | Max drawdown | IR vs equal-weighted universe |
|---|---|---|---|---|
| S&P 500 value-weighted (CRSP) | 15.6% | 0.90 | −23.7% | +0.51 |
| Equal-weighted universe (main benchmark) | 12.4% | 0.67 | −26.1% | – |
| 12-1 momentum, top 20% | 12.4% | 0.68 | −21.3% | −0.01 |
| Boosting + PCA | 10.5% | 0.53 | −29.8% | −0.33 |
| Ridge + PCA | 9.8% | 0.49 | −30.0% | −0.44 |
| Ridge (baseline model) | 9.8% | 0.49 | −29.5% | −0.50 |
| Boosting | 9.2% | 0.46 | −30.2% | −0.52 |

- **No model beats the benchmark.** Every model trails the equal-weighted universe even before costs, so there is no break-even cost.
- **The differences are noise.** A block bootstrap with a Holm adjustment finds no significant difference for:
  - boosting vs ridge;
  - PCA vs no PCA;
  - any model vs the benchmark.
- **Where to find more:** the full tables are in `outputs/tables/`, the figures in `outputs/figures/`, and the presentation videos in `outputs/animations/`.

## Set up and rebuild every number

Tested on macOS with Python 3.12. The whole run takes about 2 minutes and needs about 4 GB of free memory.

1. **Clone the repository**
   ```
   git clone https://github.com/shaunak-batra/ml-portfolio-construction.git
   cd ml-portfolio-construction
   ```
2. **Create the project's own environment.** Nothing is installed into your system Python. The versions in `requirements.txt` are pinned on purpose.
   ```
   python3.12 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```
   On Windows, use `.venv\Scripts\python` wherever this README says `.venv/bin/python`. In VS Code, the workspace setting already selects `.venv` for the terminal and the notebooks.
3. **Add the data.** It is not on GitHub, because of the WRDS licence.
   - Unzip `data_final.zip` (shared on Google Drive) so that the folder `data_final/` sits directly in the project root, next to `config.yaml`:
     ```
     data_final/MANIFEST.csv
     data_final/README.txt
     data_final/crsp_daily_sp500_1996_2025.parquet   ... 17 parquet files in all
     ```
   - If the unzip produced `data_final/data_final/`, move the inner files up one level.
   - Never edit these files.
4. **Run everything**
   ```
   .venv/bin/python run_all.py                  # steps 01 to 09
   .venv/bin/python run_all.py --from 7 --to 9  # only some steps
   ```
   - Before step 01, `run_all.py` checks every raw file against `data_final/MANIFEST.csv`.
   - Each step runs its own checks, and the run stops at the first failure.
   - Step 06 holds the leakage tests.
5. **Check the result.**
   - Run `git status`. It should list no changed files: the rebuild writes every table, score and figure byte-identical to the committed ones.
   - Logs go to `log/`, which is not committed.

## Layout

| Path | What it holds |
|---|---|
| `config.yaml` | Every setting: dates, universe rules, features, model grids, portfolio rules, costs. No step hard-codes a setting. |
| `run_all.py` | Runs steps 01 to 09 in order and stops at the first failed check. |
| `src/stepNN_*.py` | The nine steps, one class each. Each file's top docstring gives its inputs, outputs and checks. |
| `src/robustness_share_class.py` | The share-class sensitivity run (see below). Not part of `run_all.py`. |
| `src/lib/` | Shared helpers: `splits`, `standardize`, `models`, `metrics`, `portfolio`, `plots`. |
| `src/common.py`, `src/utils/logger.py` | Paths, config loader, parquet helpers, and the course logger. |
| `data_final/` | Raw WRDS tables as parquet, uncleaned and read-only. Not in git. |
| `build/` | Cleaned tables, features and the model panel. Not in git; rebuilt by steps 01 to 05. |
| `outputs/predictions/` | Model scores per stock and date. Not in git (stock-level); rebuilt by step 07. |
| `outputs/tables/`, `outputs/figures/` | Every number and chart for the report. `frozen_settings.yaml` holds the frozen model settings. |
| `outputs/animations/`, `presentation/` | Videos for the talk and the manimgl scenes that render them. See below. |
| `notebooks/` | For looking only. They never produce numbers the scripts do not. |
| `docs/` | Assignment brief, design, decision log, data audit and the plan PDF. |
| `update.md` | Status, every number so far, and what is left. |
| `docs/00_project_rules.md` | The rules we agreed and why: frozen design, code style, data rules. |

## The nine steps

| Step | File | What it does |
|---|---|---|
| 01 | `step01_load_and_clean_data` | Cleans the raw tables: duplicates, zero prices, delisting returns, Nasdaq volume, report dates, links. |
| 02 | `step02_build_universe` | Members on each date, signal and trade calendar, data audit. |
| 03 | `step03_price_features` | 11 price and volume features. |
| 04 | `step04_fundamental_features` | 8 accounting features, each used only after its report date. |
| 05 | `step05_targets_and_panel` | 3-month target, rank scaling, split labels, the model panel. |
| 06 | `step06_leakage_tests` | Leakage tests 1 to 4. Test 5 (random scores) runs in step 08. |
| 07 | `step07_train_models` | Tunes on validation, refits each January, writes the scores. |
| 08 | `step08_backtest` | Sleeves, netted trades, costs, benchmarks, hand-checked rebalance. |
| 09 | `step09_evaluate` | Performance, cost sensitivity, rank correlation, deciles, bootstrap, score exposures, return dispersion, figures. |

## Sensitivity run: share classes missing from firm market value

Our daily file holds only S&P 500 share classes, so a firm whose other class is unlisted or outside the index gets too small a market value in step 04. The frozen run keeps this. A separate script measures what it cost:
```
.venv/bin/python -m src.robustness_share_class    # after run_all.py, about 10 minutes
```
- It copies the code and build files into `build/robustness_share_class/` (not in git).
- In that copy it scales the firm market value by Compustat shares × price at the latest public quarter end, then reruns steps 04 to 09 with the frozen settings.
- It writes one table, `outputs/tables/robustness_share_class.csv`, with both runs side by side. No other output changes.

## Presentation animations (optional, separate environment)

The videos in `outputs/animations/` were made with [manimgl](https://github.com/3b1b/manim) and read their numbers only from `outputs/tables/`. They use their own environment, so the pipeline's `requirements.txt` stays small:
```
python3.12 -m venv .venv-anim
.venv-anim/bin/pip install -r presentation/requirements-anim.txt
```
The render command is in the docstring of `presentation/scenes.py`.

## Rules
1. **The test years run once.** That was done with the frozen settings (tag `freeze`). Nothing about features, settings or dates changes after it.
2. **No look-ahead.** A feature uses only data known on the signal day.
3. **Settings live in `config.yaml`.** Every number in the report traces to a file in `outputs/`.
4. **Never commit WRDS data or stock-level rows.** `.gitignore` keeps out `data_final/`, `build/`, `outputs/predictions/` and `outputs/tables/hand_check_rebalance.csv`.
