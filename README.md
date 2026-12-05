# ML for Portfolio Construction and Trading (FRE-GY 7773)

This folder is the project root. Run every command from here. **Start with `update.md`**: current status, numbers so far, setup, and what each next step must do. Project rules are in `docs/00_project_rules.md`.

Question: do machine learning stock rankings beat simple benchmarks after trading costs, and does PCA help?
Universe: S&P 500 members on each date. Models: ridge and boosting, each with and without PCA.
Portfolio: top 20% by predicted score, equal weight, three overlapping 3-month sleeves, 10 bps cost.
Deadline: December 10 in the course plan, hard stop December 12 (see `update.md` for the working schedule).

## How to run
```
python3 -m venv .venv                      # once, creates the project's own environment
.venv/bin/pip install -r requirements.txt  # once
.venv/bin/python run_all.py                # everything, in order
.venv/bin/python run_all.py --from 3 --to 5   # only some steps
```
Always use `.venv/bin/python`, never the system Python. Each step reads files written by the step before it, so run them in order the first time.

## What each folder is for
| Folder or file | What goes in it | Why it exists |
|---|---|---|
| `config.yaml` | Every setting: dates, universe, feature list, model grids, portfolio rules, costs | One place to change a number. Code never hard-codes a setting. |
| `run_all.py` | Runs steps 01 to 09 in order | Gate G5: one command rebuilds every number. |
| `data_final/` | Parquet copies of the 17 original WRDS files, nothing cleaned (see `MANIFEST.csv`) | Never edited. If something looks wrong later, we start from here. Not on GitHub. The original gzip and zip files are backed up outside the project in `../DATA_backup`. |
| `build/interim/` | Cleaned pieces: universe, calendar, price features, fundamental features | Middle results that two steps share. Safe to delete and rebuild. |
| `build/processed/` | `panel.parquet`: the final table the models read | One table, one row per stock and date, with split label and target. |
| `src/common.py` | Paths, config loader, save/load helpers | So no step guesses a path. |
| `src/stepNN_*.py` | The nine pipeline steps (table below) | One job per file, in the order we run them. |
| `src/lib/` | Reusable functions: `splits`, `standardize`, `models`, `portfolio`, `metrics` | Logic that more than one step needs. Steps stay short. |
| `outputs/predictions/` | Model scores per stock and date | What the portfolio engine reads. |
| `outputs/tables/` | Every table in the report as CSV, plus validation results and frozen settings | Each number in the report must trace to a file here. |
| `outputs/figures/` | Every chart as PNG | Same rule. |
| `notebooks/` | Exploration and the final results view | Notebooks look and explain. They never produce numbers the scripts do not. |
| `report/` | Report draft and slides | Written from `outputs/` only. |

## The nine steps
| Step | File | Owner | What it does | Gate |
|---|---|---|---|---|
| 01 | `step01_load_and_clean_data` | Teammate with Shaunak | Clean the tables in `data_final/`, save parquet | G1 |
| 02 | `step02_build_universe` | Shaunak | Members on each date, trading calendar, data audit | G1 |
| 03 | `step03_price_features` | Shaunak | 11 price and volume features | G2 |
| 04 | `step04_fundamental_features` | Teammate | 8 accounting features with safe timing | G2 |
| 05 | `step05_targets_and_panel` | Shaunak | 3-month target, rank scaling, split labels, final panel | G2 |
| 06 | `step06_leakage_tests` | Both | Five tests that prove no future data leaks | G2 |
| 07 | `step07_train_models` | Shaunak ridge, teammate boosting | Tune on validation, refit each January, save scores | G3, G4 |
| 08 | `step08_backtest` | Teammate | Sleeves, netted trades, costs, benchmarks | G3 |
| 09 | `step09_evaluate` | Teammate (metrics), both (figures) | Metrics, bootstrap, every table and figure | G5 |

Gates: G1 raw data pulled (Wed Dec 2), G2 price features and leakage tests pass (Thu Dec 3), G3 hand check matches the engine (Fri Dec 4), G4 settings frozen and test run once (Mon Dec 7), G5 clean rebuild reproduces every number (Wed Dec 9).

## Rules we agreed
1. The test years (2016 to 2025) are run once, after the settings freeze on Dec 7.
2. A feature may use only data known on the signal day.
3. No step edits `data_final/`.
4. Every number in the report traces to a file in `outputs/`.
5. Change settings in `config.yaml`, then tell the other person.

## Data files each step writes
- `data_final/` (given): the 16 tables listed in `config.yaml` under `data.raw_files` (plus a duplicate of the membership table)
- `build/interim/`: clean_<name> for each raw file, then universe, calendar, features_price, features_fund
- `build/processed/`: panel
- `outputs/predictions/`: scores_ridge, scores_ridge_pca, scores_boosting, scores_boosting_pca

## Working together
- One person per file at a time. Pull before you start, push when you finish a step.
- Put data files on your own computer only. `.gitignore` keeps data out of GitHub.
- When a step is done, tick its checklist in the step file's top comment.
