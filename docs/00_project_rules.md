# How we run this project: the rules we agreed and why

FRE-GY 7773 (Prof. Andrey Itkin), course project "Machine Learning for Portfolio Construction and Trading", 40% of the grade. Two members: Shaunak Batra and his teammate.

We wrote these rules down early because a backtest can be wrong in ways that look right. Most of them exist to stop one of three things: the future leaking into a feature, the test years being used to choose anything, or a number in the report that no file can reproduce.

## The question
Do machine learning stock rankings beat simple benchmarks after trading costs, and does PCA help?

We chose this framing because the project description says the linear baseline "is the bar the machine learning model must clear" and that a failure to clear it "is itself a finding worth reporting". So we built the study to give an honest yes or no, not to find a strategy that works.

## Where to start reading
1. `README.md`: setup, the result, the layout.
2. `docs/01_assignment_brief.md`: the assignment and how it is graded.
3. `docs/02_final_proposal.md`: the design in full (features, target, split, models, portfolio, costs, tests).
4. `docs/03_history_and_decisions.md`: why each choice was made, in the order we made them.
5. `docs/04_data_audit.md`: every raw table and every cleaning rule.
6. `update.md`: where the project stands and what is left.

When a document and an older plan disagree, `docs/` wins. Any change to the design is logged in `docs/03_history_and_decisions.md` with the reason.

## The frozen design
These settings were fixed before the test years were looked at (git tag `freeze`). Changing any of them now would turn the test years into a second validation sample.

- **Universe:** S&P 500 members on each date (daily membership table, never today's list, so delisted firms stay in), financial firms (SIC 6000 to 6999) dropped because their balance sheets make book-to-market and accruals mean something different. About 405 stocks per signal date.
- **Data window:** Jan 1996 to Dec 2025; first signal Jan 2001, so most stocks have five years of history behind the first features.
- **Split:** train Jan 2001 to Sep 2011, validation Jan 2012 to Sep 2015, test Jan 2016 to Sep 2025 (117 monthly signals), with a three-month gap between blocks so that no 3-month target crosses from one block into the next (the embargo of Lecture 1).
- **Refits:** every January, each model and its PCA are refitted using only rows whose 3-month label ended before the fit date (purging). The window expands; settings stay frozen.
- **Target:** the compounded return over the 3 months after the trade day, minus the average universe stock over the same window. We predict a return relative to the cross-section because the portfolio only needs the order of stocks, as the project description suggests. Training rows are clipped at the 1st and 99th percentile per date so a few extreme months do not steer the fit.
- **Timing:** signal on the second-to-last trading day of the month, trade at the last close, hold 3 months. The one-day gap means no feature uses the closing price we trade at.
- **Features:** 11 price and 8 fundamental features (lists in `config.yaml`), plus 10 industry dummies added after PCA so the zero-one columns do not shape the components. The 3 earnings features exist but are off by default.
- **Scaling:** each feature is ranked within its date and rescaled to -0.5..+0.5, missing = 0 (`src/lib/standardize.py`). Ranks use only the stocks of the same date, so this step cannot leak across dates.
- **Models:** ridge (alphas 0.1 to 1000) and gradient boosting (scikit-learn `HistGradientBoostingRegressor`, no early stopping, at most 8 combinations), each with and without PCA (80 / 90 / 95% of variance, chosen on validation, fitted on training rows only).
- **Portfolio:** top 20% by score, equal weight, long only; three overlapping 3-month sleeves, trades netted stock by stock, 10 bps on traded dollars (sensitivity at 0, 5, 25 and 50 bps, plus the break-even cost).
- **Benchmarks:** equal-weighted universe (main), the CRSP value-weighted index, 12-1 momentum top 20%, and ridge as the baseline model.
- **Leakage tests that had to pass before any model ran:** (1) features rebuilt from truncated history match the full-history ones, (2) the target is never a feature, (3) no training label ends after the fit date, (4) scaling and PCA use training rows only, (5) random scores earn the universe return minus costs.

## Layout
- `data_final/`: parquet copies of the raw WRDS files, uncleaned, read-only, never on GitHub (WRDS licence). File names are in `config.yaml` under `data.raw_files`.
- `src/common.py`: paths, `load_config()`, `read_raw(key)`, `save()` / `load()`, the logger.
- `src/step01 ... step09`: the pipeline, one class per file, run in order. Each file's top docstring gives the run command, inputs, outputs, when it counts as done, and the checks.
- `src/lib/`: shared helpers, one class of static methods per file: `Splits`, `Standardize`, `Models`, `Metrics`, `Portfolio`, `Plots`.
- `build/`: generated parquet (clean tables, features, the model panel). Safe to delete and rebuild.
- `outputs/`: `predictions/` (not on GitHub, stock-level), `tables/`, `figures/`, `animations/`. Every number in the report traces to a file here.
- `presentation/scenes.py`: the manimgl animations for the talk, in their own environment `.venv-anim`. They only read `outputs/tables/`.
- `notebooks/`: for looking only. They never create numbers the scripts do not.
- `run_all.py`: runs all steps; `--from N --to M` runs some.

## Rules for writing code
1. Every command runs in the project's `.venv` (see Environment).
2. Settings live in `config.yaml`. No step hard-codes a date, path, cost or feature name, so one change in one place moves the whole study.
3. A feature may use only data known on the signal day.
4. The step order is fixed, and a step reads only files that earlier steps wrote.
5. Small, plain functions; comments say why, not what.
6. Every table read or written logs its row count, which is our audit trail.
7. No row-by-row `DataFrame.apply` on the daily table (5.8 million rows): groupby and vectorised code only.
8. After the freeze nobody edits features, settings or dates.
9. The code follows the professor's course style (`../Python Code/`, `../Lecture 4/Code/random_forest.py`, course files outside the repository): one class per step file, typed and aligned class attributes (`log: Logger = Logger().log`), `__init__` stores the settings and methods do the work, `Input:` / `Output:` docstrings, an `if __name__ == '__main__':` block that calls the methods in order with a plain-prose paragraph before each call, logging through `Color.apply`, pandas rather than polars. `src/step01_load_and_clean_data.py` is the reference example.

## What the data audit found
Details are in `docs/04_data_audit.md`; the rules that shaped the code:
- Daily prices cover 1,239 permnos from 1996, including days before and after S&P 500 membership, which the momentum and volatility features need.
- 489 duplicated stock-days in the daily file and 25,358 in the monthly file: exact duplicates are dropped.
- The last daily return of a delisted stock already includes the delisting return, so we do not add `delret` again. Only 4 delistings have no return: -30% if performance-related (Shumway 1997), else 0%, applied once in step 01.
- A price of 0 on the last rows means "no price" and becomes missing; otherwise it would create a fake -100% return.
- CCM links: 3 permnos have no link; non-primary links are kept with a priority rank because dropping them loses 6 stocks.
- Compustat report dates (`rdq`) are missing for 3.4% of quarters and sometimes wrong. We use `rdq` if it is 0 to 180 days after quarter end, quarter end + 90 days if missing or before quarter end, and `rdq` itself if later than 180 days, the safe choice against look-ahead.
- Nasdaq volume is double counted before 2004; we divide by the Gao and Ritter (2010) factors in step 01.
- Our equal-weighted member return matches the CRSP equal-weighted S&P 500 index (correlation 0.999996), and our value-weighted return with lagged market cap matches the CRSP value-weighted index (10.4% a year each). Rebuilding CRSP's own indexes from our membership and our returns only works if both are right.
- Known limit: Compustat holds the latest restated numbers, not the first-reported ones. The timing is point in time; the values are not. The report says so.

## Status
- [x] Plan, structure, data pull and audit (Dec 2)
- [x] Environment, course-style logger, step files in class layout (Dec 5)
- [x] Steps 01 to 06: cleaning, universe, features, target and panel, leakage tests (Dec 5 to 10)
- [x] Step 07 tuning on validation, step 08 portfolio engine and benchmarks (Dec 10)
- [x] Settings frozen (tag `freeze`; the validation-only copy is tag `pre-freeze`), test years run once (Dec 10)
- [x] Step 09 evaluation, White's Reality Check, clean rebuild byte-identical (Dec 10)
- [x] Presentation animations, every number read from `outputs/tables` (Dec 10)
- [x] Report (10 pages plus references, each member's contributions) and 15-minute slides, in `report/` (Dec 10)
- [ ] Submit

## Planned split of work (Nov 30 plan)
Planned: Shaunak on price data and cleaning rules, universe, price features, target and split, ridge and PCA; the teammate on the WRDS pulls, fundamentals, boosting, the portfolio engine and metrics. The teammate pulled the WRDS data (Dec 2). The report's contributions section states what each of us actually did, not this plan.

## Environment
All work runs in the project's own virtual environment so nothing touches the system Python.
- Create it once: `python3.12 -m venv .venv`, then `.venv/bin/pip install -r requirements.txt` (versions pinned to the ones that produced the frozen results).
- Run everything with `.venv/bin/python`, for example `.venv/bin/python run_all.py`.
- Never install into a system or global location. A new package is agreed between us first, installed with `.venv/bin/pip`, and added to `requirements.txt`.
