# 01. The assignment brief (summary of `project desc.pdf`)

Source: the course project description from Prof. Andrey Itkin, FRE-GY 7773. The original is `project desc.pdf` in the project root. This file restates it so the requirements and grading criteria are easy to check against. When this summary and the PDF disagree, the PDF wins.

Title: Course Project, Machine Learning for Portfolio Construction and Trading. Worth 40% of the course grade. Final deadline December 10, 2026.

## What the project is
A cross-sectional stock selection study with two parts.
1. Prediction. Use features that describe each stock to predict a future quantity (for example its return over the next period).
2. Construction. Turn the predictions into portfolios, trade them through history, and measure whether the machine learning approach improves risk-adjusted performance after trading costs.

At each rebalance date we look across the whole universe at once. Stock i, period t. Features x(i,t) are known at the end of period t. The target y(i,t+1) lies in the future.

## Hard requirements
- State the prediction target and explain why it fits a portfolio we would actually trade. A ranking or an excess return is often more stable than a raw return.
- At least two models: a simple linear baseline (the bar to clear, not a formality) and at least one flexible model (gradient boosting, random forest or neural network). If the flexible model cannot beat the linear one out of sample, that is itself a finding to report.
- Data: a cross-section over several market cycles. The brief suggests the constituents of a broad index such as the S&P 500 at monthly frequency. If a data file is provided, use it.
- Survivorship bias must be addressed: define the universe as of each past date, including stocks that later disappeared, and state clearly what we did.
- Point-in-time fundamentals: a valuation ratio must use figures that were public on that date, not later restated ones. Lag fundamentals by a realistic reporting delay.
- Look-ahead bias is a graded requirement. Every feature for stock i on date t may use only information available on or before t. The target must never appear, in any disguised form, among the features.
- Features must include at least: momentum, moving-average signals, volatility, volume or turnover, valuation ratios (book-to-market or earnings yield), and market or sector factor exposure. Each choice needs an economic justification in the report. Extra features are allowed if they have a rationale and respect the look-ahead rule.
- Standardize features across the cross-section on each date (rank or z-score within the date).
- Dimensionality reduction study: apply PCA (or similar) to the standardized features, fit on the training period only, report how many components are kept and how much variance they explain, and compare a model on the reduced features against the same model on the full feature set. Measure, do not assume.
- Portfolios: sort stocks by predicted target on each rebalance date and form portfolios from the sorted groups (long the top group, optionally short the bottom). Same construction rules and the same weighting for every strategy compared. Equal weighting is a clean default.
- Backtest out of sample, with turnover and transaction costs.
- Metrics on the test period for every strategy: annualized return, annualized volatility, Sharpe ratio, maximum drawdown, information ratio against a passive benchmark (equal-weighted universe or market index), cumulative return chart, turnover and the effect of transaction costs. Compare every strategy against the passive benchmark and against the linear baseline.
- Chronological split with a training period and a later test period. The test period must never influence anything we fit. Tune the flexible model on training and validation data from the past only.

## The eight tasks, in order
1. Assemble the data and define the universe (universe, frequency, sample period, survivorship bias, point-in-time fundamentals, chronological split).
2. Build the feature set, standardize across the cross-section each date, confirm no look-ahead, define and justify the target.
3. Fit the baseline linear model.
4. Fit the machine learning model, tuned on past data only.
5. Study dimensionality reduction (PCA fit on training only).
6. Construct portfolios from predictions with identical rules for baseline and ML model.
7. Backtest out of sample with turnover and costs, against sensible benchmarks.
8. Compare and conclude, honestly, including what did not work.

## Deliverables
- Code: a clean, runnable script or notebook that reproduces every result from the raw data, end to end.
- Report: about ten pages excluding figures. It covers the universe and data handling, features and their economic motivation, target and models, the dimensionality reduction study, portfolio construction, and out-of-sample results.
- Results: the key tables and figures, including a performance summary for each strategy, the cumulative return chart, and the comparison of full and reduced feature sets against the benchmarks.

## How it is graded
- Correct, leak-free feature construction with clear economic motivation and proper cross-sectional standardization.
- Sound handling of survivorship bias and point-in-time fundamentals.
- A working supervised learning setup with a linear baseline and at least one machine learning model.
- A dimensionality reduction study comparing reduced and full feature sets.
- A fair out-of-sample backtest with risk-adjusted metrics, benchmarks and trading costs.
- Honest reporting, including results that did not work, and a clear final judgment.
- Clarity and reproducibility of code and report.

## Where our plan answers each requirement
| Requirement | Our answer | Where |
|---|---|---|
| Universe, survivorship | S&P 500 members on each date, delisted stocks stay in | `02_final_proposal.md` section 2 |
| Point-in-time fundamentals | Usable the day after the report date (or quarter end plus 90 days if missing) | section 5 |
| Features | 19 core plus 3 optional, covering every category the brief lists | section 5 |
| Standardization | Rank within each date, rescale to -0.5 to +0.5 | section 7 |
| Linear baseline, flexible model | Ridge and gradient boosting | section 9 |
| PCA study | Each model with and without PCA, 80/90/95% variance chosen on validation | section 9 |
| Portfolio | Top 20% by score, equal weight, long only, three overlapping sleeves | section 10 |
| Costs | 10 basis points base, sensitivity 0/5/25/50, break-even cost | section 10 |
| Leak-free | Five automatic tests | section 13 |
| Honest reporting | Report negative results, cut order, bootstrap on small gaps | sections 12 and 16 |
