"""Performance metrics. Input: a Series of monthly returns indexed by date (periods = 12 a year)."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


class Metrics():

    @staticmethod
    def ann_return(r, periods=12):
        '''Compound annual return.'''
        return (1 + r).prod() ** (periods / len(r)) - 1

    @staticmethod
    def ann_vol(r, periods=12):
        '''Annualized volatility.'''
        return r.std() * np.sqrt(periods)

    @staticmethod
    def sharpe(r, rf=0.0, periods=12):
        '''Annualized Sharpe ratio of the return in excess of rf (a number or a Series on the same dates).'''
        ex = r - rf
        return ex.mean() / ex.std() * np.sqrt(periods)

    @staticmethod
    def max_drawdown(r):
        '''Largest fall from a previous peak of cumulative wealth (negative number).'''
        wealth = (1 + r).cumprod()
        return (wealth / wealth.cummax() - 1).min()

    @staticmethod
    def information_ratio(r, bench, periods=12):
        '''Annualized mean of the return over the benchmark divided by its volatility.'''
        d = r - bench
        return d.mean() / d.std() * np.sqrt(periods)

    @staticmethod
    def rank_correlation_by_date(df, score='score', target='y', date_col='date'):
        '''Spearman correlation of score vs realised target, one number per date.'''
        return df.groupby(date_col).apply(lambda g: spearmanr(g[score], g[target])[0])

    @staticmethod
    def newey_west_tstat(x, lags=3):
        '''t-stat of the mean of a time series with a Newey-West (Bartlett) standard error.'''
        x = pd.Series(x).dropna().values
        n = len(x)
        e = x - x.mean()
        var = (e @ e) / n
        for k in range(1, lags + 1):
            w = 1 - k / (lags + 1)
            var += 2 * w * (e[k:] @ e[:-k]) / n
        return float(x.mean() / np.sqrt(var / n))

    @staticmethod
    def oos_r2(y, yhat):
        '''Out-of-sample R squared against a zero forecast (the target is already demeaned).'''
        y, yhat = np.asarray(y), np.asarray(yhat)
        return 1 - ((y - yhat) ** 2).sum() / (y ** 2).sum()

    @staticmethod
    def block_indices(n, block, n_draws, rng):
        '''
        Moving-block bootstrap: each draw strings together random blocks of `block` consecutive months and cuts
        the result to n months, so the autocorrelation inside a block is kept.
        Output: int array (n_draws x n) of row positions
        '''
        if n < block:
            raise ValueError(f'{n} months is shorter than one bootstrap block of {block} months')
        starts = rng.integers(0, n - block + 1, (n_draws, int(np.ceil(n / block))))
        return (starts[:, :, None] + np.arange(block)).reshape(n_draws, -1)[:, :n]

    @staticmethod
    def paired_block_bootstrap(a, b, block=6, n_draws=5000, seed=42):
        '''
        Bootstrap the difference in mean return between strategy a and b (same dates), resampling
        blocks of `block` months to keep autocorrelation.
        Output: (observed mean difference, share of draws below zero, 2.5% and 97.5% percentiles of the draws)
        '''
        d = (np.asarray(a) - np.asarray(b))
        idx = Metrics.block_indices(len(d), block, n_draws, np.random.default_rng(seed))
        means = d[idx].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        return d.mean(), (means < 0).mean(), lo, hi

    @staticmethod
    def reality_check(strategies, bench, block=6, n_draws=5000, seed=42):
        '''
        White's (2000) Reality Check for data snooping. Null hypothesis: no strategy in the set beats the
        benchmark. The statistic is the best mean excess return, scaled by sqrt(n); the bootstrap recentres every
        strategy's excess return at zero (the null) and records the best of the set in each draw, so the p-value
        accounts for having picked the best of several strategies. Moving blocks as in paired_block_bootstrap.
        Input: strategies (DataFrame, dates x strategies), bench (Series, same dates)
        Output: (name of the best strategy, its mean monthly excess return, p-value)
        '''
        d = strategies.sub(bench, axis=0).to_numpy()
        n = len(d)
        mean = d.mean(axis=0)
        stat = np.sqrt(n) * mean.max()
        idx = Metrics.block_indices(n, block, n_draws, np.random.default_rng(seed))
        boot = np.sqrt(n) * (d[idx].mean(axis=1) - mean).max(axis=1)
        return strategies.columns[int(mean.argmax())], float(mean.max()), float((boot >= stat).mean())
