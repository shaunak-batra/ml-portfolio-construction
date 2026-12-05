"""Performance metrics. Input: a Series of monthly (or daily) returns indexed by date."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def ann_return(r, periods=12):
    return (1 + r).prod() ** (periods / len(r)) - 1


def ann_vol(r, periods=12):
    return r.std() * np.sqrt(periods)


def sharpe(r, rf=0.0, periods=12):
    ex = r - rf
    return ex.mean() / ex.std() * np.sqrt(periods)


def max_drawdown(r):
    wealth = (1 + r).cumprod()
    return (wealth / wealth.cummax() - 1).min()


def information_ratio(r, bench, periods=12):
    d = r - bench
    return d.mean() / d.std() * np.sqrt(periods)


def rank_correlation_by_date(df, score="score", target="y", date_col="date"):
    """Spearman correlation of score vs realised target, one number per date."""
    return df.groupby(date_col).apply(lambda g: spearmanr(g[score], g[target])[0])


def newey_west_tstat(x, lags=3):
    """t-stat of the mean of a time series with Newey-West (Bartlett) standard error."""
    x = pd.Series(x).dropna().values
    n = len(x)
    e = x - x.mean()
    var = (e @ e) / n
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        var += 2 * w * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(var / n))


def oos_r2(y, yhat):
    """Out-of-sample R^2 against a zero forecast (target is already demeaned)."""
    y, yhat = np.asarray(y), np.asarray(yhat)
    return 1 - ((y - yhat) ** 2).sum() / (y ** 2).sum()


def paired_block_bootstrap(a, b, block=6, n_draws=5000, seed=42):
    """Bootstrap the difference in mean return between strategy a and b (same dates).
    Returns (observed difference, share of draws below zero)."""
    rng = np.random.default_rng(seed)
    d = (np.asarray(a) - np.asarray(b))
    n = len(d)
    starts_n = int(np.ceil(n / block))
    means = np.empty(n_draws)
    for i in range(n_draws):
        starts = rng.integers(0, n - block + 1, starts_n)
        sample = np.concatenate([d[s:s + block] for s in starts])[:n]
        means[i] = sample.mean()
    return d.mean(), (means < 0).mean()
