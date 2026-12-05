"""Portfolio engine (owner: teammate). Same rules for every model.

Rules from the plan
- Each month: rank eligible stocks by score, buy the top 20%, equal weight, long only.
- Hold each purchase (a "sleeve") for 3 months. Live portfolio = average of the 3 newest sleeves.
- Net the trades stock by stock, then charge cost_bps on the dollars traded.
- If a stock delists inside the window, use its CRSP delisting return, or -30% if that is missing
  and the delisting was performance related. Proceeds sit in cash for the rest of the window.
"""
import numpy as np
import pandas as pd


def select_top(scores, frac):
    """scores: DataFrame [date, permno, score]. Returns [date, permno, weight] with equal weights
    on the top `frac` of each date."""
    out = []
    for dt, g in scores.groupby("date"):
        k = max(1, int(round(len(g) * frac)))
        top = g.nlargest(k, "score")[["date", "permno"]].copy()
        top["weight"] = 1.0 / k
        out.append(top)
    return pd.concat(out, ignore_index=True)


def build_sleeves(selection, n_sleeves):
    """TODO: combine the newest n_sleeves selections into target weights per date
    (each sleeve gets 1/n_sleeves of the portfolio)."""
    raise NotImplementedError


def net_trades(target_weights):
    """TODO: turn target weights over time into trades per stock (difference of weights)."""
    raise NotImplementedError


def apply_costs(gross_returns, trades, cost_bps):
    """TODO: subtract cost_bps x traded dollars from each period's return. Also return turnover."""
    raise NotImplementedError


def stock_window_returns(daily, delist, entry_dates, horizon_months, delist_ret=-0.30):
    """TODO: compound daily returns from the trade day for 3 months, handling delistings."""
    raise NotImplementedError
