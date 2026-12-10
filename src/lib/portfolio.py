"""Portfolio engine. The same rules for every model and benchmark.

Rules (docs/02_final_proposal.md, section 10)
- Each month: rank the universe by score, buy the top 20%, equal weight, long only. This is a "sleeve".
- A sleeve is held for 3 months (buy and hold: weights drift with returns). The live portfolio splits its
  money equally over the live sleeves, so one third is renewed each month (Jegadeesh and Titman 1993).
  At the start and the end of a block fewer than 3 sleeves are live; the money is split over those.
- Trades are netted stock by stock across sleeves; the cost is cost_bps on the dollars traded.
  Money left in a delisted stock is cash: it earns 0 and moving it costs nothing.
- Delistings: the daily returns (step 01) already hold the delisting return, so a sleeve's return
  includes it; after the delisting the money earns 0 until the sleeve is rebalanced.

Timing: period m runs from the close of trade day m to the close of trade day m+1 (one month).
Costs: holdings grow on gross returns; net return = gross return - cost x turnover of that month.
This keeps costs linear, so any cost level (0, 5, 10, 25, 50 bps, break-even) comes from one run.
"""
import numpy as np
import pandas as pd


class Portfolio():

    @staticmethod
    def select_top(scores, frac):
        '''
        Input: scores (DataFrame) - date, permno, score; frac (float) - share of stocks to buy
        Output: DataFrame [date, permno] of the top `frac` of each date (at least one stock; ties broken
                by permno order)
        '''
        s = scores.sort_values(['date', 'permno'])
        n = s.groupby('date')['score'].transform('size')
        k = np.maximum(1, np.round(n * frac))
        rank = s.groupby('date')['score'].rank(method='first', ascending=False)
        return s.loc[rank <= k, ['date', 'permno']].reset_index(drop=True)

    @staticmethod
    def stock_period_returns(daily, trade_dates, permnos):
        '''
        Input:
        daily (DataFrame) - permno, date, ret (clean daily table)
        trade_dates (sequence of Timestamp) - the monthly trade days, in order
        permnos (array) - the stocks, the matrix columns

        Output:
        R (array M-1 x S) - R[m] = compound return from trade day m to trade day m+1 (0 before listing and
                            after delisting)
        tradable (array M x S) - the stock has a daily row on trade day m (it can be bought or sold)
        '''
        d = daily[daily['permno'].isin(permnos)]
        days = pd.DatetimeIndex(np.sort(daily['date'].unique()))
        ret = d.pivot(index='date', columns='permno', values='ret').reindex(index=days, columns=permnos)
        present = d.assign(one=1.0).pivot(index='date', columns='permno', values='one') \
                   .reindex(index=days, columns=permnos).notna().to_numpy()
        cum = np.cumsum(np.log1p(ret.fillna(0.0).to_numpy()), axis=0)
        pos = days.get_indexer(pd.DatetimeIndex(trade_dates))
        c = cum[pos]
        return np.expm1(c[1:] - c[:-1]), present[pos]

    @staticmethod
    def run_sleeves(picks, R, tradable, n_sleeves):
        '''
        Input:
        picks (list of int arrays, length M) - column positions bought in month m (None: no sleeve that month)
        R (array M-1 x S), tradable (array M x S) - from stock_period_returns
        n_sleeves (int) - months a sleeve is held

        Output: DataFrame, one row per period m that holds money:
            m, gross (return), turnover (dollars traded / portfolio value, buys plus sells), n_sleeves,
            n_stocks, weight_sum (target weights summed: must be 1)
        '''
        S = R.shape[1]
        sleeves = {}                    # month formed -> dollars held per stock
        held = np.zeros(S)              # dollars per stock before the trade
        value = 1.0
        rows = []
        for m in range(R.shape[0]):
            sleeves = {s: h for s, h in sleeves.items() if m - s < n_sleeves}
            if picks[m] is not None:
                idx = picks[m][tradable[m, picks[m]]]
                if len(idx):
                    new = np.zeros(S)
                    new[idx] = 1.0
                    sleeves[m] = new
            if not sleeves:
                continue

            # each live sleeve gets an equal share of the money, keeping its own drifted weights
            k = len(sleeves)
            sleeves = {s: h / h.sum() * value / k for s, h in sleeves.items()}
            target = sum(sleeves.values())
            trade = np.abs(target - held)
            trade[~tradable[m]] = 0.0                       # cash left by a delisted stock moves for free
            turnover = trade.sum() / value

            sleeves = {s: h * (1 + R[m]) for s, h in sleeves.items()}
            held = sum(sleeves.values())
            end_value = held.sum()
            rows.append({'m': m, 'gross': end_value / value - 1, 'turnover': turnover, 'n_sleeves': k,
                         'n_stocks': int((target > 0).sum()), 'weight_sum': target.sum() / value})
            value = end_value
        return pd.DataFrame(rows)

    @staticmethod
    def apply_costs(result, cost_bps):
        '''Net monthly return at a cost level: gross - cost_bps / 10,000 x turnover.'''
        return result['gross'] - cost_bps / 1e4 * result['turnover']

    @staticmethod
    def index_period_returns(index_daily, trade_dates):
        '''Compound a daily index (date, ret) between consecutive trade days. Output: array M-1.'''
        s = index_daily.set_index('date')['ret'].sort_index()
        cum = np.log1p(s.fillna(0.0)).cumsum()
        c = cum.reindex(pd.DatetimeIndex(trade_dates)).to_numpy()
        return np.expm1(c[1:] - c[:-1])
