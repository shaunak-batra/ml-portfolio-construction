"""
STEP 08: turn scores into portfolios and monthly returns, with trading costs, for every strategy

Run:      .venv/bin/python -m src.step08_backtest        (under a minute)
Inputs:   build/processed/panel.parquet, build/interim/calendar, clean_crsp_daily, clean_index_ew, clean_index_vw,
          outputs/predictions/scores_<model>.parquet (step 07; the models are added when these files exist)
Outputs:  outputs/tables/backtest_returns.csv    one row per strategy, block and month: gross and net return,
                                                 turnover, live sleeves, stocks held
          outputs/tables/backtest_summary.csv    per strategy and block: annual gross and net return, turnover
          outputs/tables/random_score_test.csv   leakage test 5: one row per random seed and block
          outputs/tables/hand_check_rebalance.csv one rebalance stock by stock, to check by hand
          outputs/tables/step08_checks.csv       every check, its value, its limit, pass or fail
          outputs/tables/leakage_tests.csv       the test 5 line is filled in
Done when: every check passes, including leakage test 5 and the independent hand recomputation.

Strategies (the same engine and rules for all: src/lib/portfolio.Portfolio)
    universe_ew        every universe stock, equal weight, 3 sleeves: the main passive benchmark
    momentum_12_1      top 20% by 12-1 momentum: the simple-rule benchmark
    crsp_ew_index      CRSP equal-weighted S&P 500 index over the same months (no costs, reference)
    crsp_vw_index      CRSP value-weighted S&P 500 index over the same months (no costs, the market)
    <model>            top 20% by each model's score, for every file in outputs/predictions/
    Blocks are run separately (train, validation, test), so no sleeve crosses from one block into the next.
    Model scores exist only for validation and test.

Costs: net return = gross return - cost x turnover (turnover counts buys and sells). The base cost is
portfolio.cost_bps; step 09 applies the other cost levels and the break-even cost to the same runs.
"""
import numpy as np
import pandas as pd

from src.common import INTERIM, PRED, PROCESSED, TABLES, clean_name, load, load_config
from src.lib.metrics import Metrics
from src.lib.portfolio import Portfolio
from src.utils.logger import Logger, Color


class Backtester():
    log:        Logger          = Logger().log
    cfg:        dict            = None      # config.yaml
    port:       dict            = None      # config.yaml -> portfolio
    panel:      pd.DataFrame    = None      # date, permno, split, mom_12_1
    calendar:   pd.DataFrame    = None
    daily:      pd.DataFrame    = None      # permno, date, ret
    trades:     pd.DatetimeIndex = None     # the monthly trade days, one per calendar row
    month:      pd.Series       = None      # signal date -> month position m in the calendar
    permnos:   np.ndarray      = None      # matrix columns: every universe stock
    R:          np.ndarray      = None      # stock returns between trade days (months x stocks)
    tradable:   np.ndarray      = None      # the stock trades on that trade day
    results:    list            = None      # one DataFrame per strategy and block
    returns:    pd.DataFrame    = None      # all results in one table (backtest_returns.csv)
    checks:    list            = None

    def __init__(self):
        self.cfg = load_config()
        self.port = self.cfg['portfolio']
        self.results, self.checks = [], []
        TABLES.mkdir(parents=True, exist_ok=True)

    def load_inputs(self):
        '''Read the panel, the calendar and the daily returns; build the stock return matrix between trade days.'''
        self.panel = load(PROCESSED, 'panel.parquet')[['date', 'permno', 'split', 'mom_12_1']]
        self.calendar = load(INTERIM, 'calendar.parquet')
        self.daily = load(INTERIM, clean_name('crsp_daily', self.cfg))[['permno', 'date', 'ret']]
        self.trades = pd.DatetimeIndex(self.calendar['trade_date'])
        self.permnos = np.sort(self.panel['permno'].unique())
        self.R, self.tradable = Portfolio.stock_period_returns(self.daily, self.trades, self.permnos)
        self.month = pd.Series(np.arange(len(self.calendar)), index=self.calendar['signal_date'])
        self.log.info(Color.apply(f'return matrix: {self.R.shape[0]} months x {self.R.shape[1]} stocks', Color.BLUE))

    # ------------------------------------------------------------------ engine runs

    def picks(self, scores, frac):
        '''
        Input: scores (DataFrame) - date, permno, score (one block); frac (float)
        Output: list over months: column positions bought that month, None when there is no sleeve
        '''
        chosen = Portfolio.select_top(scores, frac)
        col = pd.Series(np.arange(len(self.permnos)), index=self.permnos)
        out = [None] * self.R.shape[0]
        for d, g in chosen.groupby('date'):
            out[int(self.month[d])] = col[g['permno']].to_numpy()
        return out

    def run(self, name, scores, block, frac=None, keep=True):
        '''
        Run one strategy on one block. Output: DataFrame of monthly results (also kept for saving)
        '''
        frac = self.port['top_fraction'] if frac is None else frac
        res = Portfolio.run_sleeves(self.picks(scores, frac), self.R, self.tradable, self.port['n_sleeves'])
        res['start'] = self.trades[res['m']]
        res['date'] = self.trades[res['m'] + 1]
        res['net'] = Portfolio.apply_costs(res, self.port['cost_bps'])
        res.insert(0, 'block', block)
        res.insert(0, 'strategy', name)
        if keep:
            self.results.append(res)
        return res

    def block_scores(self, block, score_col=None, constant=False):
        '''
        Input: block (str) - train, validation or test; score_col (str) - panel column used as the score;
               constant (bool) - every stock gets the same score (used with frac=1.0 for the universe)
        Output: DataFrame [date, permno, score] of the universe stocks in that block
        '''
        p =self.panel[self.panel['split'] == block]
        score = 0.0 if constant else p[score_col]
        return pd.DataFrame({'date': p['date'], 'permno': p['permno'], 'score': score})

    def run_benchmarks(self):
        '''Equal-weighted universe, 12-1 momentum and the two CRSP indexes, on train, validation and test.'''
        ew_idx = load(INTERIM, clean_name('index_ew', self.cfg))
        vw_idx = load(INTERIM, clean_name('index_vw', self.cfg))
        idx = {'crsp_ew_index': Portfolio.index_period_returns(ew_idx, self.trades),
               'crsp_vw_index': Portfolio.index_period_returns(vw_idx, self.trades)}
        for block in ['train', 'validation', 'test']:
            ew = self.run('universe_ew', self.block_scores(block, constant=True), block, frac=1.0)
            self.run('momentum_12_1', self.block_scores(block, 'mom_12_1'), block)
            for name, r in idx.items():
                self.results.append(pd.DataFrame({'strategy': name, 'block': block, 'm': ew['m'], 'gross': r[ew['m']],
                                                  'turnover': 0.0, 'n_sleeves': np.nan, 'n_stocks': np.nan,
                                                  'weight_sum': np.nan, 'start': ew['start'], 'date': ew['date'],
                                                  'net': r[ew['m']]}))
            self.log.info(Color.apply(f'benchmarks run on {block}', Color.BLUE))

    def run_models(self):
        '''Every outputs/predictions/scores_<model>.parquet, on each block its dates belong to.'''
        files = sorted(PRED.glob('scores_*.parquet'))
        if not files:
            self.log.info(Color.apply('no model scores yet (step 07): only benchmarks are run', Color.YELLOW))
        for f in files:
            name = f.stem.replace('scores_', '')
            s = pd.read_parquet(f)[['date', 'permno', 'score']]
            s = s.merge(self.panel[['date', 'permno', 'split']], on=['date', 'permno'])
            for block, g in s.groupby('split'):
                self.run(name, g[['date', 'permno', 'score']], block)
            self.log.info(Color.apply(f'model {name} run on {sorted(s["split"].unique())}', Color.BLUE))

    # ------------------------------------------------------------------ leakage test 5

    def random_score_test(self):
        '''
        Leakage test 5: portfolios built from random scores must earn about the equal-weighted universe
        return before costs (picking at random has no edge), and their net return is that minus the cost of
        their turnover. Compares the mean monthly gross return x 12 over the seeds with the universe.
        Output: DataFrame, one row per seed and block; the largest difference per block
        '''
        rows = []
        for block in ['train', 'validation', 'test']:
            base = self.block_scores(block, constant=True)
            ew = [r for r in self.results if r['strategy'].iloc[0] == 'universe_ew' and r['block'].iloc[0] == block][0]
            for seed in range(self.port['random_seeds']):
                rng = np.random.default_rng(seed)
                res = self.run('random', base.assign(score=rng.random(len(base))), block, keep=False)
                rows.append({'block': block, 'seed': seed, 'months': len(res),
                             'mean_gross_x12': res['gross'].mean() * 12, 'mean_net_x12': res['net'].mean() * 12,
                             'universe_gross_x12': ew['gross'].mean() * 12, 'turnover_per_month': res['turnover'].mean()})
        out = pd.DataFrame(rows)
        out.round(6).to_csv(TABLES / 'random_score_test.csv', index=False)
        summ = out.groupby('block')[['mean_gross_x12', 'universe_gross_x12', 'mean_net_x12', 'turnover_per_month']].mean()
        summ['diff'] = summ['mean_gross_x12'] - summ['universe_gross_x12']
        self.log.info(Color.apply('random scores vs universe (annual, averaged over seeds):\n' + summ.round(4).to_string(), Color.BLUE))
        return summ

    # ------------------------------------------------------------------ hand check

    def hand_check(self, block='validation'):
        '''
        Recompute the momentum portfolio of one block with a separate, plain loop: dollars per stock in
        dictionaries, each stock's monthly return compounded straight from its daily rows. Must give the
        same monthly gross returns and turnover as the engine. Also writes one rebalance, stock by stock,
        to hand_check_rebalance.csv so it can be followed in a spreadsheet.
        Output: largest absolute difference in gross return and in turnover
        '''
        engine = [r for r in self.results if r['strategy'].iloc[0] == 'momentum_12_1' and r['block'].iloc[0] == block][0]
        chosen = Portfolio.select_top(self.block_scores(block, 'mom_12_1'), self.port['top_fraction'])
        by_month = {int(self.month[d]): list(g['permno']) for d, g in chosen.groupby('date')}
        daily = self.daily[self.daily['permno'].isin(chosen['permno'].unique())]
        by_stock = {p: g.set_index('date')['ret'] for p, g in daily.groupby('permno')}

        def trades_on(p, day):
            return day in by_stock[p].index

        def period_ret(p, m):
            r = by_stock[p]
            r = r[(r.index > self.trades[m]) & (r.index <= self.trades[m + 1])]
            return float((1 + r.fillna(0.0)).prod() - 1)

        n_sl = self.port['n_sleeves']
        sleeves, held, value, out, detail = {}, {}, 1.0, [], None
        first = min(by_month)
        for m in range(first, max(by_month) + n_sl):
            sleeves = {s: h for s, h in sleeves.items() if m - s < n_sl}
            if m in by_month:
                buy = [p for p in by_month[m] if trades_on(p, self.trades[m])]
                sleeves[m] = {p: 1.0 for p in buy}
            k = len(sleeves)
            for s in sleeves:
                tot = sum(sleeves[s].values())
                sleeves[s] = {p: v / tot * value / k for p, v in sleeves[s].items()}
            target = {}
            for h in sleeves.values():
                for p, v in h.items():
                    target[p] = target.get(p, 0.0) + v
            traded = 0.0
            for p in set(target) | set(held):
                if trades_on(p, self.trades[m]):
                    traded += abs(target.get(p, 0.0) - held.get(p, 0.0))
            rets = {p: period_ret(p, m) for p in target}
            if m == first + n_sl:                       # the first month with three live sleeves
                detail = pd.DataFrame({'permno': sorted(set(target) | set(held))})
                detail['weight_before'] = detail['permno'].map(lambda p: held.get(p, 0.0) / value)
                detail['weight_after'] = detail['permno'].map(lambda p: target.get(p, 0.0) / value)
                detail['trade'] = detail['weight_after'] - detail['weight_before']
                detail['month_return'] = detail['permno'].map(lambda p: rets.get(p, 0.0))
                detail['contribution'] = detail['weight_after'] * detail['month_return']
                detail.insert(0, 'trade_date', self.trades[m].date())
            sleeves = {s: {p: v * (1 + rets[p]) for p, v in h.items()} for s, h in sleeves.items()}
            held = {}
            for h in sleeves.values():
                for p, v in h.items():
                    held[p] = held.get(p, 0.0) + v
            end = sum(held.values())
            out.append({'m': m, 'gross': end / value - 1, 'turnover': traded / value})
            value = end
        detail.round(8).to_csv(TABLES / 'hand_check_rebalance.csv', index=False)
        mine = pd.DataFrame(out).merge(engine[['m', 'gross', 'turnover']], on='m', suffixes=('_hand', '_engine'))
        return (mine['gross_hand'] - mine['gross_engine']).abs().max(), \
               (mine['turnover_hand'] - mine['turnover_engine']).abs().max(), len(mine), len(engine)

    # ------------------------------------------------------------------ outputs and checks

    def save(self):
        '''Output: backtest_returns.csv and backtest_summary.csv'''
        res = pd.concat(self.results, ignore_index=True)
        cols = ['strategy', 'block', 'start', 'date', 'gross', 'net', 'turnover', 'n_sleeves', 'n_stocks']
        res[cols].to_csv(TABLES / 'backtest_returns.csv', index=False)
        summ = res.groupby(['strategy', 'block']).apply(lambda g: pd.Series({
            'months': len(g), 'first': g['date'].min().date(), 'last': g['date'].max().date(),
            'ann_gross': Metrics.ann_return(g['gross']), 'ann_net': Metrics.ann_return(g['net']),
            'turnover_per_month': g['turnover'].mean(), 'avg_stocks': g['n_stocks'].mean()}), include_groups=False)
        summ.round(4).to_csv(TABLES / 'backtest_summary.csv')
        self.log.info(Color.apply('backtest summary:\n' + summ.round(4).to_string(), Color.BLUE))
        self.returns = res

    def add(self, name, value, limit, passed):
        '''Record one check line.'''
        self.checks.append({'check': name, 'value': value, 'limit': limit, 'passed': bool(passed)})

    def run_checks(self, random_summ):
        '''Output: step08_checks.csv, and the test 5 line of leakage_tests.csv'''
        res = self.returns
        eng = res[res['weight_sum'].notna()]
        dev = (eng['weight_sum'] - 1).abs().max()
        self.add('Target weights sum to 1 in every month', f'{dev:.1e}', '< 1e-9', dev < 1e-9)
        mx = int(eng['n_sleeves'].max())
        self.add('Most live sleeves in a month', mx, self.port['n_sleeves'], mx == self.port['n_sleeves'])

        ew = res[res['strategy'] == 'universe_ew'].set_index(['block', 'date'])['gross']
        idx = res[res['strategy'] == 'crsp_ew_index'].set_index(['block', 'date'])['gross']
        corr = ew.corr(idx.reindex(ew.index))
        lim = self.cfg['checks']['universe_vs_crsp_ew_min_corr']
        self.add('Equal-weighted universe portfolio vs CRSP EW index (monthly corr)', round(corr, 4), f'> {lim}', corr > lim)

        tol = self.cfg['checks']['random_vs_universe_max_diff']
        worst = random_summ['diff'].abs().max()
        passed = worst < tol
        self.add(f"Random scores vs universe, gross (largest block difference, {self.port['random_seeds']} seeds)",
                 f'{worst:.4f}', f'< {tol}', passed)

        g, t, n_hand, n_eng = self.hand_check()
        self.add(f'Hand recomputation of momentum portfolio, validation ({n_hand} of {n_eng} months)',
                 f'gross {g:.1e}, turnover {t:.1e}', '< 1e-9', g < 1e-9 and t < 1e-9 and n_hand == n_eng)

        checks = pd.DataFrame(self.checks)
        checks.to_csv(TABLES / 'step08_checks.csv', index=False)
        for _, r in checks.iterrows():
            color = Color.GREEN if r['passed'] else Color.RED
            self.log.info(Color.apply(f"{'PASS' if r['passed'] else 'FAIL'}  {r['check']}: {r['value']} (limit {r['limit']})", color))

        lt = pd.read_csv(TABLES / 'leakage_tests.csv')
        lt = lt[lt['test'] != 5]
        line = pd.DataFrame([{'test': 5, 'detail': f"random scores ({self.port['random_seeds']} seeds) earn the universe return "
                              f"before costs; largest block difference in annual gross return",
                              'value': round(worst, 4), 'limit': f'< {tol}', 'status': 'PASS' if passed else 'FAIL'}])
        pd.concat([lt, line], ignore_index=True).to_csv(TABLES / 'leakage_tests.csv', index=False)
        return checks


if __name__ == '__main__':
    ###################################################################
    '''
    Step 08 trades every strategy through history with the same engine: top 20% by score, equal weight,
    three overlapping 3-month sleeves, trades netted stock by stock, cost on the dollars traded.
    '''
    ###################################################################
    bt = Backtester()

    '''
    1. Read the panel, the calendar and the daily returns, and compound each stock's return between
       consecutive trade days (delisting returns are already in the daily returns).
    '''
    bt.load_inputs()

    '''
    2. Benchmarks on each block: the equal-weighted universe (main benchmark), 12-1 momentum, and the
       CRSP equal- and value-weighted index over the same months. Then every model with saved scores.
    '''
    bt.run_benchmarks()
    bt.run_models()
    bt.save()

    '''
    3. Leakage test 5 and the checks. Random scores must earn the universe return before costs; a plain
       loop recomputes one portfolio month by month and must agree with the engine exactly.
    '''
    summ = bt.random_score_test()
    checks = bt.run_checks(summ)
    if not checks['passed'].all():
        raise SystemExit('Step 08 checks failed: see outputs/tables/step08_checks.csv')
    bt.log.info(Color.apply('Step 08 done: all checks pass, leakage test 5 passes', Color.GREEN))
