"""
STEP 05: the 3-month target, rank-scaled features, split labels and the final model panel

Run:      .venv/bin/python -m src.step05_targets_and_panel        (a few seconds)
Inputs:   build/interim/features_price, features_fund, universe, calendar, clean_crsp_daily, clean_index_ew
Outputs:  build/processed/panel.parquet          one row per universe stock per signal date:
              date, permno, trade_date, window_end, split,
              y_raw        compound return from the trade-day close to window_end (3 months)
              y_demeaned   y_raw minus the equal-weighted average of the universe on that date
              y_fit        y_demeaned clipped at the 1st/99th percentile of that date: the fitting target only
              19 rank-scaled features (-0.5..+0.5, missing = 0) and 10 industry dummies (ind_<name>; Other is the base group)
          outputs/tables/step05_target_summary.csv   target statistics by split
          outputs/tables/step05_checks.csv            every check, its value, its limit, pass or fail
Done when: every check passes.

The target
    y_raw compounds the daily returns of the days AFTER the trade day, up to and including window_end.
    The trade-day return itself is excluded: the portfolio buys at that close. If a stock delists inside
    the window, its last return already holds the delisting return (step 01), and the money earns 0
    afterwards (portfolio.cash_after_delisting). A missing daily return counts as 0.
    Demeaning against the same-date universe removes the market move that no stock pick can capture;
    the models only need to rank stocks.

Clipping (agreed Dec 6: per date)
    y_fit clips y_demeaned at the 1st and 99th percentile of its own signal date, so a few extreme
    stocks cannot dominate a fit. It is computed for every row, because a row of the validation years
    becomes a training row when the test years are refit; each date's cut-offs use only that date's
    stocks, so no information moves between dates. Models fit on y_fit; every evaluation (rank
    correlation, R squared, portfolios) uses the unclipped y_demeaned or y_raw.

Scaling
    src/lib/standardize.Standardize.rank_scale ranks each feature among the stocks of the same date. It uses no other
    date, so it cannot leak across the split. Industry dummies are added unscaled; Money (FF12 group 11)
    is left out because the financial filter leaves it empty.
"""
import numpy as np
import pandas as pd

from src.common import INTERIM, PROCESSED, TABLES, clean_name, load, load_config, save
from src.lib.standardize import Standardize
from src.utils.logger import Logger, Color


class PanelBuilder():
    log:        Logger          = Logger().log
    cfg:        dict            = None      # config.yaml
    features:   list            = None      # the 19 feature names (price + fundamental)
    dummies:    list            = None      # industry dummy column names
    daily:      pd.DataFrame    = None      # permno, date, ret
    calendar:   pd.DataFrame    = None
    panel:      pd.DataFrame    = None      # the output table

    def __init__(self):
        self.cfg = load_config()
        f = self.cfg['features']
        self.features = f['price'] + f['fundamental']
        TABLES.mkdir(parents=True, exist_ok=True)

    def load_inputs(self):
        '''Read the universe (with industry), both feature tables, the calendar and the daily returns.'''
        u = load(INTERIM, 'universe.parquet')
        u = u.loc[u['in_universe'], ['date', 'permno', 'ff12']]
        price = load(INTERIM, 'features_price.parquet')
        fund = load(INTERIM, 'features_fund.parquet')
        self.calendar = load(INTERIM, 'calendar.parquet')
        self.panel = (u.merge(price, on=['date', 'permno'], how='left')
                       .merge(fund, on=['date', 'permno'], how='left')
                       .merge(self.calendar[['signal_date', 'trade_date', 'window_end', 'block']]
                              .rename(columns={'signal_date': 'date', 'block': 'split'}), on='date', how='left'))
        self.daily = load(INTERIM, clean_name('crsp_daily', self.cfg))[['permno', 'date', 'ret']]

    # ------------------------------------------------------------------ target

    def window_returns(self, rows):
        '''
        Input: rows (DataFrame) - permno, trade_date, window_end
        Output: Series aligned with rows: compound return over the days after trade_date up to window_end.
        Uses a running sum of log returns per stock: return = exp(sum at window_end - sum at trade_date) - 1.
        A stock with no row on a date takes its last earlier running sum (0 return after a delisting).
        '''
        d = self.daily.sort_values(['permno', 'date'])
        d['cum'] = np.log1p(d['ret'].fillna(0.0)).groupby(d['permno']).cumsum()
        d = d[['permno', 'date', 'cum']].sort_values('date')

        has_window = rows[rows['window_end'].notna()]      # the last 3 months have no full window yet

        def cum_at(col):
            left = has_window[['permno', col]].reset_index().sort_values(col)
            got = pd.merge_asof(left, d, left_on=col, right_on='date', by='permno', direction='backward')
            return got.set_index('index')['cum'].reindex(has_window.index).fillna(0.0)

        out = np.expm1(cum_at('window_end') - cum_at('trade_date'))
        return out.reindex(rows.index)

    def build_target(self):
        '''Add y_raw, y_demeaned and y_fit to the panel.'''
        p = self.panel
        p['y_raw'] = self.window_returns(p)
        p['y_demeaned'] = p['y_raw'] - p.groupby('date')['y_raw'].transform('mean')
        lo, hi = (x / 100 for x in self.cfg['target']['winsorize_pct'])
        g = p.groupby('date')['y_demeaned']
        p['y_fit'] = p['y_demeaned'].clip(g.transform('quantile', lo), g.transform('quantile', hi))
        self.log.info(Color.apply(f"target built: {p['y_raw'].notna().sum():,} rows with a 3-month return", Color.BLUE))

    # ------------------------------------------------------------------ features

    def scale_features(self):
        '''Rank-scale the 19 features per date and add the industry dummies.'''
        self.panel = Standardize.rank_scale(self.panel, self.features, date_col='date')
        self.dummies = []
        for code, name, _ in self.cfg['universe']['ff12']:
            if code == 11:                      # Money: always empty after the financial filter
                continue
            col = f'ind_{name}'
            self.panel[col] = (self.panel['ff12'] == code).astype('int8')
            self.dummies.append(col)

    def save_panel(self):
        '''Output: build/processed/panel.parquet'''
        cols = ['date', 'permno', 'trade_date', 'window_end', 'split', 'y_raw', 'y_demeaned', 'y_fit'] \
               + self.features + self.dummies
        self.panel = self.panel[cols].sort_values(['date', 'permno']).reset_index(drop=True)
        save(self.panel, PROCESSED, 'panel.parquet')

    # ------------------------------------------------------------------ summaries and checks

    def summarize(self):
        '''Output: outputs/tables/step05_target_summary.csv (target statistics by split)'''
        p = self.panel
        s = p.groupby('split').agg(dates=('date', 'nunique'), rows=('permno', 'size'),
                                   y_raw_mean=('y_raw', 'mean'), y_raw_std=('y_raw', 'std'),
                                   y_demeaned_std=('y_demeaned', 'std'), y_fit_std=('y_fit', 'std'),
                                   y_fit_min=('y_fit', 'min'), y_fit_max=('y_fit', 'max')).round(4)
        s.to_csv(TABLES / 'step05_target_summary.csv')
        self.log.info(Color.apply('target by split:\n' + s.to_string(), Color.BLUE))

    def hand_check(self, n=20):
        '''
        Recompute y_raw for random rows straight from the daily rows (strictly after trade_date, up to
        window_end) and compare. Output: largest absolute difference
        '''
        rng = np.random.default_rng(self.cfg['project']['seed'])
        rows = self.panel.dropna(subset=['y_raw']).sample(n, random_state=rng.integers(1e9))
        worst = 0.0
        for _, r in rows.iterrows():
            s = self.daily[(self.daily['permno'] == r['permno']) &
                           (self.daily['date'] > r['trade_date']) & (self.daily['date'] <= r['window_end'])]
            worst = max(worst, abs((1 + s['ret'].fillna(0)).prod() - 1 - r['y_raw']))
        return worst

    def index_check(self):
        '''
        Average y_raw per date against the CRSP equal-weighted S&P 500 index over the same window.
        Not identical (financials are out of our universe) but must move together.
        Output: correlation
        '''
        idx = load(INTERIM, clean_name('index_ew', self.cfg)).sort_values('date')
        idx['cum'] = np.log1p(idx['ret']).cumsum()
        cum = idx.set_index('date')['cum']
        cal = self.calendar.dropna(subset=['window_end'])
        index_ret = pd.Series(np.expm1(cum.reindex(cal['window_end']).values - cum.reindex(cal['trade_date']).values),
                              index=cal['signal_date'].values)
        ours = self.panel.groupby('date')['y_raw'].mean()
        both = pd.concat([ours, index_ret], axis=1, join='inner').dropna()
        return both.iloc[:, 0].corr(both.iloc[:, 1])

    def run_checks(self):
        '''Output: outputs/tables/step05_checks.csv [check, value, limit, passed]'''
        p = self.panel
        rows = []

        def add(name, value, limit, passed):
            rows.append({'check': name, 'value': value, 'limit': limit, 'passed': bool(passed)})

        dup = int(p.duplicated(['date', 'permno']).sum())
        add('Duplicate (date, permno)', dup, 0, dup == 0)
        labels = set(p['split'].unique())
        add('Split labels', ', '.join(sorted(labels)), 'train, validation, test, gap',
            labels <= {'train', 'validation', 'test', 'gap'} and p['split'].notna().all())
        n = p.groupby('split')['date'].nunique()
        add('Signal dates train / validation / test', f"{n.get('train', 0)} / {n.get('validation', 0)} / {n.get('test', 0)}",
            '129 / 45 / 117', (n.get('train'), n.get('validation'), n.get('test')) == (129, 45, 117))
        used = p[p['split'] != 'gap']
        miss = int(used['y_raw'].isna().sum())
        add('Missing target in train, validation or test', miss, 0, miss == 0)
        dm = p.groupby('date')['y_demeaned'].mean().abs().max()
        add('Largest per-date mean of y_demeaned', f'{dm:.1e}', '< 1e-12', dm < 1e-12)
        x = p[self.features]
        add('Scaled features inside -0.5..0.5', f'{x.min().min():.3f} to {x.max().max():.3f}', '-0.5 to 0.5',
            x.min().min() >= -0.5 and x.max().max() <= 0.5)
        dsum = p[self.dummies].sum(axis=1)
        other = int((dsum > 1).sum())
        add('Rows in more than one industry', other, 0, other == 0)
        hand = self.hand_check()
        add('Hand recomputation of y_raw from daily rows (max abs diff)', f'{hand:.1e}', '< 1e-9', hand < 1e-9)
        corr = self.index_check()
        add('Average y_raw vs CRSP equal-weighted index, same windows (corr)', round(corr, 4), '> 0.95', corr > 0.95)

        checks = pd.DataFrame(rows)
        checks.to_csv(TABLES / 'step05_checks.csv', index=False)
        for _, r in checks.iterrows():
            color = Color.GREEN if r['passed'] else Color.RED
            self.log.info(Color.apply(f"{'PASS' if r['passed'] else 'FAIL'}  {r['check']}: {r['value']} (limit {r['limit']})", color))
        return checks


if __name__ == '__main__':
    ###################################################################
    '''
    Step 05 builds the table the models read: one row per universe stock per signal date, with the
    3-month target, the 19 rank-scaled features, the industry dummies and the split label.
    '''
    ###################################################################
    pb = PanelBuilder()

    '''
    1. Join the universe, the price and fundamental features and the calendar (trade day, end of the
       3-month window, split label) into one table.
    '''
    pb.load_inputs()

    '''
    2. The target. Compound each stock's daily returns from the day after the trade day to the end of
       the window, subtract the same-date universe average, and clip a copy per date for fitting.
    '''
    pb.build_target()

    '''
    3. Rank-scale the 19 features within each date (missing = middle rank) and add the industry dummies.
    '''
    pb.scale_features()
    pb.save_panel()

    '''
    4. Summaries and checks: one split label per row, a target for every train, validation and test row,
       a hand recomputation of the target from the daily rows, and a comparison with the CRSP index.
    '''
    pb.summarize()
    checks = pb.run_checks()
    if not checks['passed'].all():
        raise SystemExit('Step 05 checks failed: see outputs/tables/step05_checks.csv')
    pb.log.info(Color.apply('Step 05 done: all checks pass', Color.GREEN))
