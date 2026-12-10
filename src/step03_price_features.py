"""
STEP 03: the 11 price and volume features on every signal date

Run:      .venv/bin/python -m src.step03_price_features        (under a minute)
Inputs:   build/interim/clean_crsp_daily, clean_ff_daily, universe, calendar
Outputs:  build/interim/features_price.parquet     [date, permno, 11 features], one row per universe stock
                                                    per signal date, unscaled (step 05 rank-scales them)
          outputs/tables/step03_feature_summary.csv  missing share, mean, std, 1st/50th/99th percentile
          outputs/tables/step03_missing_by_year.csv  missing share of each feature by year
          outputs/tables/step03_checks.csv           every check, its value, its limit, pass or fail
Done when: every check passes, including the truncated-history test (leakage test 1 for these features).

How the features are computed
    The daily table is turned into a matrix: one row per trading day, one column per stock. Every
    window is then a difference of running sums, so a feature on signal day t uses rows up to t and
    nothing after. Prices are not split adjusted, so all price-based features use the return index
    built from daily returns (ret), never the raw price.
    A "month" is a block of 21 trading days ending on the signal day (config: features.windows), so
    monthly returns use the latest data instead of waiting for the calendar month to end.
    A window counts only if at least 80% of its days (or months) have data (features.min_obs_frac);
    otherwise the feature is missing, and step 05 sets missing to the middle rank.

    mom_12_1           compound return from day t-251 to day t-21 (12 months, skipping the latest month)
    reversal_1m        compound return over the last 21 days (t-20 to t)
    resid_mom          Fama-French 3-factor regression on 36 monthly excess returns; sum of the residuals
                       of months 2 to 12 divided by their standard deviation (Blitz, Huij, Martens 2011)
    industry_mom       equal-weighted 6-month (126-day) return of universe stocks in the same FF12
                       industry, the stock itself included (Moskowitz and Grinblatt 1999)
    ma_ratio_50_200    50-day average of the return index / 200-day average, minus 1
    beta_60m           slope on the market excess return, 60 monthly returns, at least 36
    idio_vol           standard deviation of residuals of a daily Fama-French 3-factor regression, last 21 days
    vol_12m            standard deviation of the last 12 monthly returns
    turnover           average daily volume / shares outstanding over 252 days (Nasdaq volume corrected in step 01)
    abnormal_turnover  average daily turnover over the last 21 days / the 252-day average
    size               log of market capitalization ($ millions) at the signal-day close
"""
import numpy as np
import pandas as pd

from src.common import INTERIM, TABLES, clean_name, load, load_config, save
from src.utils.logger import Logger, Color


class PriceFeatures():
    log:        Logger          = Logger().log
    cfg:        dict            = None      # config.yaml
    win:        dict            = None      # window lengths (config: features.windows)
    minFrac:    float           = None      # share of a window that must have data
    daily:      pd.DataFrame    = None      # permno, date, ret, vol, shares, mktcap_mil
    ff:         pd.DataFrame    = None      # daily Fama-French factors: date, mktrf, smb, hml, rf
    universe:   pd.DataFrame    = None      # date, permno, ff12 of universe stocks
    calendar:   pd.DataFrame    = None      # signal and trade dates (step 02)
    days:      pd.DatetimeIndex = None     # all trading days, the matrix rows
    permnos:    np.ndarray      = None      # all stocks, the matrix columns
    mats:       dict            = None      # running sums of the daily matrices and the factors
    features:   pd.DataFrame    = None      # the output table

    @staticmethod
    def span(cum, a, b):
        '''
        Input:
        cum (array T+1 x S) - running sum with a leading zero row, cum[k] = sum of rows 0..k-1
        a, b (int) - first and last day of the window, both included

        Output: array S, the sum over days a..b (NaN when the window starts before the first day)
        '''
        if a < 0:
            return np.full(cum.shape[1:], np.nan)
        return cum[b + 1] - cum[a]


    @staticmethod
    def running(x):
        '''Running sum with a leading zero row, so that span() can take any window in one subtraction.'''
        out = np.zeros((x.shape[0] + 1,) + x.shape[1:])
        np.cumsum(x, axis=0, out=out[1:])
        return out


    @staticmethod
    def wls(X, Y, W, min_n):
        '''
        Least squares for every stock at once, each stock using only its own valid rows.
        Input:
        X (array B x K) - regressors, the same for every stock (constant and factors)
        Y (array B x S) - one column per stock
        W (bool array B x S) - True where the stock has data
        min_n (int) - fewer valid rows than this gives NaN

        Output: coefficients (S x K), residuals (B x S, 0 where W is False), valid row count (S)
        '''
        w = W.astype(float)
        y = np.where(W, Y, 0.0)
        xtx = np.einsum('bk,bs,bl->skl', X, w, X)
        xty = np.einsum('bk,bs->sk', X, w * y)
        coef = (np.linalg.pinv(xtx) @ xty[..., None])[..., 0]
        resid = (y - X @ coef.T) * w
        n = w.sum(axis=0)
        coef[n < min_n] = np.nan
        return coef, resid, n

    def __init__(self):
        self.cfg = load_config()
        self.win = self.cfg['features']['windows']
        self.minFrac = self.cfg['features']['min_obs_frac']
        TABLES.mkdir(parents=True, exist_ok=True)

    def need(self, length):
        '''Smallest number of observations a window of this length must have.'''
        return int(np.ceil(self.minFrac * length))

    # ------------------------------------------------------------------ matrices

    def load_inputs(self):
        '''Read the clean daily prices (only the needed columns), the factors, the universe and the calendar.'''
        self.daily = load(INTERIM, clean_name('crsp_daily', self.cfg))[['permno', 'date', 'ret', 'vol', 'shares', 'mktcap_mil']]
        self.ff = load(INTERIM, clean_name('ff_daily', self.cfg))[['date', 'mktrf', 'smb', 'hml', 'rf']]
        self.universe = load(INTERIM, 'universe.parquet')
        self.universe = self.universe.loc[self.universe['in_universe'], ['date', 'permno', 'ff12']]
        self.calendar = load(INTERIM, 'calendar.parquet')

    def prepare(self, daily):
        '''
        Input: daily (DataFrame) - daily rows to use (the full table, or a cut one for the truncation test)
        Output: self.mats, running sums over trading days of:
            lr / n_ret        log return and count of days with a return
            tri / n_tri       return index (exp of cumulative log return) on days with a return
            turn / n_turn     daily turnover (volume / shares) and its count
            rf, mkt, smb, hml factor running sums (log for rf and market so blocks compound)
        '''
        self.days = pd.DatetimeIndex(np.sort(daily['date'].unique()))
        self.permnos = np.sort(daily['permno'].unique())

        def matrix(values):
            return daily.pivot(index='date', columns='permno', values=values).reindex(index=self.days, columns=self.permnos).to_numpy()

        ret = matrix('ret')
        ok = ~np.isnan(ret)
        lr = np.where(ok, np.log1p(np.where(ok, ret, 0.0)), 0.0)
        cum_lr = np.cumsum(lr, axis=0)
        turn = matrix('vol') / matrix('shares')
        turn_ok = np.isfinite(turn)

        ff = self.ff.set_index('date').reindex(self.days)
        n_ret = self.running(ok.astype(float))
        self.mats = {
            'lr': self.running(lr), 'n_ret': n_ret,
            'tri': self.running(np.where(ok, np.exp(cum_lr), 0.0)), 'n_tri': n_ret,
            'turn': self.running(np.where(turn_ok, turn, 0.0)), 'n_turn': self.running(turn_ok.astype(float)),
            'ret': ret,
            'rf': self.running(np.log1p(ff['rf'].to_numpy())),
            'mkt': self.running(np.log1p((ff['mktrf'] + ff['rf']).to_numpy())),
            'smb': self.running(ff['smb'].to_numpy()), 'hml': self.running(ff['hml'].to_numpy()),
            'ff_daily': ff[['mktrf', 'smb', 'hml', 'rf']].to_numpy(),
        }

    def blocks(self, t, k):
        '''
        Monthly blocks of 21 trading days ending on day t, newest first (block 0 = days t-20..t).
        Output: dict of arrays, each k x S (stock) or k (factor): simple stock return, rf, market and
        factor returns per block, and a valid flag (enough days with data, block inside the data).
        '''
        m = self.win['month']
        idx = t + 1 - m * np.arange(k + 1)
        inside = idx[1:] >= 0
        a, b = np.clip(idx[1:], 0, None), idx[:-1]
        mt = self.mats
        out = {
            'ret': np.expm1(mt['lr'][b] - mt['lr'][a]),
            'rf': np.expm1(mt['rf'][b] - mt['rf'][a]),
            'mkt': np.expm1(mt['mkt'][b] - mt['mkt'][a]),
            'smb': mt['smb'][b] - mt['smb'][a],
            'hml': mt['hml'][b] - mt['hml'][a],
        }
        out['valid'] = ((mt['n_ret'][b] - mt['n_ret'][a]) >= self.need(m)) & inside[:, None]
        return out

    # ------------------------------------------------------------------ features

    def on_date(self, t):
        '''
        Input: t (int) - row of the signal day in the matrices
        Output: DataFrame [permno, 10 features] for every stock (industry_mom is added later,
                because it averages over the universe)
        '''
        w, mt, m = self.win, self.mats, self.win['month']

        def comp(a, b, need):
            '''Compound return over days a..b, NaN if too few days have a return.'''
            r = np.expm1(self.span(mt['lr'], a, b))
            return np.where(self.span(mt['n_ret'], a, b) >= need, r, np.nan)

        def mean(key, a, b):
            n = self.span(mt['n_' + key], a, b)
            return np.where(n >= self.need(b - a + 1), self.span(mt[key], a, b) / np.where(n > 0, n, 1), np.nan)

        f = {'permno': self.permnos}
        y = w['year']
        f['mom_12_1'] = comp(t - y + 1, t - m, self.need(y - m))
        f['reversal_1m'] = comp(t - m + 1, t, self.need(m))
        f['ret_6m'] = comp(t - w['industry_mom'] + 1, t, self.need(w['industry_mom']))
        f['ma_ratio_50_200'] = mean('tri', t - w['ma_short'] + 1, t) / mean('tri', t - w['ma_long'] + 1, t) - 1
        f['turnover'] = mean('turn', t - y + 1, t)
        f['abnormal_turnover'] = mean('turn', t - m + 1, t) / f['turnover']

        # monthly blocks: volatility, beta, residual momentum
        b12 = self.blocks(t, 12)
        r12 = np.where(b12['valid'], b12['ret'], np.nan)
        f['vol_12m'] = np.where(b12['valid'].sum(0) >= self.need(12), np.nanstd(r12, axis=0, ddof=1), np.nan)

        b = self.blocks(t, w['beta_months'])
        X = np.column_stack([np.ones(w['beta_months']), b['mkt'] - b['rf']])
        coef, _, _ = self.wls(X, b['ret'] - b['rf'][:, None], b['valid'], self.cfg['features']['beta_min_months'])
        f['beta_60m'] = coef[:, 1]

        k = w['resid_months']
        b = self.blocks(t, k)
        X = np.column_stack([np.ones(k), b['mkt'] - b['rf'], b['smb'], b['hml']])
        coef, e, _ = self.wls(X, b['ret'] - b['rf'][:, None], b['valid'], w['resid_min_months'])
        e_mom = e[1:12]                                         # months 2 to 12 (skip the latest month)
        full = b['valid'][1:12].all(axis=0) & ~np.isnan(coef[:, 0])
        f['resid_mom'] = np.where(full, e_mom.sum(0) / e_mom.std(axis=0, ddof=1), np.nan)

        # daily 3-factor regression over the last month
        a = t - m + 1
        fd = mt['ff_daily'][a:t + 1]
        Y = mt['ret'][a:t + 1] - fd[:, 3:4]
        X = np.column_stack([np.ones(m), fd[:, 0], fd[:, 1], fd[:, 2]])
        coef, e, n = self.wls(X, Y, ~np.isnan(Y), self.need(m))
        f['idio_vol'] = np.where(np.isnan(coef[:, 0]), np.nan, np.sqrt((e ** 2).sum(0) / np.maximum(n - X.shape[1], 1)))
        return pd.DataFrame(f)

    def compute(self, signal_dates):
        '''
        Input: signal_dates (list of Timestamp)
        Output: DataFrame [date, permno, 11 features] for the universe stocks on those dates
        '''
        pos = pd.Series(np.arange(len(self.days)), index=self.days)
        parts = []
        for d in signal_dates:
            df = self.on_date(int(pos[d]))
            df['date'] = d
            parts.append(df)
        out = pd.concat(parts, ignore_index=True)
        out = self.universe[self.universe['date'].isin(signal_dates)].merge(out, on=['date', 'permno'], how='left')

        cap = self.daily.loc[self.daily['date'].isin(signal_dates), ['date', 'permno', 'mktcap_mil']]
        out = out.merge(cap, on=['date', 'permno'], how='left')
        out['size'] = np.log(out['mktcap_mil'])

        out['industry_mom'] = out.groupby(['date', 'ff12'])['ret_6m'].transform('mean')
        return out[['date', 'permno'] + self.cfg['features']['price']]

    def build(self):
        '''Output: build/interim/features_price.parquet for every signal date in the calendar.'''
        self.prepare(self.daily)
        self.features = self.compute(list(self.calendar['signal_date']))
        save(self.features, INTERIM, 'features_price.parquet')

    # ------------------------------------------------------------------ summaries and checks

    def summarize(self):
        '''Output: outputs/tables/step03_feature_summary.csv and step03_missing_by_year.csv'''
        cols = self.cfg['features']['price']
        x = self.features[cols]
        summ = pd.DataFrame({'missing': x.isna().mean(), 'mean': x.mean(), 'std': x.std(),
                             'p1': x.quantile(0.01), 'p50': x.median(), 'p99': x.quantile(0.99)}).round(4)
        summ.to_csv(TABLES / 'step03_feature_summary.csv', index_label='feature')
        miss = x.isna().groupby(self.features['date'].dt.year).mean().round(4)
        miss.to_csv(TABLES / 'step03_missing_by_year.csv', index_label='year')
        self.log.info(Color.apply('feature summary (missing share, median):\n' +
                                  summ[['missing', 'p50']].to_string(), Color.BLUE))
        return summ

    def truncation_test(self):
        '''
        Leakage test 1 for these features: rebuild the features on a few signal dates using only the
        daily rows up to that date, and compare with the full build. Any difference means a feature
        looked past the signal day. One date is taken from the middle of each block.
        Output: largest absolute difference over all features and test dates
        '''
        cols = self.cfg['features']['price']
        cal = self.calendar
        test_dates = [cal.loc[cal['block'] == b, 'signal_date'].iloc[len(cal[cal['block'] == b]) // 2]
                      for b in ['train', 'validation', 'test']]
        full = self.features
        worst = 0.0
        for d in test_dates:
            cut = PriceFeatures()
            cut.daily, cut.ff, cut.universe = self.daily[self.daily['date'] <= d], self.ff, self.universe
            cut.prepare(cut.daily)
            short = cut.compute([d])
            both = full[full['date'] == d].merge(short, on=['date', 'permno'], suffixes=('', '_cut'))
            for c in cols:
                diff = (both[c] - both[c + '_cut']).abs()
                same_nan = both[c].isna() == both[c + '_cut'].isna()
                worst = max(worst, diff.max(skipna=True) if same_nan.all() else np.inf)
            self.log.info(Color.apply(f'truncated history at {d.date()}: {len(both)} stocks compared', Color.BLUE))
        return worst, test_dates

    def hand_check(self, n=5):
        '''
        Recompute mom_12_1, reversal_1m and size for a few random stock-dates straight from the daily
        rows (a separate, slower code path) and compare with the matrix build.
        Output: largest absolute difference
        '''
        rng = np.random.default_rng(self.cfg['project']['seed'])
        sample = self.features.dropna(subset=['mom_12_1', 'reversal_1m']).sample(n, random_state=rng.integers(1e9))
        m, y = self.win['month'], self.win['year']
        worst = 0.0
        for _, r in sample.iterrows():
            t = self.days.get_loc(r['date'])
            s = self.daily[self.daily['permno'] == r['permno']].set_index('date')
            mom = (1 + s.loc[self.days[t - y + 1]:self.days[t - m], 'ret'].fillna(0)).prod() - 1
            rev = (1 + s.loc[self.days[t - m + 1]:self.days[t], 'ret'].fillna(0)).prod() - 1
            size = np.log(s.loc[r['date'], 'mktcap_mil'])
            worst = max(worst, abs(mom - r['mom_12_1']), abs(rev - r['reversal_1m']), abs(size - r['size']))
        return worst

    def run_checks(self):
        '''Output: outputs/tables/step03_checks.csv [check, value, limit, passed]'''
        cols = self.cfg['features']['price']
        x = self.features[cols]
        rows = []

        def add(name, value, limit, passed):
            rows.append({'check': name, 'value': value, 'limit': limit, 'passed': bool(passed)})

        n_univ = len(self.universe)
        add('Rows equal universe rows', len(self.features), n_univ, len(self.features) == n_univ)
        dup = int(self.features.duplicated(['date', 'permno']).sum())
        add('Duplicate (date, permno)', dup, 0, dup == 0)
        n_inf = int(np.isinf(x.to_numpy()).sum())
        add('Infinite values', n_inf, 0, n_inf == 0)
        worst_miss = x.isna().mean().max()
        add('Largest missing share of any feature', round(worst_miss, 4), '<= 0.05', worst_miss <= 0.05)
        beta = self.features.groupby('date')['beta_60m'].mean()
        add('Average beta per date (min to max)', f'{beta.min():.2f} to {beta.max():.2f}', '0.7 to 1.4',
            beta.between(0.7, 1.4).all())
        rho = x['mom_12_1'].corr(x['resid_mom'], method='spearman')
        add('Rank correlation mom_12_1 vs resid_mom', round(rho, 3), '> 0.3', rho > 0.3)
        hand = self.hand_check()
        add('Hand recomputation from daily rows (max abs diff)', f'{hand:.2e}', '< 1e-9', hand < 1e-9)
        worst, dates = self.truncation_test()
        add('Truncated history equals full history (max abs diff)', f'{worst:.2e}',
            '< 1e-9 on ' + ', '.join(str(d.date()) for d in dates), worst < 1e-9)

        checks = pd.DataFrame(rows)
        checks.to_csv(TABLES / 'step03_checks.csv', index=False)
        for _, r in checks.iterrows():
            color = Color.GREEN if r['passed'] else Color.RED
            self.log.info(Color.apply(f"{'PASS' if r['passed'] else 'FAIL'}  {r['check']}: {r['value']} (limit {r['limit']})", color))
        return checks


if __name__ == '__main__':
    ###################################################################
    '''
    Step 03 turns daily prices, returns and volume into 11 features for every universe stock on
    every signal date. Each feature may use only data up to the signal-day close.
    '''
    ###################################################################
    pf = PriceFeatures()

    '''
    1. Read the clean daily table, the Fama-French factors, the universe and the calendar from
       steps 01 and 02.
    '''
    pf.load_inputs()

    '''
    2. Build the features. The daily data becomes a days x stocks matrix of running sums, so every
       window (21, 50, 126, 200, 252 days, or 12, 36, 60 monthly blocks) is one subtraction ending on
       the signal day. Regressions (beta, residual momentum, idiosyncratic volatility) are solved for
       all stocks at once, each with its own valid rows.
    '''
    pf.build()

    '''
    3. Summaries. Missing share and distribution of each feature, and missing share by year, so
       gaps in early years are visible before modelling.
    '''
    pf.summarize()

    '''
    4. Checks. The truncated-history test rebuilds the features using only data up to a signal date
       and must give the same numbers as the full build: this proves no feature looks ahead. A
       separate hand recomputation from the daily rows checks the matrix arithmetic.
    '''
    checks = pf.run_checks()
    if not checks['passed'].all():
        raise SystemExit('Step 03 checks failed: see outputs/tables/step03_checks.csv')
    pf.log.info(Color.apply('Step 03 done: all checks pass', Color.GREEN))
