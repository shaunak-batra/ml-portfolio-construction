"""
STEP 04: the 8 accounting features on every signal date, each used only after it was public

Run:      .venv/bin/python -m src.step04_fundamental_features        (a few seconds)
Inputs:   build/interim/clean_compustat_q, clean_ccm_link, clean_crsp_daily, universe, calendar
Outputs:  build/interim/features_fund.parquet      [date, permno, 8 features], one row per universe stock
                                                    per signal date, unscaled (step 05 rank-scales them)
          outputs/tables/step04_feature_summary.csv  missing share, mean, std, 1st/50th/99th percentile
          outputs/tables/step04_missing_by_year.csv  missing share of each feature by year
          outputs/tables/step04_checks.csv           every check, its value, its limit, pass or fail
Done when: every check passes, including the truncated-history test (leakage test 1 for these features).

Timing: when may a quarter be used?
    Step 01 gave every quarter an available_date (the day after its report date). A feature built from a
    quarter and its earlier quarters (up to 4 back) is usable from the LATEST available_date among all the
    quarters it uses. On a signal date, each stock takes the newest fiscal quarter that is usable by then.
    A quarter that becomes usable after a newer fiscal quarter (a late filing) is never used, so a stock's
    accounting data never jumps backwards. Data usable more than 12 months before the signal date is
    treated as missing (features.fund_max_age_months).
    Known limit: Compustat holds the latest restated numbers, not the first-reported ones.

Linking to stocks
    clean_ccm_link maps a Compustat firm (gvkey) to a CRSP stock (permno). On each signal date the stock
    takes the link valid on that date with the best priority (prim_rank: P, then C, then the rest).

The features (Compustat amounts in $ millions, market cap in $ millions)
    Firm market cap = sum over all share classes of the firm (permco) at the signal-day close, because
    Compustat amounts cover the whole firm. Known limit: our daily file holds only S&P 500 share classes, so a
    firm whose other class is unlisted or outside the index has too small a cap and looks too cheap on the three
    price ratios. The frozen run keeps this (robustness.share_class.firm_cap = crsp); the sensitivity run
    (src/robustness_share_class.py) scales the cap by Compustat cshoq x prccq at the quarter end instead.
    "Last four quarters" (TTM) sums four consecutive fiscal
    quarters (checked by the fiscal dates, so a fiscal-year change cannot double count a quarter).
    book_to_market       ceqq / firm market cap; book equity <= 0 is missing (Fama and French)
    earnings_yield       TTM ibq / firm market cap
    sales_to_price       TTM saleq / firm market cap
    gross_profitability  TTM (revtq - cogsq) / atq (Novy-Marx 2013)
    roe                  ibq / ceqq of the previous quarter (previous ceqq <= 0 is missing)
    accruals             [change in (actq - cheq) - change in (lctq - dlcq) - dpq] / average atq, quarter on
                         quarter (Sloan 1996); missing dlcq counts as 0 (no short-term debt)
    asset_growth         atq / atq four quarters earlier - 1 (Cooper, Gulen, Schill 2008)
    net_share_issuance   log change of split-adjusted shares (cshoq x ajexq) over four quarters
                         (Pontiff and Woodgate 2008)
"""
import numpy as np
import pandas as pd

from src.common import INTERIM, TABLES, clean_name, load, load_config, save
from src.utils.logger import Logger, Color


class FundamentalFeatures():
    log:        Logger          = Logger().log
    cfg:        dict            = None      # config.yaml
    cols:       list            = None      # the 8 feature names (config: features.fundamental)
    quarters:   pd.DataFrame    = None      # clean Compustat quarters
    link:       pd.DataFrame    = None      # clean CCM link
    caps:       pd.DataFrame    = None      # date, permno, firm market cap on signal dates
    capsQ:      pd.DataFrame    = None      # permno, month, firm cap on its last trading day (sensitivity run only)
    scc:        dict            = None      # config.yaml -> robustness.share_class
    universe:   pd.DataFrame    = None      # date, permno of universe stocks
    calendar:   pd.DataFrame    = None
    perQuarter: pd.DataFrame    = None      # one row per firm-quarter: inputs, usable_date
    full:       pd.DataFrame    = None      # features plus their inputs and dates, for the checks
    features:  pd.DataFrame    = None      # the output table

    def __init__(self):
        self.cfg = load_config()
        self.cols = self.cfg['features']['fundamental']
        self.scc = self.cfg['robustness']['share_class']
        TABLES.mkdir(parents=True, exist_ok=True)

    def load_inputs(self):
        '''Read the clean quarters and link, the universe, the calendar and the market caps on signal dates.'''
        self.quarters = load(INTERIM, clean_name('compustat_q', self.cfg))
        self.link = load(INTERIM, clean_name('ccm_link', self.cfg))
        self.calendar = load(INTERIM, 'calendar.parquet')
        u = load(INTERIM, 'universe.parquet')
        self.universe = u.loc[u['in_universe'], ['date', 'permno']]

        daily = load(INTERIM, clean_name('crsp_daily', self.cfg))[['permno', 'permco', 'date', 'mktcap_mil']]
        if self.scc['firm_cap'] == 'compustat_scaled':
            d = daily.assign(firm_cap_q=daily.groupby(['date', 'permco'])['mktcap_mil'].transform('sum'),
                             ym=daily['date'].dt.to_period('M'))
            self.capsQ = d.sort_values('date').groupby(['permno', 'ym']).tail(1)[['permno', 'ym', 'firm_cap_q']]
        daily = daily[daily['date'].isin(self.calendar['signal_date'])]
        daily['firm_cap'] = daily.groupby(['date', 'permco'])['mktcap_mil'].transform('sum')
        self.caps = daily[['date', 'permno', 'firm_cap']]

    # ------------------------------------------------------------------ per quarter

    def per_quarter(self, q):
        '''
        Input: q (DataFrame) - Compustat quarters
        Output: one row per firm-quarter with everything a feature needs except market cap,
                plus usable_date (the latest available_date among the quarters used)
        '''
        q = q.sort_values(['gvkey', 'datadate']).reset_index(drop=True)
        g = q.groupby('gvkey')
        month = q['datadate'].dt.year * 12 + q['datadate'].dt.month

        def lag(col, k):
            '''Value k fiscal quarters back, only if that row is exactly 3k months earlier.'''
            ok = (month - g['datadate'].shift(k).dt.year * 12 - g['datadate'].shift(k).dt.month) == 3 * k
            return g[col].shift(k).where(ok)

        def ttm(col):
            '''Sum of the last four consecutive quarters (missing if any of them is missing).'''
            return q[col] + lag(col, 1) + lag(col, 2) + lag(col, 3)

        q['gp'] = q['revtq'] - q['cogsq']
        q['nca'] = q['actq'] - q['cheq']
        q['ncl'] = q['lctq'] - q['dlcq'].fillna(0.0)
        q['adj_shares'] = q['cshoq'] * q['ajexq']

        out = q[['gvkey', 'datadate']].copy()
        out['ceqq'] = q['ceqq'].where(q['ceqq'] > 0)
        out['ib_ttm'] = ttm('ibq')
        out['sale_ttm'] = ttm('saleq')
        out['gross_profitability'] = ttm('gp') / q['atq'].where(q['atq'] > 0)
        prev_ceq = lag('ceqq', 1)
        out['roe'] = q['ibq'] / prev_ceq.where(prev_ceq > 0)
        avg_at = (q['atq'] + lag('atq', 1)) / 2
        out['accruals'] = ((q['nca'] - lag('nca', 1)) - (q['ncl'] - lag('ncl', 1)) - q['dpq']) / avg_at.where(avg_at > 0)
        at4 = lag('atq', 4)
        out['asset_growth'] = q['atq'] / at4.where(at4 > 0) - 1
        sh4 = lag('adj_shares', 4)
        out['net_share_issuance'] = np.log(q['adj_shares'].where(q['adj_shares'] > 0) / sh4.where(sh4 > 0))
        out['comp_cap'] = q['cshoq'] * q['prccq']      # all share classes at the quarter end (sensitivity run only)

        # a row is usable only when every quarter it reads (up to 4 back) is public
        avail = pd.concat([g['available_date'].shift(k) for k in range(5)], axis=1)
        avail.iloc[:, 0] = q['available_date']
        out['usable_date'] = avail.max(axis=1)

        # never let a late-filed older quarter replace a newer one
        out = out.sort_values(['gvkey', 'usable_date', 'datadate'])
        newest = out.groupby('gvkey')['datadate'].cummax()
        return out[out['datadate'] == newest].reset_index(drop=True)

    # ------------------------------------------------------------------ point-in-time join

    def best_link(self, rows):
        '''
        Input: rows (DataFrame) - date, permno
        Output: rows with gvkey from the best link valid on each date (NaN if none)
        '''
        m = rows.merge(self.link[['permno', 'gvkey', 'linkdt', 'linkenddt', 'prim_rank']], on='permno')
        m = m[(m['date'] >= m['linkdt']) & (m['date'] <= m['linkenddt'])]
        m = m.sort_values(['date', 'permno', 'prim_rank', 'linkdt'], ascending=[True, True, True, False])
        m = m.drop_duplicates(['date', 'permno'])[['date', 'permno', 'gvkey']]
        return rows.merge(m, on=['date', 'permno'], how='left')

    def public_quarters(self, quarters, signal_dates):
        '''
        Input: quarters (DataFrame) - Compustat quarters; signal_dates (list of Timestamp)
        Output: DataFrame [date, gvkey, datadate, usable_date, inputs]: for each signal date and firm,
                the newest quarter computed from the quarters public on that date, exactly as an
                investor could have computed it then.

        Most firms publish their quarters in fiscal order. For them, cutting the data at any date only
        removes the newest quarters, so one pass over all quarters plus an as-of join gives the
        real-time values. A few firms (about 0.2% of quarters) published a quarter before an earlier
        one; for those firms the quarters public on each signal date are recomputed separately.
        '''
        q = quarters.sort_values(['gvkey', 'datadate'])
        prev = q.groupby('gvkey')['available_date'].transform(lambda s: s.shift(1).cummax())
        late = set(q.loc[q['available_date'] < prev, 'gvkey'])
        dates = pd.DataFrame({'date': sorted(signal_dates)})

        # two quarters usable on the same day (filed together): the as-of join takes the last row, the newer quarter
        ordered = self.per_quarter(q[~q['gvkey'].isin(late)]).sort_values(['usable_date', 'datadate'], kind='mergesort')
        firms = ordered[['gvkey']].drop_duplicates()
        grid = dates.merge(firms, how='cross').sort_values('date')
        parts = [pd.merge_asof(grid, ordered, left_on='date', right_on='usable_date', by='gvkey',
                               direction='backward').dropna(subset=['datadate'])]

        q_late = q[q['gvkey'].isin(late)]
        for d in dates['date']:
            pq = self.per_quarter(q_late[q_late['available_date'] <= d])
            pq = pq.sort_values('datadate').drop_duplicates('gvkey', keep='last')
            parts.append(pq.assign(date=d))

        got = pd.concat(parts, ignore_index=True)
        stale = got['usable_date'] < got['date'] - pd.DateOffset(months=self.cfg['features']['fund_max_age_months'])
        return got[~stale]

    def compute(self, quarters, signal_dates):
        '''
        Input: quarters (DataFrame) - Compustat quarters to use; signal_dates (list of Timestamp)
        Output: DataFrame [date, permno, gvkey, datadate, usable_date, 8 features] for universe stocks
        '''
        rows = self.best_link(self.universe[self.universe['date'].isin(signal_dates)].copy())
        got = self.public_quarters(quarters, signal_dates)
        out = rows.merge(got, on=['date', 'gvkey'], how='left')
        out = out.merge(self.caps, on=['date', 'permno'], how='left')
        cap = out['firm_cap']
        if self.scc['firm_cap'] == 'compustat_scaled':
            cap = cap * self.share_class_factor(out)
        out['book_to_market'] = out['ceqq'] / cap
        out['earnings_yield'] = out['ib_ttm'] / cap
        out['sales_to_price'] = out['sale_ttm'] / cap
        return out[['date', 'permno', 'gvkey', 'datadate', 'usable_date'] + self.cols]

    def share_class_factor(self, out):
        '''
        Sensitivity run only. Compustat shares x price at the quarter end covers every share class of the firm;
        our CRSP firm cap at the same month end covers only the S&P 500 classes. A ratio clearly above 1 means
        a class is missing, and the signal-day cap is scaled by it. The quarter is public on the signal date, so
        nothing is used before it was known.
        Input: out (DataFrame) - rows with permno, datadate, comp_cap
        Output: ndarray - the factor for each row (1 where there is no clear gap)
        '''
        m = out[['permno']].assign(ym=out['datadate'].dt.to_period('M'))
        m = m.merge(self.capsQ, on=['permno', 'ym'], how='left')
        r = pd.Series(out['comp_cap'].to_numpy() / m['firm_cap_q'].to_numpy())
        ok = (r > self.scc['ratio_min']) & (r < self.scc['ratio_max'])
        return r.where(ok, 1.0).to_numpy()

    def build(self):
        '''Output: build/interim/features_fund.parquet for every signal date in the calendar.'''
        full = self.compute(self.quarters, list(self.calendar['signal_date']))
        self.full = full.sort_values(['date', 'permno']).reset_index(drop=True)
        self.features = self.full[['date', 'permno'] + self.cols]
        save(self.features, INTERIM, 'features_fund.parquet')

    # ------------------------------------------------------------------ summaries and checks

    def summarize(self):
        '''Output: outputs/tables/step04_feature_summary.csv and step04_missing_by_year.csv'''
        x = self.features[self.cols]
        summ = pd.DataFrame({'missing': x.isna().mean(), 'mean': x.mean(), 'std': x.std(),
                             'p1': x.quantile(0.01), 'p50': x.median(), 'p99': x.quantile(0.99)}).round(4)
        summ.to_csv(TABLES / 'step04_feature_summary.csv', index_label='feature')
        miss = x.isna().groupby(self.features['date'].dt.year).mean().round(4)
        miss.to_csv(TABLES / 'step04_missing_by_year.csv', index_label='year')
        self.log.info(Color.apply('feature summary (missing share, median):\n' +
                                  summ[['missing', 'p50']].to_string(), Color.BLUE))
        return summ

    def truncation_test(self):
        '''
        Leakage test 1 for these features: rebuild the features on every 10th signal date (30 dates,
        all blocks) using only the quarters whose available_date is on or before that date, and compare
        with the full build. (Run once on all 300 dates on Dec 10: 0 differences.)
        Output: largest absolute difference, and the dates tested
        '''
        dates = list(self.calendar['signal_date'].iloc[::10])
        worst = 0.0
        for d in dates:
            short = self.compute(self.quarters[self.quarters['available_date'] <= d], [d])
            both = self.full[self.full['date'] == d].merge(short, on=['date', 'permno'], suffixes=('', '_cut'))
            for c in self.cols:
                same_nan = (both[c].isna() == both[c + '_cut'].isna()).all()
                worst = max(worst, (both[c] - both[c + '_cut']).abs().max(skipna=True) if same_nan else np.inf)
        self.log.info(Color.apply(f'truncated history: {len(dates)} signal dates compared', Color.BLUE))
        return worst, dates

    def run_checks(self):
        '''Output: outputs/tables/step04_checks.csv [check, value, limit, passed]'''
        f, x = self.full, self.features[self.cols]
        rows = []

        def add(name, value, limit, passed):
            rows.append({'check': name, 'value': value, 'limit': limit, 'passed': bool(passed)})

        add('Rows equal universe rows', len(f), len(self.universe), len(f) == len(self.universe))
        dup = int(f.duplicated(['date', 'permno']).sum())
        add('Duplicate (date, permno)', dup, 0, dup == 0)
        linked = f['gvkey'].notna().mean()
        add('Universe rows with a valid link', round(linked, 4), '>= 0.98', linked >= 0.98)
        early = int((f['usable_date'] > f['date']).sum())
        add('Quarters used before they were public', early, 0, early == 0)
        n_inf = int(np.isinf(x.to_numpy()).sum())
        add('Infinite values', n_inf, 0, n_inf == 0)
        worst_miss = x.isna().mean().max()
        add('Largest missing share of any feature', round(worst_miss, 4), '<= 0.15', worst_miss <= 0.15)
        bm, ey = x['book_to_market'].median(), x['earnings_yield'].median()
        add('Median book_to_market', round(bm, 3), '0.2 to 0.8', 0.2 <= bm <= 0.8)
        add('Median earnings_yield', round(ey, 3), '0.02 to 0.10', 0.02 <= ey <= 0.10)
        worst, dates = self.truncation_test()
        add('Truncated history equals full history (max abs diff)', f'{worst:.2e}',
            f'< 1e-9 on {len(dates)} dates', worst < 1e-9)

        checks = pd.DataFrame(rows)
        checks.to_csv(TABLES / 'step04_checks.csv', index=False)
        for _, r in checks.iterrows():
            color = Color.GREEN if r['passed'] else Color.RED
            self.log.info(Color.apply(f"{'PASS' if r['passed'] else 'FAIL'}  {r['check']}: {r['value']} (limit {r['limit']})", color))
        return checks


if __name__ == '__main__':
    ###################################################################
    '''
    Step 04 turns quarterly Compustat accounts into 8 features for every universe stock on every
    signal date. A number may be used only once it was public: the timing rule is the core of this step.
    '''
    ###################################################################
    ff = FundamentalFeatures()

    '''
    1. Read the clean quarterly accounts and the CRSP-Compustat link from step 01, the universe and
       calendar from step 02, and each firm's market cap (all share classes) on the signal dates.
    '''
    ff.load_inputs()

    '''
    2. Build the features. Each firm-quarter gets its ratios (using up to 4 earlier quarters) and the
       date from which all of them were public. On each signal date, every universe stock is linked to
       its Compustat firm and takes the newest quarter that was public by then. The price ratios divide
       by the firm's market cap at the signal-day close.
    '''
    ff.build()

    '''
    3. Summaries: missing share and distribution of each feature, and missing share by year.
    '''
    ff.summarize()

    '''
    4. Checks. The truncated-history test rebuilds the features from only the quarters public by a
       signal date and must match the full build exactly: this proves no feature uses a number before
       it was reported.
    '''
    checks = ff.run_checks()
    if not checks['passed'].all():
        raise SystemExit('Step 04 checks failed: see outputs/tables/step04_checks.csv')
    ff.log.info(Color.apply('Step 04 done: all checks pass', Color.GREEN))
