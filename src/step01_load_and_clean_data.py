"""
STEP 01: clean the raw WRDS tables and save clean copies

Run:      .venv/bin/python -m src.step01_load_and_clean_data        (about 15 seconds)
Inputs:   data_final/*.parquet  (raw WRDS tables, read-only, names in config.yaml -> data.raw_files)
Outputs:  build/interim/clean_<key>.parquet         one clean file per table
          outputs/tables/step01_row_counts.csv      rows before and after cleaning, date range
          outputs/tables/step01_checks.csv          every check, its value, its limit, pass or fail
Done when: every check passes (the script stops with an error if one fails).

What "clean" means in this project
    Step 01 only makes the raw data correct and easy to use. It does not build features, pick the
    universe or fill gaps with guesses. Four principles, because this data feeds a backtest:
    1. Point in time. Each row keeps the date it became known (prices: the trading day;
       accounts: available_date). Later steps can then use only what was known on the signal day.
    2. No survivorship bias. Delisted stocks and days outside S&P 500 membership are kept.
    3. No invented numbers. Missing stays missing (NaN). The one fill is the delisting-return rule,
       because a missing final return would silently hide a loss.
    4. Every rule lives in config.yaml (sections data, cleaning, checks), not in the code.

The clean tables (short lowercase column names)
    clean_sp500_membership   date, permno, permco, siccd, mbr_start, mbr_end   (one row per member per day)
    clean_crsp_security_info permno, start, end, exch, is_nasdaq, is_common, sharetype, issuertype, siccd
    clean_crsp_delists       permno, delist_date, last_trade_date, action, reason, delret, delret_missing,
                             perf_related, delret_used
    clean_crsp_daily         permno, permco, ticker, date, exch, is_nasdaq, prc, ret, retx, mktcap_mil,
                             shares, vol, vol_raw, delist_day, ret_filled
    clean_crsp_monthly       permno, date, prc, ret, retx, vol, mktcap_mil, shares      (checks only)
    clean_ccm_link           gvkey, permno, linkdt, linkenddt, linktype, linkprim, prim_rank
    clean_compustat_q        gvkey, datadate, fyearq, fqtr, rdq, report_date, report_date_source,
                             available_date, ajexq, accounting items
    clean_compustat_a        annual backup, same filters (not used by the pipeline)
    clean_ff_daily / clean_ff_monthly   date, mktrf, smb, hml, rf, umd   (decimals: 0.01 = 1%)
    clean_ibes_statsum       ticker, statpers, fpedats, numest, meanest, medest, stdev, actual, anndats_act
    clean_ibes_link          ticker, permno, sdate, edate, score
    clean_index_vw / clean_index_ew     date, ret   (CRSP S&P 500 universe total returns, the benchmarks)
    Not written: index_composite (its total return column is empty), permno_list (used as a filter).

Units after cleaning: prices in dollars, mktcap_mil in $ millions, shares in shares (not thousands),
vol in shares traded, all returns as decimals.
"""
import numpy as np
import pandas as pd

from src.common import INTERIM, TABLES, clean_name, load_config, read_raw, save
from src.utils.logger import Logger, Color


class DataCleaner():
    log:        Logger          = Logger().log
    cfg:        dict            = None      # config.yaml
    permnos:    set             = None      # the 1,239 stocks that were ever in the S&P 500
    rowCounts:  list            = None      # one entry per table: rows before and after cleaning
    keep:       dict            = None      # clean tables that the checks need again

    def __init__(self):
        self.cfg = load_config()
        self.permnos = set(read_raw('permno_list', self.cfg)['permno'])
        self.rowCounts = []
        self.keep = {}
        TABLES.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ helpers

    def in_window(self, dates):
        '''True for dates inside the data window in config.yaml (Jan 1996 to Dec 2025).'''
        return dates.between(pd.Timestamp(self.cfg['data']['start_date']), pd.Timestamp(self.cfg['data']['end_date']))

    def write(self, df, key, n_raw, date_col=None, keep=False):
        '''
        Input:
        df (DataFrame) - the clean table
        key (str) - the config key of the raw table, e.g. "crsp_daily"
        n_raw (int) - rows in the raw table, so every dropped row is accounted for
        date_col (str) - date column used to report the date range
        keep (bool) - hold the table in memory because the checks use it later

        Output: build/interim/clean_<key>.parquet, plus one row in the row-count table
        '''
        df = df.reset_index(drop=True)
        save(df, INTERIM, clean_name(key, self.cfg))
        self.rowCounts.append(dict(
            table=key, rows_raw=n_raw, rows_clean=len(df),
            date_min=df[date_col].min() if date_col else None,
            date_max=df[date_col].max() if date_col else None))
        if keep:
            self.keep[key] = df
        return df

    # ------------------------------------------------------------------ CRSP

    def clean_membership(self):
        '''Daily S&P 500 membership. This table defines who was in the index on each past date.'''
        raw = read_raw('sp500_membership', self.cfg,
                       columns=['dlycaldt', 'permno', 'permco', 'siccd', 'mbrstartdt', 'mbrenddt'])
        df = raw.rename(columns={'dlycaldt': 'date', 'mbrstartdt': 'mbr_start', 'mbrenddt': 'mbr_end'})
        df = df.drop_duplicates()
        df = df[self.in_window(df['date'])].sort_values(['date', 'permno'])
        return self.write(df, 'sp500_membership', len(raw), 'date', keep=True)

    def clean_security_info(self):
        '''Exchange and share type of each stock over time. Each row is valid from start to end.'''
        raw = read_raw('crsp_security_info', self.cfg, columns=[
            'permno', 'secinfostartdt', 'secinfoenddt', 'primaryexch', 'securitytype',
            'securitysubtype', 'sharetype', 'issuertype', 'siccd'])
        df = raw[raw['permno'].isin(self.permnos)].rename(
            columns={'secinfostartdt': 'start', 'secinfoenddt': 'end', 'primaryexch': 'exch'})
        df = df.drop_duplicates()
        df['is_nasdaq'] = df['exch'].eq(self.cfg['cleaning']['nasdaq_exch_code'])
        # Ordinary common shares: security type EQTY and subtype COM
        df['is_common'] = df['securitytype'].eq('EQTY') & df['securitysubtype'].eq('COM')
        df = df.drop(columns=['securitytype', 'securitysubtype']).sort_values(['permno', 'start'])
        return self.write(df, 'crsp_security_info', len(raw), 'start', keep=True)

    def clean_delists(self):
        '''
        One row per delisted stock (588). Decides which final return to use when CRSP has none:
            delisting was performance related (exchange dropped the stock)  -> -30% (Shumway, 1997)
            any other reason (merger, liquidation, exchange move)           -> 0%
        '''
        c = self.cfg['cleaning']
        raw = read_raw('crsp_delists', self.cfg, columns=[
            'permno', 'delistingdt', 'deldlydt', 'delactiontype', 'delreasontype',
            'delstatustype', 'delpaymenttype', 'delret', 'delretmisstype'])
        df = raw[raw['permno'].isin(self.permnos)].rename(columns={
            'delistingdt': 'delist_date', 'deldlydt': 'last_trade_date', 'delactiontype': 'action',
            'delreasontype': 'reason', 'delstatustype': 'status', 'delpaymenttype': 'payment',
            'delretmisstype': 'delret_miss_code'})
        df['delret_missing'] = df['delret'].isna()
        df['perf_related'] = df['action'].isin(c['delist_perf_actions'])
        fill = np.where(df['perf_related'], self.cfg['portfolio']['delisting_return'], c['delist_missing_other'])
        df['delret_used'] = df['delret'].fillna(pd.Series(fill, index=df.index))
        self.log.info(Color.apply(
            f"delistings: {len(df)}, missing return: {df['delret_missing'].sum()} "
            f"(performance related: {(df['delret_missing'] & df['perf_related']).sum()})", Color.BLUE))
        return self.write(df.sort_values('delist_date'), 'crsp_delists', len(raw), 'delist_date', keep=True)

    def nasdaq_divisor(self, dates):
        '''Gao and Ritter (2010) volume divisor for each date: 2.0, 1.8, 1.6, then 1.0 from 2004 on.'''
        div = np.ones(len(dates))
        # Latest cutoff first, so the earlier cutoffs overwrite it for the earliest dates
        for end, factor in sorted(self.cfg['cleaning']['nasdaq_volume_divisors'], key=lambda x: x[0], reverse=True):
            div[(dates <= pd.Timestamp(end)).to_numpy()] = factor
        return div

    def clean_daily(self):
        '''
        Daily prices and returns, the base for the price features, the target and the portfolio returns.
        Days before and after S&P 500 membership are kept, because features need past history.
        '''
        raw = read_raw('crsp_daily', self.cfg, columns=[
            'PERMNO', 'PERMCO', 'Ticker', 'DlyCalDt', 'DlyDelFlg', 'DlyPrc', 'DlyCap',
            'DlyRet', 'DlyRetx', 'DlyVol', 'ShrOut'])
        n_raw = len(raw)
        df = raw.rename(columns={
            'PERMNO': 'permno', 'PERMCO': 'permco', 'Ticker': 'ticker', 'DlyCalDt': 'date',
            'DlyDelFlg': 'delflg', 'DlyPrc': 'prc', 'DlyCap': 'cap_k', 'DlyRet': 'ret',
            'DlyRetx': 'retx', 'DlyVol': 'vol_raw', 'ShrOut': 'shrout_k'})
        del raw

        # 489 stock-days appear two or three times as identical rows: keep one copy
        df = df.drop_duplicates()
        df = df[self.in_window(df['date'])]
        if df.duplicated(['permno', 'date']).any():
            raise ValueError('crsp_daily has two different rows for the same stock and day')

        # Price 0 means "no price" (most delisting days). A negative price is a bid/ask midpoint:
        # the minus sign is only a flag, so take the absolute value.
        df['prc'] = df['prc'].abs().replace(0, np.nan)

        # CRSP stores market cap in $ thousands and shares in thousands. Convert once here.
        df['mktcap_mil'] = df['cap_k'].where(df['cap_k'] > 0) / 1000.0
        df['shares'] = df['shrout_k'] * 1000.0

        # Exchange on each day: take the security_info row whose start..end covers that day
        info = self.keep['crsp_security_info'][['permno', 'start', 'end', 'exch', 'is_nasdaq']].sort_values('start')
        df = pd.merge_asof(df.sort_values('date'), info, left_on='date', right_on='start',
                           by='permno', direction='backward')
        stale = df['end'].notna() & (df['date'] > df['end'])
        df.loc[stale, 'exch'] = np.nan
        df['is_nasdaq'] = df['is_nasdaq'].where(~stale, False).fillna(False).astype(bool)
        self.log.info(Color.apply(f"daily rows with no exchange on record: {df['exch'].isna().sum()}", Color.BLUE))

        # Nasdaq double counted dealer trades before 2004: scale its volume down, other exchanges unchanged
        df['vol'] = df['vol_raw'] / np.where(df['is_nasdaq'], self.nasdaq_divisor(df['date']), 1.0)

        # Delisting return: the row flagged DlyDelFlg = Y already carries it in DlyRet, so it is not
        # added again. Only the few delisting days with no return get the rule from clean_delists.
        df['delist_day'] = df['delflg'].eq('Y')
        fill = df['permno'].map(self.keep['crsp_delists'].set_index('permno')['delret_used'])
        df['ret_filled'] = df['delist_day'] & df['ret'].isna() & fill.notna()
        df.loc[df['ret_filled'], 'ret'] = fill[df['ret_filled']]
        df.loc[df['ret_filled'], 'retx'] = fill[df['ret_filled']]      # a delisting payment has no dividend part
        self.log.info(Color.apply(f"delisting returns filled by rule: {df['ret_filled'].sum()}", Color.BLUE))

        df = df[['permno', 'permco', 'ticker', 'date', 'exch', 'is_nasdaq', 'prc', 'ret', 'retx',
                 'mktcap_mil', 'shares', 'vol', 'vol_raw', 'delist_day', 'ret_filled']]
        df = self.write(df.sort_values(['permno', 'date']), 'crsp_daily', n_raw, 'date')
        # The checks need only four columns: keep a slim copy to save memory
        self.keep['crsp_daily'] = df[['permno', 'date', 'ret', 'mktcap_mil']].copy()

    def clean_monthly(self):
        '''Monthly CRSP covers every US stock. Keep our 1,239 stocks only; used for cross-checks.'''
        raw = read_raw('crsp_monthly', self.cfg, columns=[
            'PERMNO', 'MthCalDt', 'MthPrc', 'MthRet', 'MthRetx', 'MthCap', 'MthVol', 'ShrOut'])
        df = raw[raw['PERMNO'].isin(self.permnos)].drop_duplicates().rename(columns={
            'PERMNO': 'permno', 'MthCalDt': 'date', 'MthPrc': 'prc', 'MthRet': 'ret',
            'MthRetx': 'retx', 'MthVol': 'vol'})
        df['prc'] = df['prc'].abs().replace(0, np.nan)
        df['mktcap_mil'] = df.pop('MthCap').where(lambda x: x > 0) / 1000.0
        df['shares'] = df.pop('ShrOut') * 1000.0
        df = df[self.in_window(df['date'])].sort_values(['permno', 'date'])
        return self.write(df, 'crsp_monthly', len(raw), 'date')

    # ------------------------------------------------------------------ Compustat

    def clean_link(self):
        '''
        Compustat firm (gvkey) to CRSP stock (permno), with the dates each link is valid.
        Non-primary links are kept: dropping them would lose 6 stocks. prim_rank orders them
        (0 = primary) and step 04 takes the best link valid on each date.
        '''
        c = self.cfg['cleaning']
        raw = read_raw('ccm_link', self.cfg, columns=['gvkey', 'LPERMNO', 'LINKDT', 'LINKENDDT', 'LINKTYPE', 'LINKPRIM'])
        df = raw[raw['LINKTYPE'].isin(c['link_types'])].dropna(subset=['LPERMNO']).copy()
        df['permno'] = df['LPERMNO'].astype('int64')
        df = df[df['permno'].isin(self.permnos)]
        df['linkdt'] = pd.to_datetime(df['LINKDT'])
        df['linkenddt'] = pd.to_datetime(df['LINKENDDT'].replace('E', c['open_link_end']))   # "E" = still open
        order = {p: i for i, p in enumerate(c['link_prim_order'])}
        df['prim_rank'] = df['LINKPRIM'].map(order).fillna(len(order)).astype(int)
        df = df.rename(columns={'LINKTYPE': 'linktype', 'LINKPRIM': 'linkprim'})
        df = df[['gvkey', 'permno', 'linkdt', 'linkenddt', 'linktype', 'linkprim', 'prim_rank']]
        df = df.drop_duplicates().sort_values(['permno', 'linkdt', 'prim_rank'])
        self.log.info(Color.apply(
            f"links kept: {len(df)} for {df['permno'].nunique()} stocks; "
            f"stocks with no link (no fundamentals): {sorted(self.permnos - set(df['permno']))}", Color.BLUE))
        return self.write(df, 'ccm_link', len(raw), 'linkdt', keep=True)

    ACCOUNTING = ['actq', 'atq', 'ceqq', 'cheq', 'cogsq', 'cshoq', 'dlcq', 'dlttq', 'dpq', 'epspxq',
                  'epsfxq', 'ibq', 'lctq', 'ltq', 'niq', 'oibdpq', 'pstkq', 'revtq', 'saleq', 'seqq',
                  'txditcq', 'xrdq', 'prccq']

    def report_dates(self, df):
        '''
        The day each quarter became public (report_date) and the first day we may use it
        (available_date = report_date + 1). This is what makes the fundamentals point in time.
            rdq 0 to 180 days after quarter end   -> report_date = rdq
            rdq missing or before quarter end     -> quarter end + 90 days
            rdq more than 180 days late           -> config cleaning.late_rdq_rule
                                                     ("rdq" keeps the later date, so a number is never
                                                     used before its recorded release)
        '''
        c = self.cfg['cleaning']
        lag = (df['rdq'] - df['datadate']).dt.days
        ok = lag.between(0, c['report_lag_max_days'])
        late = (lag > c['report_lag_max_days']) & (c['late_rdq_rule'] == 'rdq')
        fallback = df['datadate'] + pd.Timedelta(days=c['report_lag_fallback_days'])
        df['report_date'] = df['rdq'].where(ok | late, fallback)
        df['report_date_source'] = np.select([ok, late], ['rdq', 'rdq_late'], 'fallback')
        df['available_date'] = df['report_date'] + pd.Timedelta(days=1)
        self.log.info(Color.apply(f"report_date source: {df['report_date_source'].value_counts().to_dict()}", Color.BLUE))
        return df

    def clean_compustat_q(self):
        '''Quarterly accounts for firms that link to our stocks, with point-in-time dates.'''
        cols = ['gvkey', 'datadate', 'fyearq', 'fqtr', 'fyr', 'rdq', 'curcdq', 'indfmt', 'datafmt',
                'consol', 'ajexq'] + self.ACCOUNTING
        raw = read_raw('compustat_q', self.cfg, columns=cols)
        df = raw[raw['gvkey'].isin(set(self.keep['ccm_link']['gvkey']))]
        # Standard industrial format, consolidated statements, US dollars (market cap is in dollars)
        df = df[df['indfmt'].eq('INDL') & df['datafmt'].eq('STD') & df['consol'].eq('C')
                & df['curcdq'].eq(self.cfg['cleaning']['currency'])]
        df = df.drop(columns=['indfmt', 'datafmt', 'consol', 'curcdq']).drop_duplicates()
        # Two rows for one quarter happen when a firm changes its fiscal year; one copy is usually
        # empty. Keep the most complete row.
        df['n_filled'] = df[self.ACCOUNTING].notna().sum(axis=1)
        df = (df.sort_values(['gvkey', 'datadate', 'n_filled', 'fyearq'])
                .drop_duplicates(['gvkey', 'datadate'], keep='last').drop(columns='n_filled'))
        df = self.report_dates(df).sort_values(['gvkey', 'datadate'])
        return self.write(df, 'compustat_q', len(raw), 'datadate')

    def clean_compustat_a(self):
        '''Annual accounts: backup only. Same firm and currency filters, one row per firm-year.'''
        raw = read_raw('compustat_a', self.cfg)
        df = raw[raw['gvkey'].isin(set(self.keep['ccm_link']['gvkey'])) & raw['curcd'].eq(self.cfg['cleaning']['currency'])]
        df = df.drop_duplicates().sort_values(['gvkey', 'datadate']).drop_duplicates(['gvkey', 'datadate'], keep='last')
        return self.write(df, 'compustat_a', len(raw), 'datadate')

    # ------------------------------------------------------------------ factors, analysts, indexes

    def clean_factors(self):
        '''Fama-French factors (decimals). Monthly dates move to month end to line up with CRSP.'''
        for key, date_col in [('ff_daily', 'date'), ('ff_monthly', 'dateff')]:
            raw = read_raw(key, self.cfg)
            df = raw.rename(columns={date_col: 'date'})[['date', 'mktrf', 'smb', 'hml', 'rf', 'umd']]
            if key == 'ff_monthly':
                df['date'] = df['date'] + pd.offsets.MonthEnd(0)
            df = df[self.in_window(df['date'])].drop_duplicates().sort_values('date')
            self.write(df, key, len(raw), 'date', keep=(key == 'ff_daily'))

    def clean_ibes(self):
        '''Analyst consensus for the optional earnings feature. US dollar estimates, good links only.'''
        raw = read_raw('ibes_link', self.cfg)
        link = raw.dropna(subset=['PERMNO']).rename(columns=str.lower)
        link['permno'] = link['permno'].astype('int64')
        link = link[link['permno'].isin(self.permnos) & (link['score'] <= self.cfg['cleaning']['ibes_max_score'])]
        link = link[['ticker', 'permno', 'sdate', 'edate', 'score']].drop_duplicates().sort_values(['permno', 'sdate'])
        self.write(link, 'ibes_link', len(raw), 'sdate')

        raw = read_raw('ibes_statsum', self.cfg, columns=[
            'TICKER', 'STATPERS', 'FPEDATS', 'NUMEST', 'MEANEST', 'MEDEST', 'STDEV', 'ACTUAL', 'ANNDATS_ACT', 'CURCODE'])
        df = raw[raw['CURCODE'].eq(self.cfg['cleaning']['currency']) & raw['TICKER'].isin(set(link['ticker']))]
        df = df.drop(columns='CURCODE').rename(columns=str.lower).drop_duplicates()
        df = df.sort_values(['ticker', 'statpers', 'fpedats']).drop_duplicates(['ticker', 'statpers'], keep='last')
        self.write(df, 'ibes_statsum', len(raw), 'statpers')

    def clean_indexes(self):
        '''CRSP S&P 500 universe indexes: daily total return (with dividends). These are the benchmarks.'''
        for key in ['index_ew', 'index_vw']:
            raw = read_raw(key, self.cfg, columns=['DlyCalDt', 'DlyTotRet'])
            df = raw.rename(columns={'DlyCalDt': 'date', 'DlyTotRet': 'ret'})
            df = df[self.in_window(df['date'])].drop_duplicates().sort_values('date')
            self.write(df, key, len(raw), 'date', keep=True)

    # ------------------------------------------------------------------ checks

    def run_checks(self):
        '''
        Prove the clean tables fit together. The strongest test is rebuilding CRSP's own S&P 500
        indexes from our membership and our returns: it only works if both are right.
        Value weights use the PREVIOUS day's market cap, the weight an investor actually knew.

        Output: outputs/tables/step01_row_counts.csv, outputs/tables/step01_checks.csv
        '''
        lo, hi = self.cfg['checks']['members_per_day']
        min_corr = self.cfg['checks']['min_index_corr']
        member, daily = self.keep['sp500_membership'], self.keep['crsp_daily']
        rows = []

        def add(name, value, limit, passed):
            rows.append(dict(check=name, value=value, limit=limit, passed=bool(passed)))

        n = int(daily.duplicated(['permno', 'date']).sum());  add('daily: duplicate (permno, date)', n, '0', n == 0)
        n = int(member.duplicated(['permno', 'date']).sum()); add('membership: duplicate (permno, date)', n, '0', n == 0)
        # later steps compound returns in logs (log(1 + ret)), which a return of -100% or less would break
        n = int((daily['ret'] <= -1).sum());                  add('daily: returns of -100% or less', n, '0', n == 0)
        per_day = member.groupby('date').size()
        add('membership: fewest members on a day', int(per_day.min()), f'>= {lo}', per_day.min() >= lo)
        add('membership: most members on a day', int(per_day.max()), f'<= {hi}', per_day.max() <= hi)

        # Attach each member-day to its daily row, with the previous day's market cap
        prev_cap = daily.groupby('permno')['mktcap_mil'].shift()
        d = daily[['date', 'permno', 'ret']].assign(mktcap_lag=prev_cap)
        md = member[['date', 'permno']].merge(d, on=['date', 'permno'], how='left', indicator=True)
        n = int((md['_merge'] == 'left_only').sum()); add('member-days with no daily row', n, '0', n == 0)

        ew_ours = md.groupby('date')['ret'].mean()
        w = md.dropna(subset=['ret', 'mktcap_lag'])
        vw_ours = (w['ret'] * w['mktcap_lag']).groupby(w['date']).sum() / w.groupby('date')['mktcap_lag'].sum()
        for name, ours, key in [('equal', ew_ours, 'index_ew'), ('value', vw_ours, 'index_vw')]:
            both = pd.concat([ours.rename('ours'), self.keep[key].set_index('date')['ret'].rename('crsp')],
                             axis=1, sort=True).dropna()
            corr = both['ours'].corr(both['crsp'])
            years = len(both) / 252
            add(f'{name}-weighted members vs CRSP index: correlation', round(corr, 6), f'> {min_corr}', corr > min_corr)
            add(f'{name}-weighted annual return, ours', round((1 + both['ours']).prod() ** (1 / years) - 1, 4), 'info', True)
            add(f'{name}-weighted annual return, CRSP', round((1 + both['crsp']).prod() ** (1 / years) - 1, 4), 'info', True)

        n = len(set(member['date']) - set(self.keep['ff_daily']['date']))
        add('trading days with no Fama-French row', n, '0', n == 0)

        pd.DataFrame(self.rowCounts).to_csv(TABLES / 'step01_row_counts.csv', index=False)
        checks = pd.DataFrame(rows)
        checks.to_csv(TABLES / 'step01_checks.csv', index=False)
        self.log.info(Color.apply(f'Checks:\n{checks.to_string(index=False)}', Color.BOLD))
        return checks


if __name__ == '__main__':
    ###################################################################
    '''
    Step 01 turns the raw WRDS tables in data_final/ into clean tables in build/interim/.
    data_final/ is never changed. Every rule below is a setting in config.yaml, so it can be read
    and changed in one place.
    '''
    ###################################################################
    cleaner = DataCleaner()

    '''
    1. Who was in the S&P 500 on each day. This defines the universe on every past date, which is
       how the project avoids survivorship bias: companies that later failed or were bought are
       still in the data for the days they were members.
    '''
    cleaner.clean_membership()

    '''
    2. Exchange and share type over time, then the delisting events. They come before the daily
       prices because the daily cleaning needs both: the exchange to fix Nasdaq volume, and the
       delisting table to fill the 4 missing final returns.
    '''
    cleaner.clean_security_info()
    cleaner.clean_delists()

    '''
    3. Daily prices and returns, the largest table (5.8 million rows). Duplicate rows are dropped,
       a price of 0 becomes missing, units are converted, Nasdaq volume is corrected, and the
       delisting return is filled only where CRSP left it empty.
    '''
    cleaner.clean_daily()
    cleaner.clean_monthly()

    '''
    4. Accounting data. First the link table that connects a Compustat firm to a CRSP stock, then
       the quarterly accounts with the date each quarter became public. A quarter may only be used
       from the day after it was reported, otherwise the model would see numbers nobody had yet.
    '''
    cleaner.clean_link()
    cleaner.clean_compustat_q()
    cleaner.clean_compustat_a()

    '''
    5. Fama-French factors (for beta and residual returns), analyst forecasts (optional feature)
       and the CRSP S&P 500 index returns (benchmarks).
    '''
    cleaner.clean_factors()
    cleaner.clean_ibes()
    cleaner.clean_indexes()

    '''
    6. Checks. If our membership and returns rebuild CRSP's own equal- and value-weighted S&P 500
       indexes almost exactly, the universe and the returns are right. Any failed check stops the
       pipeline here, before a feature is built on bad data.
    '''
    checks = cleaner.run_checks()
    if not checks['passed'].all():
        raise SystemExit('Step 01 checks failed: see outputs/tables/step01_checks.csv')
    cleaner.log.info(Color.apply('Step 01 done: all checks pass', Color.GREEN))
