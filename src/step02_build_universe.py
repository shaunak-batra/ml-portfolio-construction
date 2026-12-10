"""
STEP 02: build the trading calendar and the universe on every signal date

Run:      .venv/bin/python -m src.step02_build_universe        (a few seconds)
Inputs:   build/interim/clean_sp500_membership, clean_crsp_security_info, clean_crsp_daily, clean_crsp_delists
Outputs:  build/interim/calendar.parquet    one row per month: signal_date, trade_date, window_end, block
          build/interim/universe.parquet    one row per S&P 500 member per signal date, with every filter flag
                                            and in_universe (the stocks the models score and the portfolio buys)
          outputs/tables/data_audit.csv     per signal date: members, how many each filter removes, universe size
          outputs/tables/step02_checks.csv  every check, its value, its limit, pass or fail
Done when: every check passes (the script stops with an error if one fails).

Timing (fixed in the plan)
    signal_date  second-to-last trading day of the month. Features use data up to this close.
    trade_date   last trading day of the month. The portfolio trades at this close.
    window_end   last trading day three months later. The 3-month target runs from trade_date to window_end.
    block        train, validation or test by signal_date (config.yaml -> dates); "gap" for months between blocks.
    The one-day lag between signal and trade leaves time to compute scores and avoids trading on the
    same close the features saw.

Who is in the universe on a signal date (all rules in config.yaml -> universe)
    1. An S&P 500 member on that day (daily membership table, never today's list: no survivorship bias).
    2. Not a financial firm: SIC outside 6000 to 6999. The SIC is the one valid on that date (CRSP
       security history), because firms change industry; the membership table only holds today's SIC.
    3. Common shares (CRSP share type NS).
    4. Price at least $5 at the signal-date close (no penny-stock effects, costs stay realistic).
    5. At least 12 months of return history (the first daily return is 12 months or more before the
       signal date), so the price features have data.
    Rows that fail a rule are kept with in_universe = False, so the audit can count every removal.

Agreed decisions this step uses (docs/03_history_and_decisions.md, Dec 6)
    Industry dummies: Fama-French 12 by SIC; group 11 (Money) is always empty after the financial filter.
"""
import numpy as np
import pandas as pd

from src.common import INTERIM, TABLES, clean_name, load, load_config, save
from src.lib.splits import Splits
from src.utils.logger import Logger, Color


class UniverseBuilder():
    log:        Logger          = Logger().log
    cfg:        dict            = None      # config.yaml
    daily:      pd.DataFrame    = None      # permno, date, prc, ret (only the columns this step needs)
    calendar:   pd.DataFrame    = None      # one row per month
    universe:   pd.DataFrame    = None      # one row per member per signal date
    audit:      pd.DataFrame    = None      # one row per signal date

    def __init__(self):
        self.cfg = load_config()
        TABLES.mkdir(parents=True, exist_ok=True)

    def ff12(self, sic):
        '''
        Input: sic (Series of int) - SIC codes
        Output: Series of int 1..12, the Fama-French 12 industry of each code (12 = Other)
        '''
        out = pd.Series(12, index=sic.index, dtype='int64')
        for code, name, ranges in self.cfg['universe']['ff12']:
            for lo, hi in ranges:
                out[sic.between(lo, hi)] = code
        return out

    # ------------------------------------------------------------------ calendar

    def build_calendar(self):
        '''
        Output: build/interim/calendar.parquet [month, signal_date, trade_date, window_end, block]
        Trading days are the days with CRSP daily prices. window_end is empty for the last months,
        whose three-month window runs past the end of the data.
        '''
        self.daily = load(INTERIM, clean_name('crsp_daily', self.cfg))[['permno', 'date', 'prc', 'ret']]
        days = pd.DataFrame({'date': np.sort(self.daily['date'].unique())})
        days['month'] = days['date'].dt.to_period('M')

        cal = days.groupby('month')['date'].agg(signal_date=lambda s: s.iloc[-2], trade_date='max').reset_index()
        cal['window_end'] = cal['trade_date'].shift(-self.cfg['target']['horizon_months'])
        cal = cal[cal['signal_date'] >= pd.Timestamp(self.cfg['dates']['first_signal'])].reset_index(drop=True)

        cal['block'] = 'gap'
        for name, mask in Splits.block_masks(cal['signal_date'], self.cfg).items():
            cal.loc[mask.values, 'block'] = name
        cal['month'] = cal['month'].astype(str)

        self.calendar = cal
        save(cal, INTERIM, 'calendar.parquet')
        counts = cal['block'].value_counts()
        self.log.info(Color.apply(f"calendar {cal['month'].iloc[0]} to {cal['month'].iloc[-1]}: "
                                  f"train {counts.get('train', 0)}, validation {counts.get('validation', 0)}, "
                                  f"test {counts.get('test', 0)} signals", Color.BLUE))

    # ------------------------------------------------------------------ universe

    def build_universe(self):
        '''
        Output: build/interim/universe.parquet
            [date, permno, permco, siccd, ff12, is_financial, is_common, prc, low_price,
             short_history, in_universe]   (date = signal_date)
        '''
        u = self.cfg['universe']
        signals = self.calendar['signal_date']

        # 1. members on each signal date
        members = load(INTERIM, clean_name('sp500_membership', self.cfg))
        members = members.loc[members['date'].isin(signals), ['date', 'permno', 'permco', 'siccd']]

        # 2 and 3. SIC and share type valid on that date, from the security history (start <= date <= end)
        sec = load(INTERIM, clean_name('crsp_security_info', self.cfg))[['permno', 'start', 'end', 'siccd', 'is_common']]
        hit = members[['date', 'permno']].merge(sec, on='permno')
        hit = hit[(hit['date'] >= hit['start']) & (hit['date'] <= hit['end'])]
        hit = hit.drop_duplicates(['date', 'permno'], keep='last')[['date', 'permno', 'siccd', 'is_common']]
        df = members.merge(hit, on=['date', 'permno'], how='left', suffixes=('_today', ''))
        df['sec_missing'] = df['siccd'].isna()
        df['siccd'] = df['siccd'].fillna(df['siccd_today']).astype('int64')
        df['is_common'] = df['is_common'].fillna(False).astype(bool)
        df = df.drop(columns='siccd_today')

        lo, hi = u['exclude_sic']
        df['is_financial'] = df['siccd'].between(lo, hi)
        df['ff12'] = self.ff12(df['siccd'])

        # 4. price at the signal-date close (missing price = not tradable)
        px = self.daily.loc[self.daily['date'].isin(signals), ['permno', 'date', 'prc']]
        df = df.merge(px, on=['date', 'permno'], how='left')
        df['low_price'] = ~(df['prc'] >= u['min_price'])

        # 5. return history: first daily return at least min_history_months before the signal date
        first_ret = self.daily.dropna(subset=['ret']).groupby('permno')['date'].min().rename('first_ret')
        df = df.merge(first_ret, on='permno', how='left')
        df['short_history'] = ~(df['first_ret'] <= df['date'] - pd.DateOffset(months=u['min_history_months']))

        df['in_universe'] = ~df['is_financial'] & df['is_common'] & ~df['low_price'] & ~df['short_history']
        df = df.drop(columns='first_ret').sort_values(['date', 'permno']).reset_index(drop=True)

        self.universe = df
        save(df, INTERIM, 'universe.parquet')
        n = df.groupby('date')['in_universe'].sum()
        self.log.info(Color.apply(f"universe per signal date: mean {n.mean():.0f}, min {n.min()}, max {n.max()}", Color.BLUE))

    # ------------------------------------------------------------------ audit and checks

    def build_audit(self):
        '''
        Output: outputs/tables/data_audit.csv, one row per signal date. Each "drop_" column counts the
        members a rule removes on its own (a stock can fail more than one rule).
        Also counts universe stocks that delist inside their 3-month holding window.
        '''
        df = self.universe
        audit = df.groupby('date').agg(members=('permno', 'size'),
                                       drop_financial=('is_financial', 'sum'),
                                       drop_not_common=('is_common', lambda s: (~s).sum()),
                                       drop_low_price=('low_price', 'sum'),
                                       drop_short_history=('short_history', 'sum'),
                                       no_security_row=('sec_missing', 'sum'),
                                       universe=('in_universe', 'sum'))

        delists = load(INTERIM, clean_name('crsp_delists', self.cfg))[['permno', 'delist_date']]
        held = df.loc[df['in_universe'], ['date', 'permno']].merge(
            self.calendar[['signal_date', 'window_end']], left_on='date', right_on='signal_date')
        held = held.merge(delists, on='permno')
        held = held[(held['delist_date'] > held['date']) & (held['delist_date'] <= held['window_end'])]
        audit['delist_in_window'] = held.groupby('date').size()
        audit['delist_in_window'] = audit['delist_in_window'].fillna(0).astype(int)

        audit = audit.reset_index().merge(self.calendar[['signal_date', 'block']],
                                          left_on='date', right_on='signal_date').drop(columns='signal_date')
        self.audit = audit
        audit.to_csv(TABLES / 'data_audit.csv', index=False)
        self.log.info(Color.apply(f"wrote data_audit.csv  rows={len(audit)}", Color.GREEN))

    def run_checks(self):
        '''
        Output: outputs/tables/step02_checks.csv [check, value, limit, passed]
        '''
        cal, df, audit = self.calendar, self.universe, self.audit
        rows = []

        def add(name, value, limit, passed):
            rows.append({'check': name, 'value': value, 'limit': limit, 'passed': bool(passed)})

        lo, hi = self.cfg['checks']['universe_per_month']
        add('Universe size per signal date (min to max)', f"{audit['universe'].min()} to {audit['universe'].max()}",
            f"{lo} to {hi}", audit['universe'].between(lo, hi).all())
        add('Duplicate (date, permno) in universe', int(df.duplicated(['date', 'permno']).sum()), 0,
            not df.duplicated(['date', 'permno']).any())
        fin = int((df['in_universe'] & ((df['ff12'] == 11) | df['is_financial'])).sum())
        add('Financial firms in universe', fin, 0, fin == 0)
        nopx = int((df['in_universe'] & df['prc'].isna()).sum())
        add('Universe stocks with no signal-date price', nopx, 0, nopx == 0)
        nosec = int(df['sec_missing'].sum())
        add('Members with no security-history row on the date', nosec, 0, nosec == 0)

        same_month = (cal['signal_date'] < cal['trade_date']) & \
                     (cal['signal_date'].dt.to_period('M') == cal['trade_date'].dt.to_period('M'))
        add('Signal day before trade day, same month', int((~same_month).sum()), 0, same_month.all())
        used = cal[cal['block'] != 'gap']
        add('Signals in a block with no window_end', int(used['window_end'].isna().sum()), 0,
            used['window_end'].notna().all())
        n_test = int((cal['block'] == 'test').sum())
        add('Test signals', n_test, 117, n_test == 117)

        # a 3-month label must end before the next block's first signal (no overlap between blocks)
        for a, b in [('train', 'validation'), ('validation', 'test')]:
            end_a = cal.loc[cal['block'] == a, 'window_end'].max()
            start_b = cal.loc[cal['block'] == b, 'signal_date'].min()
            add(f'Last {a} label ends before first {b} signal', f"{end_a.date()} < {start_b.date()}",
                'earlier', end_a < start_b)

        checks = pd.DataFrame(rows)
        checks.to_csv(TABLES / 'step02_checks.csv', index=False)
        for _, r in checks.iterrows():
            color = Color.GREEN if r['passed'] else Color.RED
            self.log.info(Color.apply(f"{'PASS' if r['passed'] else 'FAIL'}  {r['check']}: {r['value']} (limit {r['limit']})", color))
        return checks


if __name__ == '__main__':
    ###################################################################
    '''
    Step 02 fixes WHEN the strategy acts (the calendar) and WHICH stocks it may hold (the universe).
    Every later step joins on these two tables, so the timing and the eligibility rules live in one place.
    '''
    ###################################################################
    builder = UniverseBuilder()

    '''
    1. The calendar. For each month: the signal day (second-to-last trading day), the trade day
       (last trading day) and the day the 3-month holding window ends. Each signal date is labelled
       train, validation or test, with a 3-month gap between blocks so no label crosses into the next.
    '''
    builder.build_calendar()

    '''
    2. The universe. Start from the S&P 500 members on each signal date (as they were then), then
       flag financial firms, non-common shares, prices under $5 and stocks with under 12 months of
       history. Only stocks that pass every rule are in_universe.
    '''
    builder.build_universe()

    '''
    3. Audit and checks. The audit shows, for every signal date, how many members each rule removes
       and how many universe stocks delist within their holding window. The checks stop the pipeline
       if the universe size, the timing or the block gaps are wrong.
    '''
    builder.build_audit()
    checks = builder.run_checks()
    if not checks['passed'].all():
        raise SystemExit('Step 02 checks failed: see outputs/tables/step02_checks.csv')
    builder.log.info(Color.apply('Step 02 done: all checks pass', Color.GREEN))
