"""STEP 02: Build the universe and the trading calendar
Run:      .venv/bin/python -m src.step02_build_universe
Purpose:  Decide which stocks are eligible on every signal date, and fix the signal and trade days.
Inputs:   build/interim/clean_sp500_membership, clean_crsp_security_info, clean_crsp_daily
Outputs:  build/interim/universe.parquet [date, permno, in_universe, sic, ff12] and build/interim/calendar.parquet [signal_date, trade_date, window_end]. Also outputs/tables/data_audit.csv.
Done when: G1: audit table shows about 400 to 430 non-financial members per month, no big gaps, delisted count looks sensible.

TODO checklist:
- [ ] Member on that date, using the membership table (never today's list)
- [ ] Drop financial firms (SIC 6000 to 6999), common shares only
- [ ] Signal day = second-to-last trading day of the month, trade day = last close
- [ ] Audit: stocks per month, missing data, delisted count"""
from src.common import load_config
from src.utils.logger import Logger, Color


class UniverseBuilder():
    log:    Logger  = Logger().log
    cfg:    dict    = None      # config.yaml

    def __init__(self):
        self.cfg = load_config()

    def run(self):
        '''Build the universe on every signal date and the trading calendar.'''
        raise NotImplementedError("step02_build_universe is not written yet")


if __name__ == '__main__':
    ###################################################################
    '''
    Build the universe on every signal date and the trading calendar.
    The checklist at the top of this file lists what each method must do.
    '''
    ###################################################################
    universebuilder = UniverseBuilder()
    universebuilder.run()
