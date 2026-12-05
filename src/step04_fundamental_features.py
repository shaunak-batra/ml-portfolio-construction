"""STEP 04: Fundamental features (8)
Run:      .venv/bin/python -m src.step04_fundamental_features
Purpose:  Build the 8 accounting features and join them to stocks with the correct availability timing.
Inputs:   build/interim/clean_compustat_q, clean_ccm_link, clean_crsp_monthly; build/interim/universe, calendar
Outputs:  build/interim/features_fund.parquet [date, permno, 8 feature columns], unscaled.
Done when: G1: fundamentals join to prices. G2 part 2: feature table passes the leakage tests.

TODO checklist:
- [ ] Use only quarters whose report date is before the signal day (add a safe lag if report date is missing)
- [ ] book_to_market, earnings_yield, sales_to_price
- [ ] gross_profitability, roe, accruals
- [ ] asset_growth, net_share_issuance
- [ ] Optional (first thing we cut): announcement_return, earnings_surprise, analyst_revisions"""
from src.common import load_config
from src.utils.logger import Logger, Color


class FundamentalFeatures():
    log:    Logger  = Logger().log
    cfg:    dict    = None      # config.yaml

    def __init__(self):
        self.cfg = load_config()

    def run(self):
        '''Build the 8 accounting features, each used only after its report date.'''
        raise NotImplementedError("step04_fundamental_features is not written yet")


if __name__ == '__main__':
    ###################################################################
    '''
    Build the 8 accounting features, each used only after its report date.
    The checklist at the top of this file lists what each method must do.
    '''
    ###################################################################
    fundamentalfeatures = FundamentalFeatures()
    fundamentalfeatures.run()
