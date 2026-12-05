"""STEP 03: Price-based features (11)
Run:      .venv/bin/python -m src.step03_price_features
Purpose:  Build the 11 features that use only prices and volume. Use data known on the signal day.
Inputs:   build/interim/clean_crsp_daily, clean_ff_daily; build/interim/universe, calendar
Outputs:  build/interim/features_price.parquet [date, permno, 11 feature columns], unscaled.
Done when: G2 part 1: each feature has a sensible range, the truncated-history test passes.

TODO checklist:
- [ ] mom_12_1, reversal_1m, resid_mom, industry_mom
- [ ] ma_ratio_50_200
- [ ] beta_60m, idio_vol, vol_12m
- [ ] turnover, abnormal_turnover
- [ ] size (log market cap)
- [ ] Nothing here may use data after the signal day"""
from src.common import load_config
from src.utils.logger import Logger, Color


class PriceFeatures():
    log:    Logger  = Logger().log
    cfg:    dict    = None      # config.yaml

    def __init__(self):
        self.cfg = load_config()

    def run(self):
        '''Build the 11 price and volume features, using only data up to the signal day.'''
        raise NotImplementedError("step03_price_features is not written yet")


if __name__ == '__main__':
    ###################################################################
    '''
    Build the 11 price and volume features, using only data up to the signal day.
    The checklist at the top of this file lists what each method must do.
    '''
    ###################################################################
    pricefeatures = PriceFeatures()
    pricefeatures.run()
