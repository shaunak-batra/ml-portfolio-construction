"""STEP 05: Target, scaling and the final panel
Run:      .venv/bin/python -m src.step05_targets_and_panel
Purpose:  Build the 3-month target, merge all features, rank-scale them, and label every row train, validation or test.
Inputs:   build/interim/features_price, features_fund, universe, calendar; build/interim/clean_crsp_daily, clean_crsp_delists
Outputs:  build/processed/panel.parquet [date, permno, split, y_raw, y_demeaned, y_train_clipped, 19 scaled features, 12 industry dummies].
Done when: Every row has exactly one split label. Target uses returns after the trade day only.

TODO checklist:
- [ ] Target: compound daily returns for 3 months after the trade day, minus the average member
- [ ] Clip at 1st/99th percentile for training rows only (keep unclipped version for evaluation)
- [ ] src/lib/standardize.rank_scale on all 19 features
- [ ] Split labels from src/lib/splits.block_masks, with gaps
- [ ] Industry dummies (ff12) added as extra columns"""
from src.common import load_config
from src.utils.logger import Logger, Color


class PanelBuilder():
    log:    Logger  = Logger().log
    cfg:    dict    = None      # config.yaml

    def __init__(self):
        self.cfg = load_config()

    def run(self):
        '''Build the 3-month target, rank-scale the features and label train, validation and test rows.'''
        raise NotImplementedError("step05_targets_and_panel is not written yet")


if __name__ == '__main__':
    ###################################################################
    '''
    Build the 3-month target, rank-scale the features and label train, validation and test rows.
    The checklist at the top of this file lists what each method must do.
    '''
    ###################################################################
    panelbuilder = PanelBuilder()
    panelbuilder.run()
