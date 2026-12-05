"""STEP 06: Five leakage tests
Run:      .venv/bin/python -m src.step06_leakage_tests
Purpose:  Prove that nothing from the future reaches a feature or a training row. Run before any model.
Inputs:   build/processed/panel.parquet, build/interim/*
Outputs:  Pass/fail printed and saved to outputs/tables/leakage_tests.csv. run_all.py stops if any test fails.
Done when: G2: all five pass. Re-run after every change to features or the target.

TODO checklist:
- [ ] 1. Features built from truncated history match the full-history values
- [ ] 2. The target never appears in any feature
- [ ] 3. No training label ends after the date we fit the model
- [ ] 4. Scaling and PCA use training rows only
- [ ] 5. Random scores earn about the equal-weighted universe return minus costs (needs step 08 engine)"""
from src.common import load_config
from src.utils.logger import Logger, Color


class LeakageTests():
    log:    Logger  = Logger().log
    cfg:    dict    = None      # config.yaml

    def __init__(self):
        self.cfg = load_config()

    def run(self):
        '''Run the five tests that prove no future information reaches a feature or a training row.'''
        raise NotImplementedError("step06_leakage_tests is not written yet")


if __name__ == '__main__':
    ###################################################################
    '''
    Run the five tests that prove no future information reaches a feature or a training row.
    The checklist at the top of this file lists what each method must do.
    '''
    ###################################################################
    leakagetests = LeakageTests()
    leakagetests.run()
