"""STEP 09: Evaluate and make every table and figure
Run:      .venv/bin/python -m src.step09_evaluate
Purpose:  Compute all metrics and save the tables and figures that go in the report and slides. Every number must trace to a file here.
Inputs:   outputs/tables/returns_*.csv, outputs/predictions/scores_*.parquet, build/processed/panel.parquet
Outputs:  outputs/tables/*.csv and outputs/figures/*.png (cumulative wealth, drawdowns, PCA vs no PCA, explained variance, turnover, decile returns, cost sensitivity).
Done when: G5: a clean rebuild reproduces every number in the report.

TODO checklist:
- [ ] Annual return, volatility, Sharpe, max drawdown, information ratio (src/lib/metrics.py)
- [ ] Rank correlation with Newey-West t-stat, out-of-sample R squared
- [ ] Paired block bootstrap: boosting vs ridge, PCA vs no PCA, ML vs benchmarks
- [ ] Decile return chart and cost sensitivity chart"""
from src.common import load_config
from src.utils.logger import Logger, Color


class Evaluator():
    log:    Logger  = Logger().log
    cfg:    dict    = None      # config.yaml

    def __init__(self):
        self.cfg = load_config()

    def run(self):
        '''Compute every metric, table and figure for the report.'''
        raise NotImplementedError("step09_evaluate is not written yet")


if __name__ == '__main__':
    ###################################################################
    '''
    Compute every metric, table and figure for the report.
    The checklist at the top of this file lists what each method must do.
    '''
    ###################################################################
    evaluator = Evaluator()
    evaluator.run()
