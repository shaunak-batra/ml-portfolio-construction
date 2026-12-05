"""STEP 08: Turn scores into portfolios and returns
Run:      .venv/bin/python -m src.step08_backtest
Purpose:  Run the portfolio engine on each model's scores and on the benchmarks, with costs.
Inputs:   outputs/predictions/scores_*.parquet; build/interim/clean_crsp_daily, clean_crsp_delists; build/interim/universe, calendar; src/lib/portfolio.py
Outputs:  outputs/tables/returns_{strategy}.csv (monthly gross and net), turnover.csv, holdings summary.
Done when: G3: one rebalance checked by hand matches the engine. Random-score test passes.

TODO checklist:
- [ ] Top 20%, equal weight, long only (src/lib/portfolio.select_top)
- [ ] Three overlapping sleeves, netted trades, costs on traded dollars
- [ ] Delisting rule (-30% when missing and performance related)
- [ ] Benchmarks: equal-weighted universe, S&P 500 index, 12-1 momentum top 20%
- [ ] Cost sensitivity at 0, 5, 25, 50 bps and break-even cost"""
from src.common import load_config
from src.utils.logger import Logger, Color


class Backtester():
    log:    Logger  = Logger().log
    cfg:    dict    = None      # config.yaml

    def __init__(self):
        self.cfg = load_config()

    def run(self):
        '''Turn scores into top-20% portfolios with three sleeves and costs, plus the benchmarks.'''
        raise NotImplementedError("step08_backtest is not written yet")


if __name__ == '__main__':
    ###################################################################
    '''
    Turn scores into top-20% portfolios with three sleeves and costs, plus the benchmarks.
    The checklist at the top of this file lists what each method must do.
    '''
    ###################################################################
    backtester = Backtester()
    backtester.run()
