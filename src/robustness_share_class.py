"""
SENSITIVITY RUN: firm market cap with the missing share classes added back

Run:      .venv/bin/python -m src.robustness_share_class        (about 10 minutes; after run_all.py)
Inputs:   build/interim/* from steps 01 to 03, build/interim/features_fund.parquet and outputs/tables/* of the
          frozen run, outputs/tables/frozen_settings.yaml
Outputs:  outputs/tables/robustness_share_class.csv   frozen run next to the sensitivity run: how many stock-months
                                                      change, net returns, rank IC, Reality Check, bootstrap, the
                                                      settings a new validation tuning would pick, failed checks
          build/robustness_share_class/               the sensitivity run's own copy of the code, build files and
                                                      outputs (ignored by git, safe to delete)
Done when: every step 04 to 09 runs and every check passes, except the step 07 check that a new validation
          tuning picks the frozen settings (the features changed, so it may pick another setting; the test
          years still use the frozen settings, as in the main run).

Why
    Step 04 sums market cap over the firm's share classes (permco), but our daily file holds only S&P 500
    share classes. A firm with another class that is unlisted or outside the index (for example Nike class A,
    Visa class B, Hershey class B) gets too small a cap, so book_to_market, earnings_yield and sales_to_price
    look too cheap. The frozen run keeps this choice; this run measures what it cost.

How
    The frozen pipeline is not touched. This script copies src/ and the step 01 to 03 build files into its
    own folder, sets robustness.share_class.firm_cap = compustat_scaled in that copy's config.yaml, and runs
    steps 04 to 09 there with the frozen settings. Step 04 then scales the signal-day firm cap by Compustat
    cshoq x prccq / our CRSP firm cap at the quarter end, when that ratio is between ratio_min and ratio_max.
    That quarter is public on the signal date, and the step 04 truncated-history test and leakage tests 1 to 5
    run again on the new features. Nothing in outputs/ changes except the one comparison table.
"""
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

from src.common import INTERIM, ROOT, TABLES, load, load_config
from src.utils.logger import Logger, Color

STEPS = ['step04_fundamental_features', 'step05_targets_and_panel', 'step06_leakage_tests',
         'step07_train_models', 'step08_backtest', 'step09_evaluate']
CHECK_FILES = {'step04_fundamental_features': 'step04_checks.csv', 'step05_targets_and_panel': 'step05_checks.csv',
               'step06_leakage_tests': 'leakage_tests.csv', 'step07_train_models': 'step07_checks.csv',
               'step08_backtest': 'step08_checks.csv', 'step09_evaluate': 'step09_checks.csv'}
# the one check allowed to fail: new features may make the validation tuning pick another setting
ALLOWED_FAIL = {'step07_train_models': ['Re-run of the validation tuning picks the frozen settings']}
MODELS = ['ridge', 'ridge_pca', 'boosting', 'boosting_pca']
RATIOS = ['book_to_market', 'earnings_yield', 'sales_to_price']


class ShareClassRobustness():
    log:        Logger          = Logger().log
    cfg:        dict            = None      # config.yaml
    work:       object          = None      # Path of the sensitivity run's folder
    failed:     dict            = None      # per step: the checks that failed in the sensitivity run
    rows:       list            = None      # the comparison table, one entry per line

    def __init__(self):
        self.cfg = load_config()
        self.work = ROOT / self.cfg['robustness']['share_class']['workdir']
        self.failed, self.rows = {}, []

    def make_workspace(self):
        '''
        A fresh copy of the code and the step 01 to 03 build files, with the sensitivity setting in its config.
        Output: build/robustness_share_class/ (deleted and rebuilt on every run)
        '''
        if not (TABLES / 'frozen_settings.yaml').exists():
            raise SystemExit('No frozen_settings.yaml: run the main pipeline first')
        if self.work.exists():
            if ROOT / 'build' not in self.work.parents:
                raise SystemExit(f'{self.work} is not inside build/: refusing to delete it')
            shutil.rmtree(self.work)
        shutil.copytree(ROOT / 'src', self.work / 'src', ignore=shutil.ignore_patterns('__pycache__'))
        (self.work / 'build' / 'interim').mkdir(parents=True)
        for f in INTERIM.glob('*.parquet'):
            if f.name != 'features_fund.parquet':          # the one file this run rebuilds differently
                shutil.copy2(f, self.work / 'build' / 'interim' / f.name)
        (self.work / 'outputs' / 'tables').mkdir(parents=True)
        shutil.copy2(TABLES / 'frozen_settings.yaml', self.work / 'outputs' / 'tables' / 'frozen_settings.yaml')
        cfg = load_config()
        cfg['robustness']['share_class']['firm_cap'] = 'compustat_scaled'
        with open(self.work / 'config.yaml', 'w') as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        self.log.info(Color.apply(f'workspace ready: {self.work}', Color.BLUE))

    def run_steps(self):
        '''Run steps 04 to 09 in the workspace. Stops on any failed check other than the allowed one.'''
        for name in STEPS:
            self.log.info(Color.apply(f'=== sensitivity run: {name} ===', Color.BOLD))
            code = subprocess.call([sys.executable, '-m', f'src.{name}'], cwd=self.work)
            path = self.work / 'outputs' / 'tables' / CHECK_FILES[name]
            if not path.exists():
                raise SystemExit(f'{name} stopped in the sensitivity run before writing its checks')
            checks = pd.read_csv(path)
            # leakage test 5 is PENDING after step 06 and filled in by step 08
            bad = list(checks.loc[checks['status'] == 'FAIL', 'detail'] if 'status' in checks else
                       checks.loc[~checks['passed'], 'check'])
            self.failed[name] = bad
            unexpected = [c for c in bad if c not in ALLOWED_FAIL.get(name, [])]
            if unexpected or (code != 0 and not bad):
                raise SystemExit(f'{name} failed in the sensitivity run: {unexpected or "error"}')
            if bad:
                self.log.info(Color.apply(f'{name}: expected failure: {bad}', Color.YELLOW))

    def add(self, section, measure, model, block, frozen, fix):
        '''Record one line of the comparison table.'''
        self.rows.append({'section': section, 'measure': measure, 'model': model, 'block': block,
                          'frozen': frozen, 'share_class_fix': fix})

    def coverage(self):
        '''How many stock-months get a larger cap, and how far the three price ratios move in rank.'''
        old = load(INTERIM, 'features_fund.parquet')[['date', 'permno'] + RATIOS]
        new = load(self.work / 'build' / 'interim', 'features_fund.parquet')[['date', 'permno'] + RATIOS]
        d = old.merge(new, on=['date', 'permno'], suffixes=('', '_fix'))
        cal = load(INTERIM, 'calendar.parquet')[['signal_date', 'block']].rename(columns={'signal_date': 'date'})
        d = d.merge(cal, on='date', how='left')
        d['changed'] = np.any([(d[f] - d[f + '_fix']).abs() > 1e-12 for f in RATIOS], axis=0)
        for block in ['train', 'validation', 'test', 'all']:
            g = d if block == 'all' else d[d['block'] == block]
            self.add('coverage', 'share of stock-months with a larger firm cap', 'all', block, 0.0,
                     round(g['changed'].mean(), 4))
            self.add('coverage', 'stocks per month with a larger firm cap', 'all', block, 0.0,
                     round(g.groupby('date')['changed'].sum().mean(), 1))
            self.add('coverage', 'stocks with a larger firm cap at least once', 'all', block, 0,
                     int(g.loc[g['changed'], 'permno'].nunique()))
        for f in RATIOS:
            shift = (d.groupby('date')[f].rank(pct=True) - d.groupby('date')[f + '_fix'].rank(pct=True)).abs() * 100
            self.add('coverage', f'median rank shift of {f} in changed stock-months (percentile points)', 'all', 'all',
                     0.0, round(shift[d['changed']].median(), 1))

    def results(self):
        '''The headline numbers of both runs, side by side.'''
        def both(name):
            return pd.read_csv(TABLES / name), pd.read_csv(self.work / 'outputs' / 'tables' / name)

        old, new = both('performance.csv')
        for block in ['validation', 'test']:
            for m in MODELS + ['universe_ew']:
                a = old[(old['strategy'] == m) & (old['block'] == block)]['ann_net'].iloc[0]
                b = new[(new['strategy'] == m) & (new['block'] == block)]['ann_net'].iloc[0]
                self.add('results', 'annual net return (base cost)', m, block, a, b)
        old, new = both('rank_correlation.csv')
        for col, label in [('mean_rank_corr', 'mean monthly rank IC'), ('nw_t', 'rank IC Newey-West t')]:
            for block in ['validation', 'test']:
                for m in MODELS:
                    a = old[(old['model'] == m) & (old['block'] == block)][col].iloc[0]
                    b = new[(new['model'] == m) & (new['block'] == block)][col].iloc[0]
                    self.add('results', label, m, block, a, b)
        old, new = both('reality_check.csv')
        for (_, a), (_, b) in zip(old.iterrows(), new.iterrows()):
            self.add('results', 'Reality Check p-value (best model)', f"vs {a['benchmark']}", a['block'],
                     f"{a['p_value']} ({a['best']})", f"{b['p_value']} ({b['best']})")
        old, new = both('bootstrap_tests.csv')
        for (_, a), (_, b) in zip(old.iterrows(), new.iterrows()):
            pair = f"{a['a']} - {a['b']}"
            self.add('results', 'bootstrap: mean annual net difference', pair, a['block'], a['mean_diff_x12'], b['mean_diff_x12'])
            self.add('results', 'bootstrap: Holm-adjusted p-value', pair, a['block'], a['p_holm'], b['p_holm'])

    def settings_and_checks(self):
        '''The settings a new validation tuning would pick, and the checks that failed.'''
        with open(TABLES / 'frozen_settings.yaml') as f:
            frozen = yaml.safe_load(f)['models']
        with open(self.work / 'outputs' / 'tables' / 'proposed_settings.yaml') as f:
            proposed = yaml.safe_load(f)['models']
        for m in MODELS:
            self.add('settings', 'setting picked by the validation tuning (test years use the frozen one)', m,
                     'validation', frozen[m]['setting'], proposed[m]['setting'])
        for name in STEPS:
            self.add('checks', 'failed checks', name, 'all', 'none', '; '.join(self.failed[name]) or 'none')

    def save(self):
        '''Output: outputs/tables/robustness_share_class.csv'''
        out = pd.DataFrame(self.rows)
        out.to_csv(TABLES / 'robustness_share_class.csv', index=False)
        net = out[(out['measure'] == 'annual net return (base cost)') & (out['block'] == 'test')]
        self.log.info(Color.apply('test years, annual net return, frozen vs share-class fix:\n' +
                                  net[['model', 'frozen', 'share_class_fix']].to_string(index=False), Color.BLUE))
        self.log.info(Color.apply(f'written: {TABLES / "robustness_share_class.csv"} ({len(out)} rows)', Color.GREEN))


if __name__ == '__main__':
    ###################################################################
    '''
    The sensitivity run for the share-class gap in firm market cap. It is not part of run_all.py and it
    changes no frozen number: it builds its own copy, reruns steps 04 to 09 there with the frozen settings,
    and writes one table that puts both runs side by side.
    '''
    ###################################################################
    rob = ShareClassRobustness()

    '''
    1. A fresh copy of the code and of the step 01 to 03 build files in build/robustness_share_class/, with
       firm_cap = compustat_scaled in its config.yaml.
    '''
    rob.make_workspace()

    '''
    2. Steps 04 to 09 in that copy. Every check must pass (including the truncated-history test and the
       five leakage tests), except the step 07 check that a new tuning picks the frozen settings: the
       features changed, so it may not. The test years use the frozen settings either way.
    '''
    rob.run_steps()

    '''
    3. The comparison: how many stock-months changed and by how much, the headline results of both runs,
       the settings a new tuning would pick, and the checks that failed.
    '''
    rob.coverage()
    rob.results()
    rob.settings_and_checks()
    rob.save()
