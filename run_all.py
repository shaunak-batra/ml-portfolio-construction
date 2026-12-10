"""One command rebuilds everything:  .venv/bin/python run_all.py
Options:  .venv/bin/python run_all.py --from 3 --to 5     (run only steps 3 to 5)
Stops at the first step that fails. Step 06 failing means a leakage test failed: fix before going on."""
import argparse
import subprocess
import sys

from src.utils.logger import Logger, Color

STEPS = [
    'step01_load_and_clean_data',
    'step02_build_universe',
    'step03_price_features',
    'step04_fundamental_features',
    'step05_targets_and_panel',
    'step06_leakage_tests',
    'step07_train_models',
    'step08_backtest',
    'step09_evaluate',
]

if __name__ == '__main__':
    ###################################################################
    '''
    Each step runs as its own process, in order, and reads only the files the earlier steps wrote.
    A step that fails (a check or a leakage test) stops the whole run, so no later number is built on
    a bad input.
    '''
    ###################################################################
    log = Logger().log
    p = argparse.ArgumentParser()
    p.add_argument('--from', dest='first', type=int, default=1)
    p.add_argument('--to', dest='last', type=int, default=len(STEPS))
    a = p.parse_args()
    for i, name in enumerate(STEPS, start=1):
        if a.first <= i <= a.last:
            log.info(Color.apply(f'=== step {i}: {name} ===', Color.BOLD))
            code = subprocess.call([sys.executable, '-m', f'src.{name}'])
            if code != 0:
                log.error(Color.apply(f'step {i} ({name}) failed. Stopping.', Color.RED))
                sys.exit(1)
    log.info(Color.apply('All requested steps finished.', Color.GREEN))
