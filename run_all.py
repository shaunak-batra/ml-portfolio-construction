"""One command rebuilds everything:  .venv/bin/python run_all.py
Options:  .venv/bin/python run_all.py --from 3 --to 5     (run only steps 3 to 5)
Stops at the first step that fails. Step 06 failing means a leakage test failed: fix before going on.
Before step 01, every raw file in data_final/ is checked against data_final/MANIFEST.csv (present, same row count)."""
import argparse
import subprocess
import sys

import pandas as pd
import pyarrow.parquet as pq

from src.common import RAW, load_config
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



def check_raw_data(log):
    """Input: data_final/ and its MANIFEST.csv. Output: True if every file named in config.yaml
    (data.raw_files) is there with the row count the manifest recorded when the files were made."""
    if not (RAW / 'MANIFEST.csv').exists():
        nested = RAW / 'data_final' / 'MANIFEST.csv'
        hint = ' It is one level too deep: move the files up out of data_final/data_final/.' if nested.exists() else ''
        log.error(Color.apply(f'{RAW} or its MANIFEST.csv is missing.{hint} See README, section "Set up".', Color.RED))
        return False
    rows = pd.read_csv(RAW / 'MANIFEST.csv').set_index('parquet')['rows']
    bad = []
    for name in load_config()['data']['raw_files'].values():
        path = RAW / name
        if not path.exists():
            bad.append(f'{name}: missing')
        elif pq.ParquetFile(path).metadata.num_rows != rows[name]:
            bad.append(f'{name}: {pq.ParquetFile(path).metadata.num_rows:,} rows, manifest says {rows[name]:,}')
    for b in bad:
        log.error(Color.apply(b, Color.RED))
    if not bad:
        log.info(Color.apply(f'data_final: all {len(load_config()["data"]["raw_files"])} raw files present, row counts match MANIFEST.csv', Color.GREEN))
    return not bad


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
    ###################################################################
    '''
    Step 01 is the only step that reads data_final/. Checking the files first turns a missing or
    half-copied file into one clear message instead of an error deep inside the cleaning code.
    '''
    ###################################################################
    if a.first <= 1 and not check_raw_data(log):
        sys.exit(1)
    for i, name in enumerate(STEPS, start=1):
        if a.first <= i <= a.last:
            log.info(Color.apply(f'=== step {i}: {name} ===', Color.BOLD))
            code = subprocess.call([sys.executable, '-m', f'src.{name}'])
            if code != 0:
                log.error(Color.apply(f'step {i} ({name}) failed. Stopping.', Color.RED))
                sys.exit(1)
    log.info(Color.apply('All requested steps finished.', Color.GREEN))
