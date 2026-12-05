"""One command rebuilds everything:  python run_all.py
Options:  python run_all.py --from 3 --to 5     (run only steps 3 to 5)
Stops at the first step that fails. Step 06 failing means a leakage test failed: fix before going on."""
import argparse
import subprocess
import sys

STEPS = [
    "step01_load_and_clean_data",
    "step02_build_universe",
    "step03_price_features",
    "step04_fundamental_features",
    "step05_targets_and_panel",
    "step06_leakage_tests",
    "step07_train_models",
    "step08_backtest",
    "step09_evaluate",
]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--from", dest="first", type=int, default=1)
    p.add_argument("--to", dest="last", type=int, default=len(STEPS))
    a = p.parse_args()
    for i, name in enumerate(STEPS, start=1):
        if a.first <= i <= a.last:
            print(f"\n=== step {i}: {name} ===")
            code = subprocess.call([sys.executable, "-m", f"src.{name}"])
            if code != 0:
                sys.exit(f"step {i} ({name}) failed. Stopping.")
    print("\nAll requested steps finished.")
