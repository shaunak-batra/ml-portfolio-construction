"""Shared helpers used by every step: folder paths, the config, the logger, parquet read and write.

Rule: no step hard-codes a path or a setting. Everything comes from here or config.yaml.
"""
from pathlib import Path

import pandas as pd
import yaml

from src.utils.logger import Logger, Color

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_final"   # parquet copies of the raw WRDS files, read-only
INTERIM = ROOT / "build" / "interim"
PROCESSED = ROOT / "build" / "processed"
PRED = ROOT / "outputs" / "predictions"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"


def load_config(path=None):
    with open(path or ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def get_logger(name=None):
    """The shared course-style logger (src/utils/logger.py). `name` is kept for older calls."""
    return Logger().log


def save(df, folder, name):
    """Write a DataFrame as parquet and log its shape (our row-count audit trail)."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    df.to_parquet(path, index=False)
    get_logger().info(Color.apply(f"wrote {path.name}  rows={len(df):,}  cols={df.shape[1]}", Color.GREEN))
    return path


def load(folder, name):
    return pd.read_parquet(folder / name)


def raw_path(key, cfg=None):
    cfg = cfg or load_config()
    return RAW / cfg["data"]["raw_files"][key]


def read_raw(key, cfg=None, **kwargs):
    """Read one raw table (parquet) from data_final/ by its config key.
    Pass columns=[...] to load only the columns you need (much faster and lighter on memory)."""
    return pd.read_parquet(raw_path(key, cfg), **kwargs)


def clean_name(key, cfg=None):
    cfg = cfg or load_config()
    return f"{cfg['data']['clean_prefix']}{key}.parquet"
