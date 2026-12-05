"""Date windows for train / validation / test, and the refit schedule."""
import pandas as pd


def windows(cfg):
    d = cfg["dates"]
    return {k: (pd.Timestamp(d[k][0]), pd.Timestamp(d[k][1])) for k in ("train", "validation", "test")}


def block_masks(dates, cfg):
    """Boolean masks (train, validation, test) for a Series of signal dates."""
    w = windows(cfg)
    dates = pd.to_datetime(dates)
    return {k: (dates >= a) & (dates <= b) for k, (a, b) in w.items()}


def check_gaps(cfg):
    """Each block must end at least gap_months before the next one starts."""
    w = windows(cfg)
    gap = pd.DateOffset(months=cfg["dates"]["gap_months"])
    assert w["train"][1] + gap <= w["validation"][0], "train/validation gap too small"
    assert w["validation"][1] + gap <= w["test"][0], "validation/test gap too small"
    return True


def label_end(signal_date, cfg):
    """Date the 3-month target window of a signal ends (approximate, calendar months)."""
    return pd.Timestamp(signal_date) + pd.DateOffset(months=cfg["target"]["horizon_months"])


def refit_dates(signal_dates, cfg):
    """First signal date of every January in `signal_dates` (one per year).
    Step 07 decides which of these it uses (validation and test years). Each refit may use only
    rows whose label ended BEFORE that date."""
    s = pd.Series(pd.to_datetime(signal_dates)).sort_values()
    jan = s[s.dt.month == cfg["dates"]["refit_month"]]
    return list(jan.groupby(jan.dt.year).min())
