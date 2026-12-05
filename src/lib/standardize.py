"""Cross-sectional scaling: rank each feature per date, rescale to -0.5..+0.5, missing = 0."""
import pandas as pd


def rank_scale(panel, cols, date_col="date"):
    out = panel.copy()
    g = out.groupby(date_col)[cols]
    rank = g.rank(method="average")
    count = g.transform("count")
    out[cols] = ((rank - 0.5) / count - 0.5).fillna(0.0)
    return out
