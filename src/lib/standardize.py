"""Cross-sectional scaling: rank each feature per date, rescale to -0.5..+0.5, missing = 0."""
import pandas as pd


class Standardize():

    @staticmethod
    def rank_scale(panel, cols, date_col='date'):
        '''
        Input:
        panel (DataFrame) - one row per stock and date
        cols (list) - feature columns to scale
        date_col (str) - the date column; ranks use only the stocks of the same date

        Output: a copy of panel with each feature replaced by (rank - 0.5) / count - 0.5, so values run
                from just above -0.5 to just below +0.5; a missing value becomes 0 (the middle rank)
        '''
        out = panel.copy()
        g = out.groupby(date_col)[cols]
        rank = g.rank(method='average')
        count = g.transform('count')
        out[cols] = ((rank - 0.5) / count - 0.5).fillna(0.0)
        return out
