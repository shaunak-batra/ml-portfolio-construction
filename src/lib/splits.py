"""Date windows for train / validation / test, and the January refit plan."""
import pandas as pd


class Splits():

    @staticmethod
    def windows(cfg):
        '''Output: dict train / validation / test -> (first date, last date) from config.yaml -> dates.'''
        d = cfg['dates']
        return {k: (pd.Timestamp(d[k][0]), pd.Timestamp(d[k][1])) for k in ('train', 'validation', 'test')}

    @staticmethod
    def block_masks(dates, cfg):
        '''
        Input: dates (Series) - signal dates
        Output: dict train / validation / test -> boolean mask over dates
        '''
        w = Splits.windows(cfg)
        dates = pd.to_datetime(dates)
        return {k: (dates >= a) & (dates <= b) for k, (a, b) in w.items()}

    @staticmethod
    def refit_plan(calendar, cfg):
        '''
        Which model scores which signal date. Every validation and test signal date is scored by the model
        fitted on the January signal date of the same year (expanding window, refits from dates.first_refit).
        Input: calendar (DataFrame) - build/interim/calendar.parquet
        Output: DataFrame [fit_date, score_date]
        '''
        cal = calendar[calendar['block'].isin(['validation', 'test'])][['signal_date']].rename(columns={'signal_date': 'score_date'})
        jan = calendar[(calendar['signal_date'].dt.month == cfg['dates']['refit_month'])
                       & (calendar['signal_date'] >= pd.Timestamp(cfg['dates']['first_refit']))]
        jan = jan.assign(year=jan['signal_date'].dt.year)[['year', 'signal_date']].rename(columns={'signal_date': 'fit_date'})
        plan = cal.assign(year=cal['score_date'].dt.year).merge(jan, on='year', how='left')
        return plan[['fit_date', 'score_date']].reset_index(drop=True)

    @staticmethod
    def train_mask(panel, fit_date):
        '''
        Rows a model fitted on fit_date may learn from: the 3-month label ended before fit_date
        (window_end < fit_date) and the target exists. Any split label qualifies (expanding window).
        Input: panel (DataFrame) - build/processed/panel.parquet; fit_date (Timestamp)
        Output: boolean Series over panel rows
        '''
        return (panel['window_end'] < pd.Timestamp(fit_date)) & panel['y_fit'].notna()
