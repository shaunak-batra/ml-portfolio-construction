"""
STEP 06: the leakage tests that must pass before any model is run

Run:      .venv/bin/python -m src.step06_leakage_tests        (about a minute)
Inputs:   build/processed/panel.parquet, build/interim/features_price, features_fund, calendar,
          and the step 03 and step 04 code (to rebuild features from cut data)
Outputs:  outputs/tables/leakage_tests.csv   [test, detail, value, limit, status]   status PASS, FAIL or PENDING
Done when: tests 1 to 4 pass. Test 5 needs the portfolio engine and is run in step 08.
          run_all.py stops here if any test fails. Re-run after every change to features or the target.

The five tests (docs/02_final_proposal.md, section 13)
    1. Truncated history. Rebuild the features on chosen signal dates using only data up to that date
       (daily rows up to the date for price features, quarters public by the date for accounting
       features) and compare with the saved feature tables. Equal values mean no feature looked ahead.
       Steps 03 and 04 run this on a few dates; this step uses other dates.
    2. Target not in a feature. No feature column is a target column, and no feature is close to the
       target: the average same-date rank correlation of every feature with the target on training rows
       must be far from 1 (real signals are around 0.05; a leaked target would be near 1).
    3. No training label ends after the fit date. For every January refit, the rows the model may learn
       from (src/lib/splits.Splits.train_mask) all have window_end before the fit date, and none of the dates it
       scores is among them. Every validation and test date is scored exactly once.
    4. Scaling and PCA use training rows only. Rank scaling uses only the stocks of the same date, so
       a date rescaled on its own must equal the panel. For PCA: fit ridge + PCA on the training rows of
       a refit, then replace every non-training row with random numbers and fit again; the PCA axes and
       the ridge coefficients must be identical.
    5. Random scores earn about the equal-weighted universe return minus costs (step 08).
"""
import numpy as np
import pandas as pd

from src.common import INTERIM, PROCESSED, TABLES, load, load_config
from src.lib.models import Models
from src.lib.splits import Splits
from src.lib.standardize import Standardize
from src.step03_price_features import PriceFeatures
from src.step04_fundamental_features import FundamentalFeatures
from src.utils.logger import Logger, Color


class LeakageTests():
    log:        Logger          = Logger().log
    cfg:        dict            = None      # config.yaml
    panel:      pd.DataFrame    = None      # build/processed/panel.parquet
    calendar:   pd.DataFrame    = None
    features:   list            = None      # the 19 scaled feature names
    dummies:    list            = None      # industry dummy names
    results:    list            = None      # one dict per test line

    def __init__(self):
        self.cfg = load_config()
        f = self.cfg['features']
        self.features = f['price'] + f['fundamental']
        self.results = []
        TABLES.mkdir(parents=True, exist_ok=True)

    def add(self, test, detail, value, limit, status):
        '''Record one test line and log it in green (PASS), red (FAIL) or yellow (PENDING).'''
        self.results.append({'test': test, 'detail': detail, 'value': value, 'limit': limit, 'status': status})
        color = {'PASS': Color.GREEN, 'FAIL': Color.RED}.get(status, Color.YELLOW)
        self.log.info(Color.apply(f'{status}  test {test}: {detail}: {value} (limit {limit})', color))

    def load_inputs(self):
        '''Read the model panel and the calendar; find the industry dummy columns.'''
        self.panel = load(PROCESSED, 'panel.parquet')
        self.calendar = load(INTERIM, 'calendar.parquet')
        self.dummies = [c for c in self.panel.columns if c.startswith('ind_')]

    def block_dates(self, quantiles):
        '''Signal dates at the given positions (0..1) inside each of train, validation and test.'''
        out = []
        for b in ['train', 'validation', 'test']:
            d = self.calendar.loc[self.calendar['block'] == b, 'signal_date'].reset_index(drop=True)
            out += [d.iloc[int(q * (len(d) - 1))] for q in quantiles]
        return out

    @staticmethod
    def max_diff(saved, rebuilt, cols):
        '''Largest absolute difference between two tables on (date, permno); inf if missing values differ.'''
        both = saved.merge(rebuilt, on=['date', 'permno'], suffixes=('', '_cut'))
        worst = 0.0
        for c in cols:
            if not (both[c].isna() == both[c + '_cut'].isna()).all():
                return np.inf, len(both)
            worst = max(worst, (both[c] - both[c + '_cut']).abs().max(skipna=True))
        return worst, len(both)

    # ------------------------------------------------------------------ test 1

    def test_truncated_history(self):
        '''Rebuild price features on 6 dates and accounting features on every 5th date from cut data.'''
        cols = self.cfg['features']['price']
        saved = load(INTERIM, 'features_price.parquet')
        pf = PriceFeatures()
        pf.load_inputs()
        dates = self.block_dates([0.25, 0.75])
        worst, n = 0.0, 0
        for d in dates:
            cut = PriceFeatures()
            cut.daily, cut.ff, cut.universe = pf.daily[pf.daily['date'] <= d], pf.ff, pf.universe
            cut.prepare(cut.daily)
            w, k = self.max_diff(saved[saved['date'] == d], cut.compute([d]), cols)
            worst, n = max(worst, w), n + k
        del pf
        self.add(1, f'price features rebuilt from daily rows up to the date ({len(dates)} dates, {n:,} stock-dates)',
                 f'{worst:.1e}', '< 1e-9', 'PASS' if worst < 1e-9 else 'FAIL')

        cols = self.cfg['features']['fundamental']
        saved = load(INTERIM, 'features_fund.parquet')
        ff = FundamentalFeatures()
        ff.load_inputs()
        dates = list(self.calendar['signal_date'].iloc[2::5])
        worst, n = 0.0, 0
        for d in dates:
            rebuilt = ff.compute(ff.quarters[ff.quarters['available_date'] <= d], [d])
            w, k = self.max_diff(saved[saved['date'] == d], rebuilt[['date', 'permno'] + cols], cols)
            worst, n = max(worst, w), n + k
        self.add(1, f'accounting features rebuilt from quarters public by the date ({len(dates)} dates, {n:,} stock-dates)',
                 f'{worst:.1e}', '< 1e-9', 'PASS' if worst < 1e-9 else 'FAIL')

    # ------------------------------------------------------------------ test 2

    def test_target_not_in_features(self):
        '''No target column among the features; no feature close to the target on training rows.'''
        targets = [c for c in self.panel.columns if c.startswith('y_')]
        overlap = sorted(set(targets) & set(self.features + self.dummies))
        self.add(2, 'target columns used as features', len(overlap), 0, 'PASS' if not overlap else 'FAIL')

        p = self.panel[self.panel['split'] == 'train']
        y_rank = p.groupby('date')['y_demeaned'].rank()
        ic = {}
        for c in self.features:
            ic[c] = pd.concat([p[c], y_rank], axis=1).groupby(p['date']).corr().xs(c, level=1)['y_demeaned'].mean()
        worst = max(ic, key=lambda k: abs(ic[k]))
        self.add(2, f'largest average same-date rank correlation of a feature with the target ({worst}), training rows',
                 round(ic[worst], 4), '|corr| < 0.2', 'PASS' if abs(ic[worst]) < 0.2 else 'FAIL')
        pd.Series(ic, name='mean_rank_corr_train').round(4).to_csv(TABLES / 'leakage_test2_feature_target_corr.csv',
                                                                   index_label='feature')

    # ------------------------------------------------------------------ test 3

    def test_label_timing(self):
        '''Every refit learns only from rows whose label ended before the fit date.'''
        plan = Splits.refit_plan(self.calendar, self.cfg)
        scored = plan['score_date'].value_counts()
        n_val_test = int(self.calendar['block'].isin(['validation', 'test']).sum())
        ok = len(scored) == n_val_test and (scored == 1).all() and plan['fit_date'].notna().all()
        self.add(3, 'validation and test dates scored exactly once by a refit', f'{len(scored)} of {n_val_test}',
                 'all, once each', 'PASS' if ok else 'FAIL')

        late, overlap, rows = 0, 0, []
        for fit_date, g in plan.groupby('fit_date'):
            m = Splits.train_mask(self.panel, fit_date)
            late += int((self.panel.loc[m, 'window_end'] >= fit_date).sum())
            overlap += int(self.panel.loc[m, 'date'].isin(g['score_date']).sum())
            rows.append({'fit_date': fit_date.date(), 'train_rows': int(m.sum()),
                         'last_label_end': self.panel.loc[m, 'window_end'].max().date(),
                         'first_score': g['score_date'].min().date(), 'last_score': g['score_date'].max().date()})
        pd.DataFrame(rows).to_csv(TABLES / 'refit_plan.csv', index=False)
        self.add(3, f'training rows whose label ends on or after the fit date ({len(rows)} refits)', late, 0,
                 'PASS' if late == 0 else 'FAIL')
        self.add(3, 'training rows on a date the same model scores', overlap, 0, 'PASS' if overlap == 0 else 'FAIL')

    # ------------------------------------------------------------------ test 4

    def test_scaling_and_pca(self):
        '''Rank scaling is per date; PCA and ridge depend only on training rows.'''
        raw = load(INTERIM, 'features_price.parquet').merge(load(INTERIM, 'features_fund.parquet'), on=['date', 'permno'])
        worst = 0.0
        for d in self.block_dates([0.5]):
            alone = Standardize.rank_scale(raw[raw['date'] == d], self.features).sort_values('permno')
            panel = self.panel[self.panel['date'] == d].sort_values('permno')
            worst = max(worst, np.abs(alone[self.features].to_numpy() - panel[self.features].to_numpy()).max())
        self.add(4, 'a date rank-scaled on its own equals the panel (3 dates)', f'{worst:.1e}', '0',
                 'PASS' if worst == 0 else 'FAIL')

        fit_date = Splits.refit_plan(self.calendar, self.cfg)['fit_date'].max()
        rng = np.random.default_rng(self.cfg['project']['seed'])
        noisy = self.panel.copy()
        m = Splits.train_mask(self.panel, fit_date)
        noisy.loc[~m, self.features] = rng.uniform(-0.5, 0.5, size=((~m).sum(), len(self.features)))
        noisy.loc[~m, 'y_fit'] = rng.normal(size=(~m).sum())

        fitted = []
        for p in [self.panel, noisy]:
            rows = Splits.train_mask(p, fit_date)
            model = Models.make_model('ridge', self.features, self.dummies, use_pca=True, pca_variance=0.9,
                               params={'alpha': 1.0}, seed=self.cfg['project']['seed'])
            model.fit(p.loc[rows, self.features + self.dummies], p.loc[rows, 'y_fit'])
            fitted.append((model.named_steps['pre'].named_transformers_['num'].components_, model.named_steps['est'].coef_))
        same = (fitted[0][0].shape == fitted[1][0].shape and np.array_equal(fitted[0][0], fitted[1][0])
                and np.array_equal(fitted[0][1], fitted[1][1]))
        self.add(4, f'PCA axes and ridge coefficients unchanged when non-training rows are random (fit {fit_date.date()}, {int(m.sum()):,} training rows)',
                 'identical' if same else 'different', 'identical', 'PASS' if same else 'FAIL')

    def test_random_scores(self):
        '''Test 5 needs the portfolio engine, so step 08 runs it and replaces this PENDING line.'''
        self.add(5, 'random scores earn about the equal-weighted universe return minus costs', 'not run',
                 'run in step 08', 'PENDING')

    def save(self):
        '''Output: outputs/tables/leakage_tests.csv, one line per test'''
        out =pd.DataFrame(self.results)
        out.to_csv(TABLES / 'leakage_tests.csv', index=False)
        return out


if __name__ == '__main__':
    ###################################################################
    '''
    Step 06 tries to catch any way future information could reach a feature or a training row. No model
    is trained or tuned until tests 1 to 4 pass. Each test writes its numbers to outputs/tables/.
    '''
    ###################################################################
    lt = LeakageTests()
    lt.load_inputs()

    '''
    1. Truncated history: rebuild features with the future cut off and compare with the saved tables.
    '''
    lt.test_truncated_history()

    '''
    2. The target is not a feature, and no feature behaves like one.
    '''
    lt.test_target_not_in_features()

    '''
    3. Label timing: every January refit learns only from rows whose 3-month label had ended before the
       fit date, and never from a date it scores. The full refit plan is saved to refit_plan.csv.
    '''
    lt.test_label_timing()

    '''
    4. Scaling and PCA: rank scaling uses one date at a time; PCA and ridge fitted on training rows do not
       change when every other row is replaced by random numbers.
    '''
    lt.test_scaling_and_pca()

    '''
    5. Random scores: needs the portfolio engine, so it is recorded as pending and run in step 08.
    '''
    lt.test_random_scores()

    results = lt.save()
    if (results['status'] == 'FAIL').any():
        raise SystemExit('Leakage test failed: see outputs/tables/leakage_tests.csv. Do not train any model.')
    lt.log.info(Color.apply('Step 06 done: leakage tests 1 to 4 pass (test 5 runs in step 08)', Color.GREEN))
