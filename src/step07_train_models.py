"""
STEP 07: tune ridge and boosting, each with and without PCA, on the validation years, then score with January refits

Run:      .venv/bin/python -m src.step07_train_models            tune on validation, score validation (about a minute)
          .venv/bin/python -m src.step07_train_models --freeze   write frozen_settings.yaml from the validation run, stop
          After the freeze is committed and tagged, the plain run also scores the test years with the frozen settings.
Inputs:   build/processed/panel.parquet, build/interim/calendar.parquet, config.yaml -> models
Outputs:  outputs/tables/validation_results.csv     one row per model and setting: validation rank correlation and more
          outputs/tables/proposed_settings.yaml     the setting the selection rule picks for each model
          outputs/tables/frozen_settings.yaml       written only by --freeze; its presence switches on the test years
          outputs/tables/pca_variance_study.csv     per refit: components needed for 80 / 90 / 95% of the variance
          outputs/tables/pca_loadings.csv           first refit: weight of each feature in the leading components
          outputs/tables/model_fits.csv             one row per model refit: training rows, last label end, components
          outputs/tables/shuffled_target_test.csv   ridge fitted on a target shuffled within each date
          outputs/tables/step07_checks.csv          every check, its value, its limit, pass or fail
          outputs/figures/pca_explained_variance.png
          outputs/predictions/scores_{ridge,ridge_pca,boosting,boosting_pca}.parquet  [date, permno, block, fit_date, score]
Done when: every check passes; validation scores exist; after the freeze, test scores exist and the re-run of the
           tuning picks exactly the frozen settings.

Rules
    Refits      src/lib/splits.Splits.refit_plan: every validation and test date is scored by the model fitted on the
                January signal date of its year. Splits.train_mask: that model learns from every row whose 3-month label
                ended before the fit date (expanding window). PCA sits inside the model pipeline, so it is fitted on the
                same training rows and refitted every January; the industry dummies join after PCA.
    Target      models fit y_fit (clipped at the 1st / 99th percentile per date); evaluation uses y_demeaned.
    Tuning      validation years only (Jan 2012 to Sep 2015, 4 refits). The setting with the best mean monthly rank
                correlation between score and y_demeaned wins; a setting within models.tie_tolerance of the best is a
                tie, and a tie goes to the simpler setting (order written in config.yaml before the first run).
    Grids       ridge: 5 alphas; boosting: 8 combinations; each PCA model crosses its grid with the 3 variance levels.
    Test years  scored only when outputs/tables/frozen_settings.yaml exists, always with the frozen settings, never
                tuned. The tuning still re-runs on validation and must pick the same settings (a reproducibility check).
"""
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA

from src.common import FIGURES, INTERIM, PRED, PROCESSED, ROOT, TABLES, load, load_config
from src.lib.metrics import Metrics
from src.lib.models import Models
from src.lib.splits import Splits
from src.utils.logger import Logger, Color

MODELS = ['ridge', 'ridge_pca', 'boosting', 'boosting_pca']


class ModelTrainer():
    log:        Logger          = Logger().log
    cfg:        dict            = None      # config.yaml
    mcfg:       dict            = None      # config.yaml -> models
    panel:      pd.DataFrame    = None      # build/processed/panel.parquet
    calendar:   pd.DataFrame    = None
    num:        list            = None      # the 19 scaled features (PCA acts on these)
    dum:        list            = None      # industry dummies (added after PCA)
    fits:       dict            = None      # block -> list of (fit_date, training rows, scored rows)
    results:    pd.DataFrame    = None      # validation_results.csv
    chosen:     dict            = None      # model -> picked setting (this run)
    frozen:     dict            = None      # model -> frozen setting (None before the freeze)
    scores:     dict            = None      # model -> saved scores
    fitLog:     list            = None      # one dict per model refit
    checks:     list            = None

    def __init__(self):
        self.cfg = load_config()
        self.mcfg = self.cfg['models']
        self.num = self.cfg['features']['price'] + self.cfg['features']['fundamental']
        self.scores, self.fitLog, self.checks = {}, [], []
        for folder in (TABLES, FIGURES, PRED):
            folder.mkdir(parents=True, exist_ok=True)

    def load_inputs(self):
        '''Read the panel and the calendar; find the training and scored rows of every January refit.'''
        self.panel = load(PROCESSED, 'panel.parquet')
        self.calendar = load(INTERIM, 'calendar.parquet')
        self.dum = [c for c in self.panel.columns if c.startswith('ind_')]
        plan = Splits.refit_plan(self.calendar, self.cfg)
        block_of = self.calendar.set_index('signal_date')['block']
        self.fits = {'validation': [], 'test': []}
        for fit_date, g in plan.groupby('fit_date'):
            block = block_of[g['score_date'].iloc[0]]
            train = Splits.train_mask(self.panel, fit_date).to_numpy()
            scored = self.panel['date'].isin(g['score_date']).to_numpy()
            self.fits[block].append((fit_date, train, scored))
        for b, f in self.fits.items():
            self.log.info(Color.apply(f'{b}: {len(f)} refits, training rows {f[0][1].sum():,} to {f[-1][1].sum():,}', Color.BLUE))

    # ------------------------------------------------------------------ settings

    def candidates(self, model):
        '''
        Input: model (str) - ridge, ridge_pca, boosting or boosting_pca
        Output: list of settings, each a dict with kind, pca_variance (None without PCA), params, label and
                simplicity (0 = simplest; the order written in config.yaml)
        '''
        kind = 'ridge' if model.startswith('ridge') else 'boosting'
        levels = self.mcfg['pca']['variance_levels'] if model.endswith('_pca') else [None]
        if kind == 'ridge':
            grid = [{'alpha': a} for a in self.mcfg['ridge']['alphas']]
        else:
            b = self.mcfg['boosting']
            grid = [{'max_depth': d, 'max_iter': n, 'learning_rate': lr, 'min_samples_leaf': b['min_samples_leaf']}
                    for d in b['max_depth'] for n in b['max_iter'] for lr in b['learning_rate']]
        out = []
        for v in levels:
            for g in grid:
                key = (v or 0,) + ((-g['alpha'],) if kind == 'ridge' else (g['max_depth'], g['max_iter'], g['learning_rate']))
                label = ', '.join(([f'pca={v}'] if v else []) + [f'{k}={x}' for k, x in g.items() if k != 'min_samples_leaf'])
                out.append({'model': model, 'kind': kind, 'pca_variance': v, 'params': g, 'label': label, 'key': key})
        for rank, c in enumerate(sorted(out, key=lambda c: c['key'])):
            c['simplicity'] = rank
        return out

    # ------------------------------------------------------------------ fitting and scoring

    def score(self, setting, block, y=None, log_fits=False):
        '''
        Fit one setting at every January refit of a block and score the dates that refit is used for.
        Input: setting (dict) - from candidates(); block (str) - validation or test;
               y (array) - target to fit (default: y_fit); log_fits (bool) - record each refit in model_fits.csv
        Output: DataFrame [date, permno, block, fit_date, score]
        '''
        y = self.panel['y_fit'].to_numpy() if y is None else y
        X = self.panel[self.num + self.dum]
        out = []
        for fit_date, train, scored in self.fits[block]:
            model = Models.make_model(setting['kind'], self.num, self.dum, use_pca=setting['pca_variance'] is not None,
                                      pca_variance=setting['pca_variance'], params=setting['params'],
                                      seed=self.cfg['project']['seed'])
            model.fit(X[train], y[train])
            rows = self.panel.loc[scored, ['date', 'permno']].assign(block=block, fit_date=fit_date,
                                                                      score=model.predict(X[scored]))
            out.append(rows)
            if log_fits:
                pca = model.named_steps['pre'].named_transformers_['num']
                self.fitLog.append({'model': setting['model'], 'block': block, 'fit_date': fit_date.date(),
                                    'train_rows': int(train.sum()),
                                    'last_label_end': self.panel.loc[train, 'window_end'].max().date(),
                                    'scored_dates': int(rows['date'].nunique()), 'scored_rows': len(rows),
                                    'components': int(pca.n_components_) if setting['pca_variance'] else len(self.num),
                                    'variance_kept': round(float(pca.explained_variance_ratio_.sum()), 4)
                                                     if setting['pca_variance'] else 1.0})
        return pd.concat(out, ignore_index=True)

    def evaluate(self, scores):
        '''
        Input: scores (DataFrame) - date, permno, score
        Output: dict - months, mean / std of the monthly rank correlation with y_demeaned, its Newey-West t-stat,
                share of months above zero, out-of-sample R squared
        '''
        d = scores.merge(self.panel[['date', 'permno', 'y_demeaned']], on=['date', 'permno'])
        rc = Metrics.rank_correlation_by_date(d[['date', 'score', 'y_demeaned']], 'score', 'y_demeaned')
        return {'months': len(rc), 'mean_rank_corr': rc.mean(), 'std_rank_corr': rc.std(),
                'nw_t': Metrics.newey_west_tstat(rc, lags=self.cfg['evaluation']['newey_west_lags']),
                'share_positive': (rc > 0).mean(), 'oos_r2': Metrics.oos_r2(d['y_demeaned'], d['score'])}

    # ------------------------------------------------------------------ tuning on validation

    def tune(self):
        '''Every setting of every model on the validation years. Output: validation_results.csv'''
        rows = []
        for model in MODELS:
            for c in self.candidates(model):
                r = self.evaluate(self.score(c, 'validation'))
                rows.append({'model': model, 'setting': c['label'], 'simplicity': c['simplicity'], **r})
            best = max(r['mean_rank_corr'] for r in rows if r['model'] == model)
            self.log.info(Color.apply(f'{model}: {len(self.candidates(model))} settings, best mean rank corr {best:.4f}', Color.BLUE))
        self.results = pd.DataFrame(rows)
        self.results.round(6).to_csv(TABLES / 'validation_results.csv', index=False)

    def choose(self):
        '''
        The selection rule: best mean monthly rank correlation; within tie_tolerance of the best, the simplest.
        Output: proposed_settings.yaml
        '''
        tol = self.mcfg['tie_tolerance']
        self.chosen = {}
        for model in MODELS:
            g = self.results[self.results['model'] == model]
            best = g['mean_rank_corr'].max()
            pick = g[g['mean_rank_corr'] >= best - tol].sort_values('simplicity').iloc[0]
            c = [c for c in self.candidates(model) if c['label'] == pick['setting']][0]
            self.chosen[model] = {'kind': c['kind'], 'pca_variance': c['pca_variance'], 'params': c['params'],
                                  'setting': c['label'], 'validation_mean_rank_corr': round(float(pick['mean_rank_corr']), 6),
                                  'best_mean_rank_corr': round(float(best), 6)}
            self.log.info(Color.apply(f'{model}: picked {c["label"]} (mean rank corr {pick["mean_rank_corr"]:.4f}, '
                                      f'best {best:.4f})', Color.GREEN))
        with open(TABLES / 'proposed_settings.yaml', 'w') as f:
            yaml.safe_dump({'rule': f"best validation mean monthly rank correlation; within {tol} of the best "
                                    f"the simplest setting wins", 'models': self.chosen}, f, sort_keys=False)

    def freeze(self):
        '''Write frozen_settings.yaml from this validation run, with the date and the git commit it came from.
        Refuses if the file exists: the freeze happens once and is never rewritten.'''
        if (TABLES / 'frozen_settings.yaml').exists():
            raise SystemExit('frozen_settings.yaml exists: the settings are already frozen and are never rewritten')
        commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        with open(TABLES / 'frozen_settings.yaml', 'w') as f:
            yaml.safe_dump({'frozen_on': str(pd.Timestamp.today().date()), 'from_commit': commit,
                            'rule': f"best validation mean monthly rank correlation; within {self.mcfg['tie_tolerance']} "
                                    f"of the best the simplest setting wins",
                            'models': self.chosen}, f, sort_keys=False)
        self.log.info(Color.apply('frozen_settings.yaml written. Commit it, tag it (git tag freeze), then run step 07 '
                                  'again to score the test years once.', Color.YELLOW))

    def load_frozen(self):
        '''Read frozen_settings.yaml if it exists. Output: True when the test years may be scored'''
        path = TABLES / 'frozen_settings.yaml'
        if not path.exists():
            self.log.info(Color.apply('no frozen_settings.yaml: only the validation years are scored', Color.YELLOW))
            return False
        with open(path) as f:
            self.frozen = yaml.safe_load(f)['models']
        return True

    # ------------------------------------------------------------------ PCA study

    def pca_study(self, blocks):
        '''
        PCA on the training rows of each refit: how many components 80 / 90 / 95% of the variance need, and the
        loadings of the first refit. Output: pca_variance_study.csv, pca_loadings.csv, pca_explained_variance.png
        '''
        X = self.panel[self.num].to_numpy()
        rows, first = [], None
        for block in blocks:
            for fit_date, train, _ in self.fits[block]:
                pca = PCA(svd_solver='full').fit(X[train])
                cum = np.cumsum(pca.explained_variance_ratio_)
                for level in self.mcfg['pca']['variance_levels']:
                    n = int(np.searchsorted(cum, level, side='right') + 1)     # the rule sklearn uses for a float
                    rows.append({'fit_date': fit_date.date(), 'block': block, 'variance_level': level,
                                 'components': n, 'variance_explained': round(float(cum[n - 1]), 4)})
                if first is None:
                    first = (fit_date, pca)
        study = pd.DataFrame(rows)
        study.to_csv(TABLES / 'pca_variance_study.csv', index=False)

        fit_date, pca = first
        k = int(study['components'].max())
        load_ = pd.DataFrame(pca.components_[:k].T, index=self.num, columns=[f'PC{i + 1}' for i in range(k)])
        load_.loc['variance_share'] = pca.explained_variance_ratio_[:k]
        load_.round(4).to_csv(TABLES / 'pca_loadings.csv')

        ratio = pca.explained_variance_ratio_
        x = np.arange(1, len(ratio) + 1)
        plt.figure(figsize=(9, 5))
        plt.bar(x, ratio, color='steelblue', label='Share of each component')
        plt.plot(x, np.cumsum(ratio), color='red', marker='o', label='Cumulative share')
        for level in self.mcfg['pca']['variance_levels']:
            plt.axhline(level, color='grey', linestyle='--', linewidth=0.8)
            plt.text(len(ratio) + 0.3, level, f'{level:.0%}', va='center', fontsize=8)
        plt.xticks(x)
        plt.xlabel('Principal component')
        plt.ylabel('Share of the variance of the 19 features')
        plt.title(f'PCA on the training rows of the {fit_date.date()} refit')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(FIGURES / 'pca_explained_variance.png', dpi=150)
        plt.close()
        summary = study.groupby('variance_level')['components'].agg(['min', 'max'])
        self.log.info(Color.apply(f'PCA components needed (min / max over refits):\n{summary.to_string()}', Color.BLUE))

    # ------------------------------------------------------------------ final scores

    def save_scores(self, blocks):
        '''Score each model with its frozen setting (or, before the freeze, this run's pick). Output: scores_<model>.parquet'''
        settings = self.frozen or self.chosen
        for model in MODELS:
            s = settings[model]
            setting = {'model': model, 'kind': s['kind'], 'pca_variance': s['pca_variance'], 'params': s['params']}
            self.scores[model] = pd.concat([self.score(setting, b, log_fits=True) for b in blocks], ignore_index=True)
            self.scores[model].to_parquet(PRED / f'scores_{model}.parquet', index=False)
            self.log.info(Color.apply(f'scores_{model}.parquet: {len(self.scores[model]):,} rows, blocks {blocks}', Color.GREEN))
        pd.DataFrame(self.fitLog).to_csv(TABLES / 'model_fits.csv', index=False)

    def shuffled_target_test(self):
        '''
        Ridge (picked setting, no PCA) fitted on y_fit shuffled among the stocks of each date: the scores can only
        match realised returns by chance, so the validation rank correlation, averaged over the seeds, must be near 0.
        Output: the average over seeds; shuffled_target_test.csv
        '''
        s = (self.frozen or self.chosen)['ridge']
        setting = {'model': 'ridge', 'kind': 'ridge', 'pca_variance': None, 'params': s['params']}
        ok = self.panel['y_fit'].notna()
        rows = []
        for seed in range(self.mcfg['shuffle_seeds']):
            rng = np.random.default_rng(seed)
            y = self.panel['y_fit'].copy()
            y[ok] = self.panel.loc[ok].groupby('date')['y_fit'].transform(lambda v: rng.permutation(v.to_numpy()))
            rows.append({'seed': seed, **self.evaluate(self.score(setting, 'validation', y=y.to_numpy()))})
        out = pd.DataFrame(rows)
        out.round(6).to_csv(TABLES / 'shuffled_target_test.csv', index=False)
        return out['mean_rank_corr'].mean()

    def seed_check(self):
        '''
        Boosting (picked setting) refitted at the first validation refit with a second random seed. With no row
        sampling and no early stopping (and fewer training rows than the binning subsample) the trees use no
        randomness, so the scores must not change: repeating over seeds cannot change the result.
        Output: the largest absolute difference between the two sets of scores
        '''
        s = (self.frozen or self.chosen)['boosting']
        X, y = self.panel[self.num + self.dum], self.panel['y_fit'].to_numpy()
        fit_date, train, scored = self.fits['validation'][0]
        seed = self.cfg['project']['seed']
        preds = [Models.make_model('boosting', self.num, self.dum, params=s['params'], seed=k)
                 .fit(X[train], y[train]).predict(X[scored]) for k in (seed, seed + 1)]
        return float(np.abs(preds[0] - preds[1]).max())

    # ------------------------------------------------------------------ checks

    def add(self, name, value, limit, passed):
        '''Record one check line.'''
        self.checks.append({'check': name, 'value': value, 'limit': limit, 'passed': bool(passed)})

    def run_checks(self, blocks, shuffled, seed_diff):
        '''Output: step07_checks.csv'''
        n_boost = len(self.candidates('boosting'))
        self.add('Boosting combinations tried', n_boost, '<= 8', n_boost <= 8)

        fl = pd.DataFrame(self.fitLog)
        late = (pd.to_datetime(fl['last_label_end']) >= pd.to_datetime(fl['fit_date'])).sum()
        self.add('Refits whose training labels end on or after the fit date', int(late), '0', late == 0)

        cal = self.calendar
        for model, s in self.scores.items():
            bad = (~s['block'].isin(blocks)).sum() + s['date'].isin(cal.loc[cal['block'] == 'train', 'signal_date']).sum()
            want = {b: int((cal['block'] == b).sum()) for b in blocks}
            got = {b: int(s.loc[s['block'] == b, 'date'].nunique()) for b in blocks}
            rows_ok = len(s) == int(self.panel['date'].isin(s['date'].unique()).sum())
            dup = s.duplicated(['date', 'permno']).sum()
            self.add(f'{model}: signal dates scored per block, every universe stock once, no training date',
                     f'{got}, duplicates {dup}, training-date rows {bad}', f'{want}, 0, 0',
                     got == want and rows_ok and dup == 0 and bad == 0)
            flat = (s.groupby('date')['score'].std() <= 0).sum()
            self.add(f'{model}: dates where all scores are equal', int(flat), '0', flat == 0)

        if self.frozen:
            same = all(self.chosen[m]['setting'] == self.frozen[m]['setting'] for m in MODELS)
            self.add('Re-run of the validation tuning picks the frozen settings', same, 'True', same)

        lim = self.cfg['checks']['shuffled_target_max_rank_corr']
        self.add(f"Shuffled target: mean validation rank corr over {self.mcfg['shuffle_seeds']} seeds",
                 round(shuffled, 4), f'|x| < {lim}', abs(shuffled) < lim)

        self.add('Boosting refitted with a second random seed: largest score difference', seed_diff, '0', seed_diff == 0)

        checks = pd.DataFrame(self.checks)
        checks.to_csv(TABLES / 'step07_checks.csv', index=False)
        for _, r in checks.iterrows():
            color = Color.GREEN if r['passed'] else Color.RED
            self.log.info(Color.apply(f"{'PASS' if r['passed'] else 'FAIL'}  {r['check']}: {r['value']} (limit {r['limit']})", color))
        return checks


if __name__ == '__main__':
    ###################################################################
    '''
    Step 07 fits the two models of the 2 by 2 study, ridge (the linear baseline) and gradient boosting (the
    flexible model), each on the original features and on PCA components. Settings are chosen on the validation
    years only; the test years are scored once, after the settings are frozen.
    '''
    ###################################################################
    trainer = ModelTrainer()

    '''
    1. Read the panel and find, for every January refit, the rows it may learn from (labels that ended before the
       fit date) and the signal dates it scores (the rest of that year).
    '''
    trainer.load_inputs()
    frozen = trainer.load_frozen()
    blocks = ['validation', 'test'] if frozen else ['validation']

    '''
    2. PCA study. The 19 features overlap (several momentum and valuation measures move together), so PCA on the
       training rows tells how many directions carry most of the variation. Run on the training rows of every
       refit, never on the rows a refit scores.
    '''
    trainer.pca_study(blocks)

    '''
    3. Tuning on the validation years: every setting of every model is refitted each January and judged by the
       mean monthly rank correlation between its score and the realised 3-month return over the average stock.
       The rule written in config.yaml picks one setting per model.
    '''
    trainer.tune()
    trainer.choose()

    '''
    4. The freeze. With --freeze the picked settings are written to frozen_settings.yaml and the run stops, so
       the file can be committed and tagged before any test year is scored.
    '''
    if '--freeze' in sys.argv:
        trainer.freeze()
        sys.exit(0)

    '''
    5. Final scores with the chosen (before the freeze) or frozen (after it) settings, then the checks, including
       a model fitted on a shuffled target, whose scores must not predict anything, and boosting refitted with a
       second random seed, whose scores must not change.
    '''
    trainer.save_scores(blocks)
    shuffled = trainer.shuffled_target_test()
    seed_diff = trainer.seed_check()
    checks = trainer.run_checks(blocks, shuffled, seed_diff)
    if not checks['passed'].all():
        raise SystemExit('Step 07 checks failed: see outputs/tables/step07_checks.csv')
    trainer.log.info(Color.apply(f'Step 07 done: all checks pass, scored {blocks}', Color.GREEN))
