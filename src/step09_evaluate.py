"""
STEP 09: evaluate every strategy and make every table and figure of the report

Run:      .venv/bin/python -m src.step09_evaluate        (under a minute)
Inputs:   outputs/tables/backtest_returns.csv (step 08), outputs/predictions/scores_<model>.parquet (step 07),
          outputs/tables/frozen_settings.yaml (the test years exist only after the freeze),
          build/processed/panel.parquet (y_demeaned), build/interim/clean_ff_monthly (risk-free rate)
Outputs:  outputs/tables/performance.csv          per strategy and block: annual gross and net return (CAGR), volatility,
                                                  Sharpe, max drawdown, information ratio vs the universe, turnover
          outputs/tables/cost_sensitivity.csv     per strategy: annual net return and Sharpe at 0 to 50 bps
          outputs/tables/breakeven_cost.csv       per model: the cost at which it earns the same as the universe
          outputs/tables/rank_correlation.csv     per model and block: mean monthly rank correlation (the rank
                                                  information coefficient, IC), Newey-West t,
                                                  share of positive months, out-of-sample R squared
          outputs/tables/rank_correlation_monthly.csv   the monthly numbers behind it
          outputs/tables/decile_returns.csv       per model: average 3-month demeaned return of each score decile
          outputs/tables/decile_spread.csv        per model: top minus bottom decile, with Newey-West t
          outputs/tables/feature_rank_corr.csv    per feature and block: mean monthly rank correlation of the
                                                  feature itself with the realised return (which signals worked when)
          outputs/tables/score_feature_exposure.csv  per model, block and feature: mean monthly rank correlation of
                                                  the model's scores with the feature (what each model bet on)
          outputs/tables/score_exposure_summary.csv  per model and block: how closely the exposures follow the
                                                  training-period and the same-block feature rank correlations
          outputs/tables/ridge_coefficients.csv   ridge (no PCA) coefficient of each feature at every refit
          outputs/tables/return_dispersion.csv    per signal date: spread (standard deviation) of the realised 3-month
                                                  demeaned returns across members, and its percentile among all dates
          outputs/tables/return_dispersion_summary.csv  the same, averaged per block
          outputs/tables/bootstrap_tests.csv     paired block bootstrap of monthly net return differences
          outputs/tables/reality_check.csv        White's Reality Check: does the best model beat the benchmark once
                                                  the choice of the best among several is accounted for?
          outputs/tables/step09_checks.csv        every check, its value, its limit, pass or fail
          outputs/figures/*.png                   cumulative return (test and validation), drawdowns, PCA vs no PCA,
                                                  turnover, decile returns, cost sensitivity, rank correlation
Done when: every check passes; G5: a clean rebuild reproduces every number in the report.

Rules
- Nothing here tunes anything. It only measures the frozen runs of step 07 and step 08. The one fit is the
  frozen ridge refitted on the same rows to read out its coefficients; a check requires these refits to
  reproduce the stored step 07 scores exactly.
- Net returns use the base cost (portfolio.cost_bps). Other cost levels come from the same runs: net = gross -
  cost x turnover, so they need no new backtest.
- Sharpe is on the net return minus the Fama-French risk-free rate of the same month. The information ratio
  is against the equal-weighted universe (the main benchmark), net of costs on both sides.
- Rank correlation and R squared are measured against y_demeaned (the raw 3-month return minus the
  universe average), never against the clipped training target.
- The syllabus metrics: information coefficient (here the monthly rank correlation of score and realised
  return), Sharpe ratio, CAGR (ann_net, compounded), annualized volatility, bootstrap tests, White's Reality Check.
- Monthly rank correlations of 3-month returns overlap for 2 months, so t-stats use Newey-West with
  evaluation.newey_west_lags lags. The bootstrap resamples 6-month blocks for the same reason.
"""
import numpy as np
import pandas as pd
import yaml

from src.common import FIGURES, INTERIM, PRED, PROCESSED, TABLES, clean_name, load, load_config
from src.lib.metrics import Metrics
from src.lib.models import Models
from src.lib.plots import Plots
from src.lib.splits import Splits
from src.utils.logger import Logger, Color

MODELS = ['ridge', 'ridge_pca', 'boosting', 'boosting_pca']
BENCH = 'universe_ew'


class Evaluator():
    log:        Logger          = Logger().log
    cfg:        dict            = None      # config.yaml
    ecfg:       dict            = None      # config.yaml -> evaluation
    returns:    pd.DataFrame    = None      # backtest_returns.csv
    rf:         pd.Series       = None      # monthly risk-free rate by calendar month
    scores:     pd.DataFrame    = None      # every model's scores with y_demeaned
    calendar:   pd.DataFrame    = None      # build/interim/calendar.parquet (signal dates per block)
    pairs:      list            = None      # the bootstrap comparisons (a, b, family)
    perf:       pd.DataFrame    = None
    costs:      pd.DataFrame    = None
    rank:       pd.DataFrame    = None      # monthly rank correlations
    deciles:    pd.DataFrame    = None
    feat_ic:    pd.DataFrame    = None      # per feature and block: mean monthly rank correlation with y_demeaned
    exposure:   pd.DataFrame    = None      # per model, block and feature: mean monthly rank correlation of score and feature
    ridgeDiff:  float           = None      # largest gap between the refitted ridge and the stored step 07 scores
    dispersion: pd.DataFrame    = None      # per signal date: spread of the realised 3-month demeaned returns
    checks:     list            = None

    def __init__(self):
        self.cfg = load_config()
        self.ecfg = self.cfg['evaluation']
        self.checks = []
        FIGURES.mkdir(parents=True, exist_ok=True)

    def load_inputs(self):
        '''Read the backtest returns, the risk-free rate and the model scores (joined to y_demeaned).'''
        if not (TABLES / 'frozen_settings.yaml').exists():
            raise SystemExit('No frozen_settings.yaml: the test years are not run yet (step 07 --freeze, then step 07)')
        self.returns = pd.read_csv(TABLES / 'backtest_returns.csv', parse_dates=['start', 'date'])
        ff = load(INTERIM, clean_name('ff_monthly', self.cfg))
        self.rf = ff.set_index(ff['date'].dt.to_period('M'))['rf']
        self.calendar = load(INTERIM, 'calendar.parquet')
        panel = load(PROCESSED, 'panel.parquet')[['date', 'permno', 'y_demeaned']]
        parts = []
        for m in MODELS:
            s = pd.read_parquet(PRED / f'scores_{m}.parquet')[['date', 'permno', 'block', 'score']]
            parts.append(s.merge(panel, on=['date', 'permno'], how='left').assign(model=m))
        self.scores = pd.concat(parts, ignore_index=True)
        self.log.info(Color.apply(f'{len(self.returns):,} strategy-months, {len(self.scores):,} model scores', Color.BLUE))

    def wide(self, block, col='net', cost_bps=None):
        '''
        Input: block (str); col (str) - gross or net; cost_bps (float) - if given, net at that cost instead
        Output: DataFrame of monthly returns, dates x strategies
        '''
        r = self.returns[self.returns['block'] == block]
        if cost_bps is not None:
            r = r.assign(net=r['gross'] - cost_bps / 1e4 * r['turnover'])
        return r.pivot(index='date', columns='strategy', values=col)

    def rf_for(self, dates):
        '''Risk-free rate of the calendar month each return period ends in.'''
        return pd.Series(self.rf.reindex(pd.DatetimeIndex(dates).to_period('M')).to_numpy(), index=dates)

    # ------------------------------------------------------------------ portfolio metrics

    def stats(self, r, bench, rf):
        '''Input: r, bench, rf (Series, same dates). Output: dict of the portfolio metrics of r.'''
        return {'ann_return': Metrics.ann_return(r), 'ann_vol': Metrics.ann_vol(r), 'sharpe': Metrics.sharpe(r, rf),
                'max_drawdown': Metrics.max_drawdown(r),
                'info_ratio': np.nan if r.equals(bench) else Metrics.information_ratio(r, bench),
                'tracking_error': (r - bench).std() * np.sqrt(12)}

    def performance(self):
        '''Output: performance.csv, one row per strategy and block'''
        rows, base = [], self.ecfg['baseline_model']      # the linear baseline every model must beat
        for block in ['train', 'validation', 'test']:
            net, gross = self.wide(block, 'net'), self.wide(block, 'gross')
            turn = self.wide(block, 'turnover')
            stocks = self.wide(block, 'n_stocks')
            rf = self.rf_for(net.index)
            for s in net.columns:
                st = self.stats(net[s], net[BENCH], rf)
                rows.append({'strategy': s, 'block': block, 'months': int(net[s].notna().sum()),
                             'first': net.index.min().date(), 'last': net.index.max().date(),
                             'ann_gross': Metrics.ann_return(gross[s]), 'ann_net': st['ann_return'],
                             'ann_vol': st['ann_vol'], 'sharpe': st['sharpe'], 'max_drawdown': st['max_drawdown'],
                             'info_ratio_vs_universe': st['info_ratio'], 'tracking_error': st['tracking_error'],
                             'info_ratio_vs_ridge': np.nan if s == base or base not in net else Metrics.information_ratio(net[s], net[base]),
                             'turnover_per_month': turn[s].mean(), 'avg_stocks': stocks[s].mean()})
        self.perf = pd.DataFrame(rows)
        self.perf.round(4).to_csv(TABLES / 'performance.csv', index=False)
        t = self.perf[self.perf['block'] == 'test'].set_index('strategy').sort_values('ann_net', ascending=False)
        self.log.info(Color.apply('test years, net of costs:\n' + t[['ann_net', 'ann_vol', 'sharpe', 'max_drawdown',
                                  'info_ratio_vs_universe', 'info_ratio_vs_ridge', 'turnover_per_month']].round(3).to_string(), Color.BLUE))

    def cost_sensitivity(self, block='test'):
        '''Output: cost_sensitivity.csv (every cost level) and breakeven_cost.csv (models vs the universe)'''
        base = self.cfg['portfolio']['cost_bps']
        levels = sorted(set([0, base] + self.cfg['portfolio']['cost_sensitivity_bps']))
        keep = MODELS + [BENCH, 'momentum_12_1']
        rows = []
        for c in levels:
            net = self.wide(block, cost_bps=c)
            rf = self.rf_for(net.index)
            for s in keep:
                rows.append({'block': block, 'strategy': s, 'cost_bps': c, 'ann_net': Metrics.ann_return(net[s]),
                             'sharpe': Metrics.sharpe(net[s], rf)})
        self.costs = pd.DataFrame(rows)
        self.costs.round(4).to_csv(TABLES / 'cost_sensitivity.csv', index=False)

        g, t = self.wide(block, 'gross'), self.wide(block, 'turnover')
        rows = []
        for s in MODELS + ['momentum_12_1']:
            be, note = self.breakeven(g[s], t[s], g[BENCH], t[BENCH])
            rows.append({'block': block, 'strategy': s, 'vs': BENCH,
                         'gross_gap_at_0bps': Metrics.ann_return(g[s]) - Metrics.ann_return(g[BENCH]),
                         'turnover_per_month': t[s].mean(), 'breakeven_bps': be, 'note': note})
        be = pd.DataFrame(rows)
        be.round(4).to_csv(TABLES / 'breakeven_cost.csv', index=False)
        self.log.info(Color.apply('break-even cost vs the universe:\n' + be.round(4).to_string(index=False), Color.BLUE))

    @staticmethod
    def breakeven(g, t, gb, tb, hi=10000.0):
        '''
        Cost c (bps, the same for both sides) at which the strategy's annual net return equals the benchmark's.
        Input: g, t - strategy gross return and turnover; gb, tb - benchmark gross return and turnover (Series)
        Output: (break-even in bps or NaN, note)
        '''
        def gap(c):
            return Metrics.ann_return(g - c / 1e4 * t) - Metrics.ann_return(gb - c / 1e4 * tb)
        if gap(0.0) <= 0:
            return np.nan, 'trails the benchmark before any cost'
        if gap(hi) > 0:
            return np.nan, f'ahead at every cost up to {hi:.0f} bps'
        lo = 0.0
        for _ in range(100):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if gap(mid) > 0 else (lo, mid)
        return (lo + hi) / 2, 'net return equals the benchmark at this cost'

    # ------------------------------------------------------------------ prediction quality

    def rank_correlation(self):
        '''Output: rank_correlation.csv (per model and block) and rank_correlation_monthly.csv'''
        lags = self.ecfg['newey_west_lags']
        rows, monthly = [], []
        for (m, block), d in self.scores.groupby(['model', 'block']):
            d = d.dropna(subset=['y_demeaned'])
            rc = Metrics.rank_correlation_by_date(d[['date', 'score', 'y_demeaned']], 'score', 'y_demeaned')
            monthly.append(pd.DataFrame({'model': m, 'block': block, 'date': rc.index, 'rank_corr': rc.values.round(6)}))
            rows.append({'model': m, 'block': block, 'months': len(rc), 'mean_rank_corr': rc.mean(),
                         'std_rank_corr': rc.std(), 'nw_t': Metrics.newey_west_tstat(rc, lags=lags),
                         'share_positive': (rc > 0).mean(), 'oos_r2': Metrics.oos_r2(d['y_demeaned'], d['score'])})
        out = pd.DataFrame(rows)
        out.round(4).to_csv(TABLES / 'rank_correlation.csv', index=False)
        self.rank = pd.concat(monthly, ignore_index=True)
        self.rank.to_csv(TABLES / 'rank_correlation_monthly.csv', index=False)
        self.log.info(Color.apply('rank correlation with the realised 3-month return:\n' + out.round(4).to_string(index=False), Color.BLUE))
        return out

    def decile_returns(self, block='test'):
        '''
        Sort each date's stocks into 10 groups by score and average their realised 3-month demeaned return.
        A model that ranks well shows returns rising from decile 1 to 10.
        Output: decile_returns.csv and decile_spread.csv (top minus bottom, Newey-West t)
        '''
        d = self.scores[(self.scores['block'] == block)].dropna(subset=['y_demeaned']).copy()
        pct = d.groupby(['model', 'date'])['score'].rank(method='first', pct=True)
        d['decile'] = np.ceil(pct * 10).clip(1, 10).astype(int)
        by_date = d.groupby(['model', 'date', 'decile'])['y_demeaned'].mean().reset_index()
        self.deciles = by_date.groupby(['model', 'decile'])['y_demeaned'].mean().rename('mean_y').reset_index()
        self.deciles['model'] = pd.Categorical(self.deciles['model'], MODELS)
        self.deciles = self.deciles.sort_values(['model', 'decile'])
        self.deciles.round(6).to_csv(TABLES / 'decile_returns.csv', index=False)

        w = by_date.pivot_table(index=['model', 'date'], columns='decile', values='y_demeaned')
        spread = (w[10] - w[1]).rename('spread').reset_index()
        rows = [{'model': m, 'block': block, 'months': len(g), 'mean_top_minus_bottom_3m': g['spread'].mean(),
                 'nw_t': Metrics.newey_west_tstat(g['spread'], lags=self.ecfg['newey_west_lags'])}
                for m, g in spread.groupby('model')]
        out = pd.DataFrame(rows)
        out.round(4).to_csv(TABLES / 'decile_spread.csv', index=False)
        self.log.info(Color.apply('top minus bottom decile, 3-month demeaned return:\n' + out.round(4).to_string(index=False), Color.BLUE))

    def feature_rank_corr(self):
        '''
        Each feature on its own, as a score: its mean monthly rank correlation with the realised 3-month return in
        each block. A model can only rank well in the test years if the feature relations it learned in the
        training years still hold, so this shows which ones did. Nothing is fitted.
        Output: feature_rank_corr.csv
        '''
        feats = self.cfg['features']['price'] + self.cfg['features']['fundamental']
        panel = load(PROCESSED, 'panel.parquet')[['date', 'split', 'y_demeaned'] + feats]
        panel = panel[panel['split'].isin(['train', 'validation', 'test'])].dropna(subset=['y_demeaned'])
        rows = []
        for block in ['train', 'validation', 'test']:
            d = panel[panel['split'] == block]
            for f in feats:
                rc = Metrics.rank_correlation_by_date(d[['date', f, 'y_demeaned']], f, 'y_demeaned')
                rows.append({'feature': f, 'block': block, 'months': len(rc), 'mean_rank_corr': rc.mean(),
                             'nw_t': Metrics.newey_west_tstat(rc, lags=self.ecfg['newey_west_lags'])})
        self.feat_ic = pd.DataFrame(rows)
        self.feat_ic.round(4).to_csv(TABLES / 'feature_rank_corr.csv', index=False)
        wide = self.feat_ic.pivot(index='feature', columns='block', values='mean_rank_corr').loc[feats]
        self.log.info(Color.apply('feature rank correlation with the realised return, by block:\n' +
                                  wide[['train', 'validation', 'test']].round(4).to_string(), Color.BLUE))

    def score_exposure(self):
        '''
        What each model bet on: the mean monthly rank correlation of its scores with each scaled feature, in
        validation and test. It also covers boosting, which has no coefficients. The summary compares each model's
        exposures with the feature rank correlations of the training years (what the model could learn) and of
        the same block (what paid). Nothing is fitted; run after feature_rank_corr.
        Output: score_feature_exposure.csv and score_exposure_summary.csv
        '''
        feats = self.cfg['features']['price'] + self.cfg['features']['fundamental']
        panel = load(PROCESSED, 'panel.parquet')[['date', 'permno'] + feats]
        d = self.scores.merge(panel, on=['date', 'permno'], how='left')
        lags = self.ecfg['newey_west_lags']
        rows = []
        for (m, block), g in d.groupby(['model', 'block']):
            for f in feats:
                rc = Metrics.rank_correlation_by_date(g[['date', 'score', f]], 'score', f)
                rows.append({'model': m, 'block': block, 'feature': f, 'months': len(rc), 'exposure': rc.mean(),
                             'nw_t': Metrics.newey_west_tstat(rc, lags=lags)})
        self.exposure = pd.DataFrame(rows)
        self.exposure.round(4).to_csv(TABLES / 'score_feature_exposure.csv', index=False)

        ic = self.feat_ic.pivot(index='feature', columns='block', values='mean_rank_corr')
        rows = []
        for (m, block), g in self.exposure.groupby(['model', 'block']):
            train_ic, block_ic = g['feature'].map(ic['train']), g['feature'].map(ic[block])
            rows.append({'model': m, 'block': block,
                         'corr_with_train_feature_ic': g['exposure'].corr(train_ic, method='spearman'),
                         'corr_with_block_feature_ic': g['exposure'].corr(block_ic, method='spearman'),
                         'sum_exposure_x_block_feature_ic': (g['exposure'] * block_ic).sum()})
        summ = pd.DataFrame(rows)
        summ.round(4).to_csv(TABLES / 'score_exposure_summary.csv', index=False)
        wide = self.exposure[self.exposure['block'] == 'test'].pivot(index='feature', columns='model', values='exposure')
        self.log.info(Color.apply('score exposure to each feature, test years:\n' + wide.loc[feats, MODELS].round(3).to_string() +
                                  '\n' + summ.round(3).to_string(index=False), Color.BLUE))

    def ridge_coefficients(self):
        '''
        The ridge (no PCA) coefficient of each feature at every refit: the frozen setting refitted on the same
        training rows as step 07. The refits must reproduce the stored scores exactly (checked), so these are
        the coefficients behind the reported results.
        Output: ridge_coefficients.csv (features x fit dates)
        '''
        feats = self.cfg['features']['price'] + self.cfg['features']['fundamental']
        panel = load(PROCESSED, 'panel.parquet')
        dums = [c for c in panel.columns if c.startswith('ind_')]
        with open(TABLES / 'frozen_settings.yaml') as f:
            params = yaml.safe_load(f)['models']['ridge']['params']
        fits = pd.read_csv(TABLES / 'model_fits.csv', parse_dates=['fit_date'])
        stored = pd.read_parquet(PRED / 'scores_ridge.parquet')
        coefs, self.ridgeDiff = {}, 0.0
        for fit_date in fits.loc[fits['model'] == 'ridge', 'fit_date']:
            train = Splits.train_mask(panel, fit_date)
            model = Models.make_model('ridge', feats, dums, params=params).fit(panel.loc[train, feats + dums],
                                                                               panel.loc[train, 'y_fit'])
            names = [n.split('__')[-1] for n in model.named_steps['pre'].get_feature_names_out()]
            coefs[fit_date.date()] = pd.Series(model.named_steps['est'].coef_, index=names)[feats]
            s = stored[stored['fit_date'] == fit_date].merge(panel, on=['date', 'permno'])
            self.ridgeDiff = max(self.ridgeDiff, float(np.abs(model.predict(s[feats + dums]) - s['score']).max()))
        out = pd.DataFrame(coefs)
        out.round(6).to_csv(TABLES / 'ridge_coefficients.csv', index_label='feature')
        self.log.info(Color.apply(f'ridge coefficients x 1000 at each refit (refits match the stored scores to '
                                  f'{self.ridgeDiff:.1e}):\n' + (out * 1000).round(1).to_string(), Color.BLUE))

    def return_dispersion(self):
        '''
        How far apart the members' returns were: on each signal date, the cross-sectional standard deviation of
        the realised 3-month demeaned return, and its percentile rank among all signal dates. When returns are
        close together, even a perfect ranking earns little, so this is context for each block's results.
        Output: return_dispersion.csv (one row per signal date), return_dispersion_summary.csv (per block)
        '''
        panel = load(PROCESSED, 'panel.parquet')[['date', 'split', 'y_demeaned']].dropna(subset=['y_demeaned'])
        out = panel.groupby('date').agg(block=('split', 'first'), stocks=('y_demeaned', 'size'),
                                         dispersion=('y_demeaned', 'std')).reset_index()
        out['pct_rank'] = out['dispersion'].rank(pct=True)
        self.dispersion = out
        out.round(4).to_csv(TABLES / 'return_dispersion.csv', index=False)
        summ = out.groupby('block').agg(months=('date', 'size'), mean_dispersion=('dispersion', 'mean'),
                                        median_dispersion=('dispersion', 'median'), mean_pct_rank=('pct_rank', 'mean'))
        summ = summ.reindex(['train', 'gap', 'validation', 'test']).dropna(how='all')
        summ.round(4).to_csv(TABLES / 'return_dispersion_summary.csv', index_label='block')
        self.log.info(Color.apply('spread of 3-month demeaned returns across members, by block:\n' +
                                  summ.round(3).to_string(), Color.BLUE))

    # ------------------------------------------------------------------ significance

    def bootstrap(self):
        '''
        Paired block bootstrap of the monthly net return difference, on validation and test:
        boosting vs ridge, PCA vs no PCA, every model vs the universe and vs momentum. The p-value is
        two-sided; Holm's adjustment is applied over the comparisons of each block.
        Output: bootstrap_tests.csv
        '''
        b = self.ecfg['bootstrap']
        self.pairs = pairs = [('boosting', 'ridge', 'boosting vs ridge'), ('boosting_pca', 'ridge_pca', 'boosting vs ridge'),
                 ('ridge_pca', 'ridge', 'PCA vs no PCA'), ('boosting_pca', 'boosting', 'PCA vs no PCA')]
        pairs += [(m, BENCH, 'model vs universe') for m in MODELS]
        pairs += [(m, 'momentum_12_1', 'model vs momentum') for m in MODELS]
        rows = []
        for block in ['validation', 'test']:
            net = self.wide(block)
            for a, c, family in pairs:
                diff, below, lo, hi = Metrics.paired_block_bootstrap(net[a], net[c], block=b['block_months'],
                                                                     n_draws=b['n_draws'], seed=self.cfg['project']['seed'])
                rows.append({'block': block, 'family': family, 'a': a, 'b': c, 'months': len(net),
                             'mean_diff_x12': diff * 12, 'ci_low_x12': lo * 12, 'ci_high_x12': hi * 12,
                             'share_draws_below_0': below, 'p_two_sided': min(1.0, 2 * min(below, 1 - below))})
        out = pd.DataFrame(rows)
        out['p_holm'] = out.groupby('block')['p_two_sided'].transform(self.holm)
        out.round(4).to_csv(TABLES / 'bootstrap_tests.csv', index=False)
        self.log.info(Color.apply('paired block bootstrap, annualised mean difference of net returns:\n' +
                                  out[out['block'] == 'test'].round(4).to_string(index=False), Color.BLUE))
        return out

    def reality_check(self):
        '''
        White's Reality Check on validation and test: the four models against the equal-weighted universe, and the
        three other models against the ridge baseline. A small p-value would mean the best of the set beats the
        benchmark even after allowing for the search over the set.
        Output: reality_check.csv
        '''
        b = self.ecfg['bootstrap']
        base = self.ecfg['baseline_model']
        sets = [(BENCH, MODELS), (base, [m for m in MODELS if m != base])]
        rows = []
        for block in ['validation', 'test']:
            net = self.wide(block)
            for bench, strats in sets:
                best, excess, p = Metrics.reality_check(net[strats], net[bench], block=b['block_months'],
                                                        n_draws=b['n_draws'], seed=self.cfg['project']['seed'])
                rows.append({'block': block, 'benchmark': bench, 'strategies': ' '.join(strats), 'months': len(net),
                             'best': best, 'best_mean_excess_x12': excess * 12, 'p_value': p})
        out = pd.DataFrame(rows)
        out.round(4).to_csv(TABLES / 'reality_check.csv', index=False)
        self.log.info(Color.apply("White's Reality Check:\n" + out.round(4).to_string(index=False), Color.BLUE))
        return out

    @staticmethod
    def holm(p):
        '''Holm step-down adjusted p-values. Input/Output: Series'''
        order = p.sort_values().index
        n = len(p)
        adj = (p[order] * np.arange(n, 0, -1)).cummax().clip(upper=1.0)
        return adj.reindex(p.index)

    # ------------------------------------------------------------------ figures

    def figures(self):
        '''Every figure of the report and slides (outputs/figures).'''
        order = MODELS + [BENCH, 'momentum_12_1', 'crsp_vw_index']
        for block in ['test', 'validation']:
            net = self.wide(block)[order]
            first = self.returns.loc[self.returns['block'] == block, 'start'].min()
            years = f'{first:%b %Y} to {net.index.max():%b %Y}'
            Plots.cumulative(net, f'Growth of $1, net of {self.cfg["portfolio"]["cost_bps"]} bps costs, {block} years ({years})',
                             FIGURES / f'cumulative_return_{block}.png')
        net = self.wide('test')
        Plots.drawdowns(net[MODELS + [BENCH]], 'Drawdowns, test years (net)', FIGURES / 'drawdowns_test.png')
        Plots.pca_vs_full(net[MODELS], net[BENCH], 'Does PCA help? Wealth relative to the equal-weighted universe, test years',
                          FIGURES / 'pca_vs_full_test.png')
        turn = self.perf[(self.perf['block'] == 'test') & self.perf['strategy'].isin(MODELS + [BENCH, 'momentum_12_1'])]
        Plots.bars(turn.set_index('strategy')['turnover_per_month'], 'Turnover, test years',
                   'Dollars traded per month / portfolio value', FIGURES / 'turnover_test.png')
        Plots.deciles(self.deciles, 'Average 3-month return vs the universe, by score decile, test years',
                      FIGURES / 'decile_returns_test.png')
        Plots.cost_lines(self.costs[self.costs['strategy'] != 'momentum_12_1'], BENCH, self.cfg['portfolio']['cost_bps'],
                         'Annual net return by trading cost, test years', FIGURES / 'cost_sensitivity_test.png')
        rc = self.rank[self.rank['block'] == 'test'].pivot(index='date', columns='model', values='rank_corr')[MODELS]
        Plots.rank_corr(rc, 12, 'Rank IC: monthly rank correlation of score and realised 3-month return, test years',
                        FIGURES / 'rank_correlation_test.png')
        self.log.info(Color.apply(f'figures written to {FIGURES}', Color.GREEN))

    # ------------------------------------------------------------------ checks

    def add(self, name, value, limit, passed):
        '''Record one check line.'''
        self.checks.append({'check': name, 'value': value, 'limit': limit, 'passed': bool(passed)})

    def run_checks(self, rank, boot, reality):
        '''Output: step09_checks.csv'''
        test = self.returns[self.returns['block'] == 'test']
        n = test.groupby('strategy')['date'].nunique()
        same = test.groupby('strategy')['date'].apply(lambda s: tuple(sorted(s))).nunique() == 1
        self.add('Every strategy covers the same test months', f'{n.min()} to {n.max()} months', 'one set of dates',
                 same and n.min() == n.max())

        summ = pd.read_csv(TABLES / 'backtest_summary.csv')
        m = self.perf.merge(summ, on=['strategy', 'block'], suffixes=('', '_s08'))
        dev = (m['ann_net'] - m['ann_net_s08']).abs().max()
        self.add('Annual net return agrees with step 08 (backtest_summary.csv)', f'{dev:.1e}', '< 1e-4', dev < 1e-4)

        base = self.costs[self.costs['cost_bps'] == self.cfg['portfolio']['cost_bps']].merge(
            self.perf[self.perf['block'] == 'test'], on='strategy', suffixes=('', '_p'))
        dev = (base['ann_net'] - base['ann_net_p']).abs().max()
        self.add('Cost table at the base cost equals the main result', f'{dev:.1e}', '< 1e-12', dev < 1e-12)

        months = self.calendar['block'].value_counts()
        bad = rank[rank['months'] != rank['block'].map(months)]
        self.add(f"Rank correlation months per model = signal dates per block (validation {months['validation']}, "
                 f"test {months['test']})", len(bad), 0, len(bad) == 0)

        nan_rf = self.rf_for(test['date'].unique()).isna().sum()
        self.add('Risk-free rate found for every test month', nan_rf, 0, nan_rf == 0)

        z = Metrics.paired_block_bootstrap(test.loc[test['strategy'] == 'ridge', 'net'], test.loc[test['strategy'] == 'ridge', 'net'])
        self.add('Bootstrap of a strategy against itself gives zero', f'{z[0]:.1e}, CI {z[2]:.1e} to {z[3]:.1e}', '0',
                 z[0] == 0 and z[2] == 0 and z[3] == 0)
        n_feat = len(self.cfg['features']['price']) + len(self.cfg['features']['fundamental'])
        self.add('Feature rank correlation: every feature in every block (train, validation, test)',
                 len(self.feat_ic.dropna()), 3 * n_feat, len(self.feat_ic.dropna()) == 3 * n_feat)
        n_exp = len(self.exposure.dropna())
        self.add('Score exposure: every model, feature and block (validation, test)', n_exp, 2 * len(MODELS) * n_feat,
                 n_exp == 2 * len(MODELS) * n_feat)
        self.add('Ridge refits reproduce the stored step 07 scores (max abs diff)', f'{self.ridgeDiff:.1e}', '< 1e-9',
                 self.ridgeDiff < 1e-9)
        blocks = ['train', 'validation', 'test']
        n_disp = int(self.dispersion['block'].isin(blocks).sum())
        n_dates = int(self.calendar['block'].isin(blocks).sum())
        self.add('Return dispersion: one value per signal date (train, validation, test)', n_disp, n_dates,
                 n_disp == n_dates)
        self.add('Bootstrap comparisons (2 blocks)', len(boot), 2 * len(self.pairs), len(boot) == 2 * len(self.pairs))
        ok = reality['p_value'].between(0, 1).all() and len(reality) == 4
        self.add("Reality Check rows (2 blocks x 2 benchmarks), p-values in [0, 1]", len(reality), 4, ok)

        missing = [f for f in ['cumulative_return_test', 'cumulative_return_validation', 'drawdowns_test', 'pca_vs_full_test',
                               'turnover_test', 'decile_returns_test', 'cost_sensitivity_test', 'rank_correlation_test',
                               'pca_explained_variance'] if not (FIGURES / f'{f}.png').exists()]
        self.add('Every report figure exists', ', '.join(missing) or 'all 9', 'none missing', not missing)

        checks = pd.DataFrame(self.checks)
        checks.to_csv(TABLES / 'step09_checks.csv', index=False)
        for _, r in checks.iterrows():
            color = Color.GREEN if r['passed'] else Color.RED
            self.log.info(Color.apply(f"{'PASS' if r['passed'] else 'FAIL'}  {r['check']}: {r['value']} (limit {r['limit']})", color))
        return checks


if __name__ == '__main__':
    ###################################################################
    '''
    Step 09 measures the frozen runs. It fits nothing and changes no setting: every number comes from the
    step 08 returns and the step 07 scores, and is written to outputs/ so the report can trace it.
    '''
    ###################################################################
    ev = Evaluator()

    '''
    1. Read the monthly returns of every strategy, the risk-free rate, and the model scores joined to the
       realised 3-month return. Stops if the settings are not frozen yet.
    '''
    ev.load_inputs()

    '''
    2. Portfolio metrics per strategy and block, then the same runs at every cost level and the cost at
       which each model would only match the equal-weighted universe.
    '''
    ev.performance()
    ev.cost_sensitivity()

    '''
    3. Prediction quality: monthly rank correlation of score and realised return (Newey-West t), R squared,
       and the decile sort. Each feature alone as a score, per block, shows which relations the models learned
       in the training years still held later. The rank correlation of each model's scores with each feature
       shows what the models bet on, and the ridge coefficients at every refit show how those bets moved over
       time. The spread of returns across members on each date shows how much any ranking could have earned
       then. Then the paired block bootstrap of the differences in net return, and White's
       Reality Check, which asks whether the best model beats the benchmark once the choice of the best is
       accounted for.
    '''
    rank = ev.rank_correlation()
    ev.decile_returns()
    ev.feature_rank_corr()
    ev.score_exposure()
    ev.ridge_coefficients()
    ev.return_dispersion()
    boot = ev.bootstrap()
    reality = ev.reality_check()

    '''
    4. Figures and checks.
    '''
    ev.figures()
    checks = ev.run_checks(rank, boot, reality)
    if not checks['passed'].all():
        raise SystemExit('Step 09 checks failed: see outputs/tables/step09_checks.csv')
    ev.log.info(Color.apply('Step 09 done: all checks pass', Color.GREEN))
