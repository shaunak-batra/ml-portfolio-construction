"""
Animations for the 15-minute presentation, made with manimgl (github.com/3b1b/manim)

Run (from the project root, in the animation environment, never the system Python):
    PATH="$PWD/.venv-anim/bin:$PATH" manimgl presentation/scenes.py Pipeline PurgeEmbargo RankScaling \
        SplitAndRefit Tuning Sleeves TestResults -w --hd --video_dir outputs/animations
Setup once (separate from .venv so the graded pipeline keeps its own small requirements):
    python3.12 -m venv .venv-anim
    .venv-anim/bin/pip install -r presentation/requirements-anim.txt
    ln -sf "$(.venv-anim/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" .venv-anim/bin/ffmpeg

Rules
- Every number shown is read from config.yaml or outputs/tables/ (written by steps 07 to 09). Nothing is
  typed in by hand, so the videos always agree with the report.
- Colors and strategy names come from src/lib/plots.Plots, so a model looks the same in the figures and
  in the videos.

Scenes (in the order of the talk)
    Pipeline        the whole study in one picture: data, steps 01 to 09, the freeze, with the real counts
    PurgeEmbargo    Lecture 1's purging and embargo on our January 2016 refit: which rows a refit may learn from
    RankScaling     cross-sectional rank scaling on one date (made-up values, labelled as such)
    SplitAndRefit   the train / validation / test blocks with 3-month gaps, and the January refits on an
                    expanding window whose labels all ended before the fit date
    Tuning          the validation settings of every model and the written rule that picks one; the ridge
                    penalty path (more shrinkage, better validation IC)
    Sleeves         top 20% by score, equal weight, three overlapping 3-month sleeves
    TestResults     growth of $1 in the test years, drawn month by month, then the verdict
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from manimlib import *

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import TABLES, load_config      # noqa: E402
from src.lib.plots import Plots                 # noqa: E402

BG = '#ffffff'
INK = '#191919'
INK2 = '#666666'
FONT = 'Helvetica Neue'
BENCH_RC = 'universe_ew'
BLOCK = {'train': '#9dc8f7', 'validation': '#ffd59e', 'test': '#b8ecd9'}


def label(s, size=24, color=INK, weight=NORMAL):
    '''One line of text in the presentation font.'''
    return Text(s, font=FONT, font_size=size, weight=weight).set_color(color)


def bracket(mob, buff=0.15, depth=0.15):
    '''A square bracket under a mobject, drawn from lines (Brace needs LaTeX, which is not installed).'''
    l, r, y = mob.get_left()[0], mob.get_right()[0], mob.get_bottom()[1] - buff
    return VGroup(Line([l, y, 0], [l, y - depth, 0]), Line([l, y - depth, 0], [r, y - depth, 0]),
                  Line([r, y - depth, 0], [r, y, 0])).set_stroke(INK, 2.5)


def box(lines, width=2.45, height=1.3, fill='#f4f4f4', stroke=INK2, size=16):
    '''A rounded box with a bold first line and smaller lines under it.'''
    r = RoundedRectangle(width=width, height=height, corner_radius=0.12).set_fill(fill, 1).set_stroke(stroke, 1.5)
    t = VGroup(label(lines[0], size + 2, weight=BOLD), *[label(l, size, INK2) for l in lines[1:]]).arrange(DOWN, buff=0.08)
    return VGroup(r, t.move_to(r))


def year_frac(d):
    '''Timestamp -> year as a decimal number, for placing dates on a time axis.'''
    d = pd.Timestamp(d)
    return d.year + (d.dayofyear - 1) / 365.25


class SplitAndRefit(Scene):
    default_camera_config = dict(background_color=BG)

    def construct(self):
        cfg = load_config(ROOT / 'config.yaml')
        d = cfg['dates']
        fits = pd.read_csv(TABLES / 'model_fits.csv')
        fits = fits[fits['model'] == cfg['evaluation']['baseline_model']]
        y0, y1 = 2001, 2026
        x = lambda y: -6.3 + (y - y0) / (y1 - y0) * 12.6

        title = label('Time order, never shuffled: train, validate, test', 34, weight=BOLD).to_edge(UP, buff=0.5)
        self.play(Write(title), run_time=1.2)

        axis = Line([x(y0), 0, 0], [x(y1), 0, 0]).set_stroke(INK2, 2)
        ticks = VGroup(*[Line([x(y), -0.08, 0], [x(y), 0.08, 0]).set_stroke(INK2, 2) for y in range(y0, y1 + 1)])
        years = VGroup(*[label(str(y), 18, INK2).move_to([x(y), -0.35, 0]) for y in range(y0, y1 + 1, 5)])
        self.play(ShowCreation(axis), FadeIn(ticks), FadeIn(years), run_time=1)

        blocks, names = VGroup(), VGroup()
        for name in ['train', 'validation', 'test']:
            a, b = (year_frac(v) for v in d[name])
            r = Rectangle(width=x(b) - x(a), height=0.9).set_fill(BLOCK[name], 1).set_stroke(width=0)
            r.move_to([(x(a) + x(b)) / 2, 0.65, 0])
            t = VGroup(label(name.capitalize(), 20, weight=BOLD), label(f'{d[name][0][:4]} to {d[name][1][:4]}', 18))
            t.arrange(DOWN, buff=0.08).move_to(r)
            blocks.add(r)
            names.add(t)
            self.play(GrowFromEdge(r, LEFT), FadeIn(t), run_time=0.9)
        gap = label(f"{d['gap_months']}-month gaps: no 3-month target crosses from one block into the next", 20, INK2)
        gap.next_to(blocks, UP, buff=0.8)
        arrows = VGroup(*[Arrow(gap.get_bottom() + [s, 0, 0], [x(year_frac(p)), 1.12, 0], buff=0.05)
                          .set_color(INK2) for s, p in [(-1.2, '2011-11-15'), (1.2, '2015-11-15')]])
        self.play(FadeIn(gap), *[GrowArrow(a) for a in arrows], run_time=1.2)
        self.wait(1.5)

        # expanding window: every January the models are refit on all rows whose label has already ended
        head = label('Every January: refit on every row whose 3-month label has already ended', 24, weight=BOLD)
        head.move_to([0, -1.25, 0])
        self.play(FadeIn(head), run_time=0.8)
        first = fits.iloc[0]

        def window(row):
            end = year_frac(row['last_label_end'])
            bar = Rectangle(width=x(end) - x(y0), height=0.32).set_fill('#257de0', 0.85).set_stroke(width=0)
            bar.move_to([(x(y0) + x(end)) / 2, -2.0, 0])
            fit = Arrow([x(year_frac(row['fit_date'])), -2.75, 0], [x(year_frac(row['fit_date'])), -2.2, 0],
                        buff=0).set_color(INK)
            txt = label(f"Refit {pd.Timestamp(row['fit_date']):%b %Y}:  {row['train_rows']:,} training rows,  "
                        f"last label ended {pd.Timestamp(row['last_label_end']):%d %b %Y}", 20)
            txt.move_to([0, -3.15, 0])
            return VGroup(bar, fit, txt)

        cur = window(first)
        self.play(GrowFromEdge(cur[0], LEFT), GrowArrow(cur[1]), FadeIn(cur[2]), run_time=1.2)
        self.wait(0.8)
        for _, row in fits.iloc[1:].iterrows():
            nxt = window(row)
            self.play(Transform(cur, nxt), run_time=0.45)
            self.wait(0.15)
        self.wait(1.0)

        frozen = label('Settings chosen on validation, frozen (git tag "freeze"), then the test years run once',
                       22, '#008a17', weight=BOLD).move_to([0, -3.65, 0])
        self.play(FadeIn(frozen, shift=UP * 0.2), run_time=1)
        self.wait(3)


class Sleeves(Scene):
    default_camera_config = dict(background_color=BG)

    def construct(self):
        cfg = load_config(ROOT / 'config.yaml')
        p = cfg['portfolio']
        n_sl = p['n_sleeves']
        title = label('From scores to a portfolio', 34, weight=BOLD).to_edge(UP, buff=0.5)
        self.play(Write(title), run_time=1)

        # 1. rank the universe by score and buy the top fraction, equal weight
        n = 25
        dots = VGroup(*[Dot(radius=0.13).set_fill('#c8c8c8', 1) for _ in range(n)]).arrange(RIGHT, buff=0.2)
        dots.move_to([0, 1.3, 0])
        perf = pd.read_csv(TABLES / 'performance.csv')
        held = perf.loc[(perf['strategy'] == 'universe_ew') & (perf['block'] == 'test'), 'avg_stocks'].iloc[0]
        cap = label(f'Signal day: about {held:.0f} stocks, ranked by the model score (high to low)', 22).next_to(dots, UP, buff=0.35)
        self.play(LaggedStartMap(FadeIn, dots, lag_ratio=0.04), FadeIn(cap), run_time=1.5)
        k = int(round(n * p['top_fraction']))
        top = VGroup(*dots[:k])
        brace = bracket(top)
        btxt = label(f"top {p['top_fraction']:.0%}: buy, equal weight, long only", 20).next_to(brace, DOWN, buff=0.1)
        self.play(top.animate.set_fill('#257de0', 1), ShowCreation(brace), FadeIn(btxt), run_time=1.2)
        self.wait(1.2)
        self.play(*[FadeOut(m) for m in [dots, cap, brace, btxt]], run_time=0.6)

        # 2. three overlapping 3-month sleeves; one third of the money is renewed each month
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug']
        w = 1.45
        x = lambda m: -5.1 + m * w
        heads = VGroup(*[label(mn, 20, INK2).move_to([x(i) + w / 2, 2.0, 0]) for i, mn in enumerate(months)])
        rows = VGroup(*[label(f'Sleeve {s + 1}', 20, INK2).move_to([-6.1, 1.2 - s * 0.8, 0]) for s in range(n_sl)])
        self.play(FadeIn(heads), FadeIn(rows), run_time=0.8)
        hue = ['#257de0', '#00b894', '#6a4ce2']
        now = Line([x(0), 2.3, 0], [x(0), -1.4, 0]).set_stroke('#ec4647', 3)
        status = label('', 20)
        self.add(now)
        bars = VGroup()
        for m in range(len(months) - n_sl + 1):
            s = m % n_sl
            bar = Rectangle(width=w * n_sl - 0.08, height=0.55).set_fill(hue[s], 0.8).set_stroke(width=0)
            bar.move_to([x(m) + w * n_sl / 2, 1.2 - s * 0.8, 0])
            live = min(m + 1, n_sl)
            new = label(f'{months[m]}: buy a new top-{p["top_fraction"]:.0%} sleeve, held {n_sl} months.  '
                        f'Live sleeves: {live}, each holds 1/{live} of the money', 20).move_to([0, -2.0, 0])
            anims = [GrowFromEdge(bar, LEFT), now.animate.move_to([x(m), 0.45, 0]), Transform(status, new)]
            old = [b for b in bars if abs(b.get_left()[0] - 0.04 - x(m - n_sl)) < 1e-3]
            anims += [o.animate.set_fill(opacity=0.25) for o in old]
            self.play(*anims, run_time=0.9)
            bars.add(bar)
            self.wait(0.6)
        rule = VGroup(label('Each month one third of the portfolio is renewed (Jegadeesh and Titman 1993)', 20),
                      label(f"Trades are netted stock by stock across sleeves; cost {p['cost_bps']} bps on every dollar traded",
                            20)).arrange(DOWN, buff=0.18).move_to([0, -2.9, 0])
        self.play(FadeIn(rule, shift=UP * 0.2), run_time=1)
        self.wait(3)


class TestResults(Scene):
    default_camera_config = dict(background_color=BG)

    def construct(self):
        cfg = load_config(ROOT / 'config.yaml')
        r = pd.read_csv(TABLES / 'backtest_returns.csv', parse_dates=['start', 'date'])
        r = r[r['block'] == 'test']
        net = r.pivot(index='date', columns='strategy', values='net')
        order = ['crsp_vw_index', 'momentum_12_1', 'universe_ew', 'ridge', 'ridge_pca', 'boosting', 'boosting_pca']
        wealth = pd.concat([pd.DataFrame(1.0, index=[r['start'].min()], columns=net.columns), (1 + net).cumprod()])[order]
        perf = pd.read_csv(TABLES / 'performance.csv')
        perf = perf[perf['block'] == 'test'].set_index('strategy')
        boot = pd.read_csv(TABLES / 'bootstrap_tests.csv')
        boot = boot[boot['block'] == 'test']
        rc = pd.read_csv(TABLES / 'reality_check.csv')
        rc = rc[rc['block'] == 'test'].set_index('benchmark')

        title = label(f"Test years, net of {cfg['portfolio']['cost_bps']} bps: growth of $1", 34, weight=BOLD)
        title.to_edge(UP, buff=0.4)
        self.play(Write(title), run_time=1)

        lo, hi = np.log(0.8), np.log(wealth.max().max() * 1.05)
        axes = Axes(x_range=[0, len(wealth) - 1, 12], y_range=[lo, hi, 1], width=9.6, height=5.4,
                    axis_config=dict(stroke_color=INK2, stroke_width=2, include_tip=False, include_ticks=False))
        axes.move_to([-1.3, -0.35, 0])
        grid, ylabels = VGroup(), VGroup()
        for v in [1, 1.5, 2, 3, 4]:
            if lo <= np.log(v) <= hi:
                grid.add(Line(axes.c2p(0, np.log(v)), axes.c2p(len(wealth) - 1, np.log(v))).set_stroke('#e6e6e6', 1.5))
                ylabels.add(label(f'${v:g}', 18, INK2).next_to(axes.c2p(0, np.log(v)), LEFT, buff=0.15))
        dates = wealth.index
        xlabels = VGroup(*[label(str(y), 18, INK2).next_to(axes.c2p(int(np.argmax(dates.year == y)), lo), DOWN, buff=0.15)
                           for y in range(dates.year.min() + 1, dates.year.max() + 1, 2)])
        self.play(FadeIn(axes), FadeIn(grid), FadeIn(ylabels), FadeIn(xlabels), run_time=1)

        lines = VGroup()
        for name in order:
            pts = [axes.c2p(i, np.log(v)) for i, v in enumerate(wealth[name].to_numpy())]
            ln = VMobject().set_points_as_corners(pts)
            width = 5 if name == 'universe_ew' else 3.2
            ln.set_stroke(Plots.colors[name], width)
            if name in ('momentum_12_1', 'crsp_vw_index'):
                dashes = 150 if name == 'momentum_12_1' else 400      # momentum dashed, the index dotted, as in Plots
                ln = DashedVMobject(ln, num_dashes=dashes).set_stroke(Plots.colors[name], width)
            lines.add(ln)
        self.play(*[ShowCreation(ln, rate_func=linear) for ln in lines], run_time=10)

        ends = Plots.spread_labels({k: np.log(v) for k, v in wealth.iloc[-1].items()}, 0.075)
        tags = VGroup(*[label(f'{Plots.names[k]}  ${wealth[k].iloc[-1]:.2f}', 17, INK)
                        .next_to(axes.c2p(len(wealth) - 1, y), RIGHT, buff=0.15) for k, y in ends.items()])
        self.play(LaggedStartMap(FadeIn, tags, lag_ratio=0.12), run_time=1.5)
        self.wait(2.5)

        # the verdict: the numbers of performance.csv and bootstrap_tests.csv
        title2 = label('Test years: risk-adjusted results, net of costs', 34, weight=BOLD).move_to(title)
        self.play(*[FadeOut(m) for m in [axes, grid, ylabels, xlabels, lines, tags]], Transform(title, title2), run_time=0.8)
        cols = ['Strategy', 'Net / yr', 'Sharpe', 'Max DD', 'IR vs universe', 'IR vs ridge']
        xs = [-5.75, -1.4, 0.2, 1.7, 3.5, 5.4]
        place = lambda m, xx, y, j: m.move_to([xx, y, 0], aligned_edge=LEFT) if j == 0 else m.move_to([xx, y, 0])
        head = VGroup(*[place(label(c, 20, INK2, BOLD), xx, 2.3, j) for j, (c, xx) in enumerate(zip(cols, xs))])
        fmt = lambda v, f: '' if pd.isna(v) else f.format(v)
        rows = VGroup()
        for i, s in enumerate(perf.loc[order].sort_values('ann_net', ascending=False).index):
            q = perf.loc[s]
            vals = [Plots.names[s], fmt(q['ann_net'], '{:.1%}'), fmt(q['sharpe'], '{:.2f}'), fmt(q['max_drawdown'], '{:.1%}'),
                    fmt(q['info_ratio_vs_universe'], '{:+.2f}'), fmt(q['info_ratio_vs_ridge'], '{:+.2f}')]
            row = VGroup(*[place(label(v, 20, INK), xx, 1.75 - i * 0.48, j) for j, (v, xx) in enumerate(zip(vals, xs))])
            sw = Square(0.22).set_fill(Plots.colors[s], 1).set_stroke(width=0).move_to([-6.2, 1.75 - i * 0.48, 0])
            rows.add(VGroup(sw, row))
        self.play(FadeIn(head), LaggedStartMap(FadeIn, rows, lag_ratio=0.1), run_time=2)

        vs = boot[boot['family'] == 'model vs universe']
        pca = boot[boot['family'] == 'PCA vs no PCA']
        bvr = boot[boot['family'] == 'boosting vs ridge']
        verdict = VGroup(
            label(f"Every model trails the equal-weighted universe: {vs['mean_diff_x12'].max():+.1%} to "
                  f"{vs['mean_diff_x12'].min():+.1%} a year (Holm p {vs['p_holm'].min():.2f} or more)", 21, INK, BOLD),
            label(f"Boosting vs ridge and PCA vs no PCA: no reliable difference "
                  f"(raw p {pd.concat([pca, bvr])['p_two_sided'].min():.2f} to {pd.concat([pca, bvr])['p_two_sided'].max():.2f})", 21),
            label(f"White's Reality Check, best model vs the universe: p = {rc.loc[BENCH_RC, 'p_value']:.2f}; "
                  f"best model vs ridge: p = {rc.loc[cfg['evaluation']['baseline_model'], 'p_value']:.2f}", 21),
            label(f"Paired block bootstrap of monthly net returns, {cfg['evaluation']['bootstrap']['block_months']}-month blocks, "
                  f"{cfg['evaluation']['bootstrap']['n_draws']:,} draws", 18, INK2),
        ).arrange(DOWN, buff=0.17).move_to([0, -2.65, 0])
        self.play(FadeIn(verdict, shift=UP * 0.2), run_time=1.2)
        self.wait(5)


class Pipeline(Scene):
    default_camera_config = dict(background_color=BG)

    def construct(self):
        cfg = load_config(ROOT / 'config.yaml')
        f, p = cfg['features'], cfg['portfolio']
        audit = pd.read_csv(TABLES / 'data_audit.csv')
        rows = pd.read_csv(TABLES / 'step05_target_summary.csv')['rows'].sum()
        leak = pd.read_csv(TABLES / 'leakage_tests.csv')
        n_set = len(pd.read_csv(TABLES / 'validation_results.csv'))
        n_refit = len(pd.read_csv(TABLES / 'refit_plan.csv'))

        title = label('The study in one picture', 34, weight=BOLD).to_edge(UP, buff=0.45)
        self.play(Write(title), run_time=1)
        top = [box(['WRDS data', 'CRSP, Compustat,', 'I/B/E/S, Fama-French'], fill='#ececec'),
               box(['01  Clean', 'duplicates, delistings,', 'report dates, volume']),
               box(['02  Universe', 'S&P 500 members each date,', f"no financials: ~{audit['universe'].mean():.0f} stocks"]),
               box(['03-04  Features', f"{len(f['price'])} price + {len(f['fundamental'])} fundamental,",
                    'known on the signal day']),
               box(['05  Target', '3-month return vs average;', f'rank-scaled, {rows:,} rows'])]
        bottom = [box(['06  Leakage tests', f"{leak['test'].nunique()} tests, {len(leak)} checks:", 'all pass'], fill='#e4f3ea'),
                  box(['07  Models', 'ridge, boosting, each', f'with and without PCA']),
                  box(['Freeze', f'{n_set} settings tried on', 'validation; tag "freeze"'], fill='#e4f3ea', stroke='#008a17'),
                  box(['08  Portfolio', f"top {p['top_fraction']:.0%}, {p['n_sleeves']} sleeves,",
                       f"{p['cost_bps']} bps per dollar traded"]),
                  box(['09  Evaluation', 'Sharpe, CAGR, IC,', 'bootstrap, Reality Check'])]
        g1 = VGroup(*top).arrange(RIGHT, buff=0.38).move_to([0, 1.35, 0])
        g2 = VGroup(*bottom).arrange(RIGHT, buff=0.38).move_to([0, -0.95, 0])
        for g in (g1, g2):
            for i, b in enumerate(g):
                anims = [FadeIn(b, shift=RIGHT * 0.15)]
                if i:
                    anims.append(GrowArrow(Arrow(g[i - 1].get_right(), b.get_left(), buff=0.04).set_color(INK2)))
                self.play(*anims, run_time=0.55)
            if g is g1:
                turn = VGroup(Line(g1[-1].get_bottom(), [g1[-1].get_x(), 0.17, 0]),
                              Line([g1[-1].get_x(), 0.17, 0], [g2[0].get_x(), 0.17, 0]),
                              Arrow([g2[0].get_x(), 0.17, 0], g2[0].get_top(), buff=0)).set_color(INK2)
                self.play(ShowCreation(turn), run_time=0.6)
        note = VGroup(
            label(f'Refit every January on an expanding window: {n_refit} refits, each learning only from labels that '
                  'had already ended', 19),
            label('One command rebuilds every number from the raw data: run_all.py, about 2 minutes, byte-identical', 19, INK2),
        ).arrange(DOWN, buff=0.16).move_to([0, -2.75, 0])
        self.play(FadeIn(note, shift=UP * 0.15), run_time=1)
        self.wait(4)


class PurgeEmbargo(Scene):
    default_camera_config = dict(background_color=BG)

    def construct(self):
        cfg = load_config(ROOT / 'config.yaml')
        h = cfg['target']['horizon_months']
        plan = pd.read_csv(TABLES / 'refit_plan.csv', parse_dates=['fit_date', 'last_label_end', 'first_score'])
        first_test = plan[plan['fit_date'] >= pd.Timestamp(cfg['dates']['test'][0])].iloc[0]
        fit = first_test['fit_date']
        val_end = pd.Timestamp(cfg['dates']['validation'][1])
        m0 = (val_end - pd.DateOffset(months=3)).to_period('M')
        months = pd.period_range(m0, periods=11, freq='M')
        x = lambda d: -5.6 + ((pd.Timestamp(d).to_period('M') - m0).n + (pd.Timestamp(d).day - 1) / 30.5) * 1.1

        title = label('Purging and embargo (Lecture 1): what a refit may learn from', 32, weight=BOLD).to_edge(UP, buff=0.45)
        self.play(Write(title), run_time=1)
        axis = Line([x(months[0].start_time), -1.6, 0], [x(months[-1].end_time), -1.6, 0]).set_stroke(INK2, 2)
        mlab = VGroup(*[label(f'{m:%b %y}', 16, INK2).move_to([x(m.start_time) + 0.55, -1.9, 0]) for m in months])
        self.play(ShowCreation(axis), FadeIn(mlab), run_time=0.8)

        val = Rectangle(width=x(val_end) - x(months[0].start_time), height=0.28).set_fill(BLOCK['validation'], 1).set_stroke(width=0)
        val.move_to([(x(months[0].start_time) + x(val_end)) / 2, -1.35, 0])
        test0 = pd.Timestamp(cfg['dates']['test'][0])
        tst = Rectangle(width=x(months[-1].end_time) - x(test0), height=0.28).set_fill(BLOCK['test'], 1).set_stroke(width=0)
        tst.move_to([(x(test0) + x(months[-1].end_time)) / 2, -1.35, 0])
        emb = Rectangle(width=x(test0) - x(val_end), height=0.28).set_fill('#d9d9d9', 1).set_stroke(width=0)
        emb.move_to([(x(val_end) + x(test0)) / 2, -1.35, 0])
        blabs = VGroup(label('validation', 16).move_to(val), label('embargo: 3-month gap', 16).move_to(emb),
                       label('test', 16).move_to(tst))
        self.play(FadeIn(val), FadeIn(emb), FadeIn(tst), FadeIn(blabs), run_time=0.8)

        # one training row per signal month, each with its 3-month label window
        sig = pd.date_range(months[1].start_time, periods=6, freq='ME') - pd.Timedelta(days=1)   # 3 validation + 3 gap months
        bars = []
        for i, d in enumerate(sig):
            end = d + pd.DateOffset(months=h)
            b = Rectangle(width=x(end) - x(d), height=0.24).set_fill('#257de0', 0.85).set_stroke(width=0)
            b.move_to([(x(d) + x(end)) / 2, 1.6 - i * 0.48, 0])
            dot = Dot([x(d), b.get_y(), 0], radius=0.07).set_fill(INK, 1)
            bars.append((VGroup(b, dot), end))
        cap = label(f'Each row: features on the signal day (dot), target = the next {h} months (bar)', 19).move_to([0, 2.45, 0])
        self.play(FadeIn(cap), LaggedStartMap(FadeIn, VGroup(*[b for b, _ in bars]), lag_ratio=0.15), run_time=1.6)
        self.wait(0.8)

        fl = DashedLine([x(fit), 2.05, 0], [x(fit), -1.6, 0], dash_length=0.08).set_stroke('#ec4647', 3)
        ft = label(f'refit {fit:%d %b %Y}', 18, '#ec4647', BOLD).next_to(fl, UP, buff=0.05)
        self.play(ShowCreation(fl), FadeIn(ft), run_time=0.8)
        purged = VGroup(*[b for b, end in bars if end >= fit])
        kept = VGroup(*[b for b, end in bars if end < fit])
        self.play(*[m[0].animate.set_fill('#ec4647', 0.85) for m in purged], run_time=0.8)
        txt = VGroup(
            label(f'Purged: the {len(purged)} gap months, whose labels are still open on the fit date (window_end >= fit date)',
                  19, '#ec4647'),
            label(f"Kept: labels ended by {first_test['last_label_end']:%d %b %Y}; this refit trains on "
                  f"{first_test['train_rows']:,} rows", 19, '#257de0'),
        ).arrange(DOWN, buff=0.14, aligned_edge=LEFT).move_to([0, -2.75, 0])
        self.play(FadeIn(txt[0]), purged.animate.set_opacity(0.25), run_time=1)
        self.play(FadeIn(txt[1]), kept.animate.set_opacity(1), run_time=0.8)
        self.wait(1.2)
        quote = label('"Training data must not contain information from the period being predicted." (Lecture 1)',
                      19, INK2).move_to([0, -3.55, 0])
        self.play(FadeIn(quote), run_time=0.8)
        self.wait(4)


class RankScaling(Scene):
    default_camera_config = dict(background_color=BG)

    def construct(self):
        title = label('Cross-sectional scaling: rank each feature within its date', 32, weight=BOLD).to_edge(UP, buff=0.45)
        self.play(Write(title), run_time=1)
        names = list('ABCDEFGH')
        raw = [0.31, 1.42, 0.08, np.nan, 0.66, 0.27, 2.95, 0.54]       # made-up book-to-market values
        s = pd.Series(raw, index=names)
        rank = s.rank()
        n = s.notna().sum()
        scaled = ((rank - 0.5) / n - 0.5).fillna(0.0)
        cols = [-4.2, -1.9, 0.6, 3.6]
        heads = VGroup(*[label(t, 20, INK2, BOLD).move_to([c, 2.25, 0]) for t, c in
                         zip(['Stock', 'Book-to-market', 'Rank (of 7)', 'Scaled'], cols)])
        self.play(FadeIn(heads), run_time=0.6)
        y = lambda i: 1.7 - i * 0.48
        c0 = VGroup(*[label(k, 20).move_to([cols[0], y(i), 0]) for i, k in enumerate(names)])
        c1 = VGroup(*[label('missing' if np.isnan(v) else f'{v:.2f}', 20, '#ec4647' if np.isnan(v) else INK)
                      .move_to([cols[1], y(i), 0]) for i, v in enumerate(raw)])
        self.play(FadeIn(c0), LaggedStartMap(FadeIn, c1, lag_ratio=0.08), run_time=1.2)
        note = label('Illustration with made-up values (stock-level WRDS data cannot be shown)', 17, INK2).move_to([0, -2.4, 0])
        self.play(FadeIn(note), run_time=0.5)
        self.wait(0.6)
        c2 = VGroup(*[label('-' if np.isnan(r) else f'{r:.0f}', 20).move_to([cols[2], y(i), 0]) for i, r in enumerate(rank)])
        self.play(*[TransformFromCopy(a, b) for a, b in zip(c1, c2)], run_time=1.2)
        f1 = label('(rank - 0.5) / 7 - 0.5', 18, INK2).move_to([cols[3], 2.65, 0])
        c3 = VGroup(*[label(f'{v:+.3f}', 20, '#257de0' if not np.isnan(raw[i]) else '#ec4647').move_to([cols[3], y(i), 0])
                      for i, v in enumerate(scaled)])
        self.play(FadeIn(f1), *[TransformFromCopy(a, b) for a, b in zip(c2, c3)], run_time=1.2)
        self.wait(0.6)
        miss = SurroundingRectangle(VGroup(c1[3], c3[3]), buff=0.12).set_stroke('#ec4647', 2)
        self.play(ShowCreation(miss), run_time=0.6)
        why = VGroup(
            label('Values run from -0.5 to +0.5 on every date; a missing value gets 0, the middle rank', 19),
            label('A few large or volatile names cannot dominate, and features compare through time (project brief)', 19),
            label('Uses only the stocks of the same date, so this step cannot leak information across dates', 19, '#008a17'),
        ).arrange(DOWN, buff=0.14).move_to([0, -3.1, 0])
        self.play(FadeOut(note), FadeIn(why, shift=UP * 0.15), run_time=1)
        self.wait(4.5)


class Tuning(Scene):
    default_camera_config = dict(background_color=BG)

    def construct(self):
        cfg = load_config(ROOT / 'config.yaml')
        tol = cfg['models']['tie_tolerance']
        res = pd.read_csv(TABLES / 'validation_results.csv')
        import yaml
        with open(TABLES / 'frozen_settings.yaml') as fh:
            frozen = yaml.safe_load(fh)['models']
        models = ['ridge', 'ridge_pca', 'boosting', 'boosting_pca']
        lo, hi = -0.04, 0.015
        x = lambda v: -3.4 + (v - lo) / (hi - lo) * 9.4

        title = label(f'Tuning on the validation years: {len(res)} settings, one rule written in advance', 30, weight=BOLD)
        self.play(Write(title.to_edge(UP, buff=0.45)), run_time=1)
        axis = Line([x(lo), -1.55, 0], [x(hi), -1.55, 0]).set_stroke(INK2, 2)
        ticks = VGroup(*[VGroup(Line([x(v), -1.6, 0], [x(v), -1.5, 0]).set_stroke(INK2, 2),
                                label(f'{v:+.2f}' if v else '0', 16, INK2).move_to([x(v), -1.85, 0]))
                         for v in [-0.04, -0.03, -0.02, -0.01, 0, 0.01]])
        zero = DashedLine([x(0), 2.2, 0], [x(0), -1.55, 0], dash_length=0.07).set_stroke(INK2, 1.5)
        xl = label('validation mean monthly rank IC (score vs realised 3-month return)', 17, INK2).move_to([1.3, -2.2, 0])
        self.play(ShowCreation(axis), FadeIn(ticks), ShowCreation(zero), FadeIn(xl), run_time=0.8)

        for i, m in enumerate(models):
            yy = 1.75 - i * 0.95
            g = res[res['model'] == m]
            name = label(f'{Plots.names[m]}  ({len(g)})', 19, INK).move_to([-6.9, yy, 0], aligned_edge=LEFT)
            dots = VGroup(*[Dot([x(v), yy, 0], radius=0.075).set_fill(Plots.colors[m], 0.45) for v in g['mean_rank_corr']])
            best = g['mean_rank_corr'].max()
            band = Rectangle(width=x(best) - x(best - tol), height=0.42).set_fill(Plots.colors[m], 0.15).set_stroke(width=0)
            band.move_to([(x(best) + x(best - tol)) / 2, yy, 0])
            pick = frozen[m]['validation_mean_rank_corr']
            star = Dot([x(pick), yy, 0], radius=0.13).set_fill(Plots.colors[m], 1).set_stroke(INK, 2)
            tag = label(frozen[m]['setting'], 15, INK2).next_to(star, UP, buff=0.12)
            tag = VGroup(BackgroundRectangle(tag, color=BG, fill_opacity=1, buff=0.05), tag)
            self.play(FadeIn(name), LaggedStartMap(FadeIn, dots, lag_ratio=0.03), run_time=0.9)
            self.play(FadeIn(band), FadeIn(star, scale=1.5), FadeIn(tag), run_time=0.6)
        rule = label(f'Rule: highest mean rank IC; within {tol} of the best, the simplest setting wins (shaded band)', 19)
        rule.move_to([0, -2.75, 0])
        self.play(FadeIn(rule), run_time=0.8)
        self.wait(2.5)

        # the ridge penalty path: more shrinkage gave a better validation IC
        r = res[res['model'] == 'ridge'].copy()
        r['alpha'] = r['setting'].str.replace('alpha=', '').astype(float)
        r = r.sort_values('alpha')
        keep = VGroup(title)
        self.play(*[FadeOut(mob) for mob in self.mobjects if mob not in keep], run_time=0.7)
        t2 = label('Ridge: the validation IC improves as the penalty grows', 30, weight=BOLD).move_to(title)
        plan = pd.read_csv(TABLES / 'refit_plan.csv', parse_dates=['fit_date'])
        rows = plan.loc[plan['fit_date'] < pd.Timestamp(cfg['dates']['test'][0]), 'train_rows']
        diag = (rows.min() / 12, rows.max() / 12)     # rank-scaled features have variance 1/12, so X'X diagonal ~ rows / 12
        self.play(Transform(title, t2), run_time=0.6)
        ylo, yhi = r['mean_rank_corr'].min() - 0.0005, r['mean_rank_corr'].max() + 0.0005
        px = lambda i: -4.5 + i * 2.0
        py = lambda v: -1.2 + (v - ylo) / (yhi - ylo) * 3.0
        pts = [np.array([px(i), py(v), 0]) for i, v in enumerate(r['mean_rank_corr'])]
        path = VMobject().set_points_as_corners(pts).set_stroke(Plots.colors['ridge'], 4)
        dots = VGroup(*[Dot(p, radius=0.1).set_fill(Plots.colors['ridge'], 1) for p in pts])
        xs = VGroup(*[label(f'alpha = {a:g}', 17, INK2).move_to([px(i), -2.05, 0]) for i, a in enumerate(r['alpha'])])
        vals = VGroup(*[label(f'{v:+.4f}', 16).next_to(p, DOWN + RIGHT * 0.6, buff=0.12) for v, p in zip(r['mean_rank_corr'], pts)])
        self.play(FadeIn(xs), ShowCreation(path), LaggedStartMap(FadeIn, dots, lag_ratio=0.2), run_time=1.6)
        self.play(FadeIn(vals), run_time=0.6)
        why = VGroup(
            label('Larger alpha: more bias, less variance (Lecture 2). Here more shrinkage gave a better validation IC.', 19),
            label(f"The pick is the edge of the grid, and still light shrinkage: X'X has diagonal near {diag[0]:,.0f} to "
                  f"{diag[1]:,.0f}.", 19, INK2),
            label('The grid was written before tuning and was not widened after seeing the validation years.', 19, INK2),
        ).arrange(DOWN, buff=0.16).move_to([0, -2.95, 0])
        self.play(FadeIn(why, shift=UP * 0.15), run_time=1)
        self.wait(4.5)
