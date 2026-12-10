"""
Animations for the 15-minute presentation, made with manimgl (github.com/3b1b/manim)

Run (from the project root, in the animation environment, never the system Python):
    PATH="$PWD/.venv-anim/bin:$PATH" manimgl presentation/scenes.py SplitAndRefit Sleeves TestResults \
        -w --hd --video_dir outputs/animations
Setup once (separate from .venv so the graded pipeline keeps its own small requirements):
    python3.12 -m venv .venv-anim
    .venv-anim/bin/pip install -r presentation/requirements-anim.txt
    ln -sf "$(.venv-anim/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" .venv-anim/bin/ffmpeg

Rules
- Every number shown is read from config.yaml or outputs/tables/ (written by steps 07 to 09). Nothing is
  typed in by hand, so the videos always agree with the report.
- Colors and strategy names come from src/lib/plots.Plots, so a model looks the same in the figures and
  in the videos.

Scenes
    SplitAndRefit   the train / validation / test blocks with 3-month gaps, and the January refits on an
                    expanding window whose labels all ended before the fit date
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
BLOCK = {'train': '#9dc8f7', 'validation': '#ffd59e', 'test': '#b8ecd9'}


def label(s, size=24, color=INK, weight=NORMAL):
    '''One line of text in the presentation font.'''
    return Text(s, font=FONT, font_size=size, weight=weight).set_color(color)


def bracket(mob, buff=0.15, depth=0.15):
    '''A square bracket under a mobject, drawn from lines (Brace needs LaTeX, which is not installed).'''
    l, r, y = mob.get_left()[0], mob.get_right()[0], mob.get_bottom()[1] - buff
    return VGroup(Line([l, y, 0], [l, y - depth, 0]), Line([l, y - depth, 0], [r, y - depth, 0]),
                  Line([r, y - depth, 0], [r, y, 0])).set_stroke(INK, 2.5)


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
        rng = np.random.default_rng(cfg['project']['seed'])
        scores = np.sort(rng.normal(size=n))[::-1]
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
            label(f"Paired block bootstrap of monthly net returns, {cfg['evaluation']['bootstrap']['block_months']}-month blocks, "
                  f"{cfg['evaluation']['bootstrap']['n_draws']:,} draws", 18, INK2),
        ).arrange(DOWN, buff=0.2).move_to([0, -2.55, 0])
        self.play(FadeIn(verdict, shift=UP * 0.2), run_time=1.2)
        self.wait(5)
