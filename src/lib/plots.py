"""Figures for the report and slides. One class of static methods, as Plots2D in the course code.

Every method takes tables step 09 already computed and writes one PNG; nothing is calculated here
except what is drawn (wealth, drawdown). Colors follow the strategy, never its rank, so a model has the
same color in every figure. Models get the four categorical colors; benchmarks are black or gray.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class Plots():
    colors: dict = {'ridge': '#257de0', 'boosting': '#f47230', 'ridge_pca': '#00b894', 'boosting_pca': '#6a4ce2',
                    'universe_ew': '#191919', 'momentum_12_1': '#8c8c8c', 'crsp_vw_index': '#8c8c8c',
                    'crsp_ew_index': '#b4b4b4'}
    styles: dict = {'universe_ew': '-', 'momentum_12_1': '--', 'crsp_vw_index': ':', 'crsp_ew_index': ':'}
    names:  dict = {'ridge': 'Ridge', 'boosting': 'Boosting', 'ridge_pca': 'Ridge + PCA',
                    'boosting_pca': 'Boosting + PCA', 'universe_ew': 'Equal-weighted universe',
                    'momentum_12_1': '12-1 momentum', 'crsp_vw_index': 'CRSP value-weighted index',
                    'crsp_ew_index': 'CRSP equal-weighted index'}

    @staticmethod
    def style(ax, title, ylabel):
        '''Recessive grid and axes, plain title.'''
        ax.set_title(title, loc='left', fontsize=11)
        ax.set_ylabel(ylabel)
        ax.grid(True, color='#e6e6e6', linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ['top', 'right']:
            ax.spines[side].set_visible(False)
        for side in ['left', 'bottom']:
            ax.spines[side].set_color('#999999')

    @staticmethod
    def line(ax, s, name, label_end=True):
        '''One strategy line with its color, dash and (optionally) a name at its last point.'''
        lw = 2.2 if name == 'universe_ew' else 1.8
        ax.plot(s.index, s.values, color=Plots.colors.get(name, '#333333'), linestyle=Plots.styles.get(name, '-'),
                linewidth=lw, label=Plots.names.get(name, name))
        if label_end:
            ax.annotate(Plots.names.get(name, name), (s.index[-1], s.values[-1]), xytext=(4, 0),
                        textcoords='offset points', va='center', fontsize=8, color='#333333')

    @staticmethod
    def save(fig, filename):
        fig.tight_layout()
        fig.savefig(filename, dpi=160, bbox_inches='tight')
        plt.close(fig)

    @staticmethod
    def spread_labels(ends, gap):
        '''Push end-of-line label positions apart so no two are closer than gap. Input/Output: {name: y}'''
        order = sorted(ends, key=ends.get)
        out, last = {}, -np.inf
        for k in order:
            out[k] = max(ends[k], last + gap)
            last = out[k]
        return out

    @staticmethod
    def cumulative(net, title, filename):
        '''
        Input: net (DataFrame) - monthly net returns, one column per strategy, dates as index
        Output: PNG of the growth of $1 (log scale), each line named at its end
        '''
        fig, ax = plt.subplots(figsize=(10, 5.5))
        wealth = (1 + net).cumprod()
        first = wealth.index[0] - (wealth.index[1] - wealth.index[0])
        wealth = pd.concat([pd.DataFrame(1.0, index=[first], columns=wealth.columns), wealth])
        for name in wealth.columns:
            Plots.line(ax, wealth[name], name, label_end=False)
        ax.set_yscale('log')
        ends = Plots.spread_labels({k: np.log(v) for k, v in wealth.iloc[-1].items()}, 0.035)
        for k, y in ends.items():
            ax.annotate(f'{Plots.names.get(k, k)}  ${wealth[k].iloc[-1]:.2f}', (wealth.index[-1], np.exp(y)),
                        xytext=(6, 0), textcoords='offset points', va='center', fontsize=8, color='#333333')
        lo, hi = wealth.min().min(), wealth.max().max()
        ticks = [t for t in [0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 5, 6, 8, 10] if lo * 0.95 <= t <= hi * 1.05]
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'${v:g}'))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        Plots.style(ax, title, 'Value of $1 (log scale)')
        ax.legend(loc='upper left', fontsize=8, frameon=False)
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator())
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%Y'))
        ax.margins(x=0.0)
        Plots.save(fig, filename)

    @staticmethod
    def drawdowns(net, title, filename):
        '''Input: net (DataFrame) - monthly net returns per strategy. Output: PNG of the fall from the last peak.'''
        fig, ax = plt.subplots(figsize=(10, 4.5))
        wealth = (1 + net).cumprod()
        dd = wealth / wealth.cummax() - 1
        for name in dd.columns:
            Plots.line(ax, dd[name] * 100, name, label_end=False)
        Plots.style(ax, title, 'Drawdown (%)')
        ax.legend(loc='lower left', fontsize=8, frameon=False, ncol=2)
        Plots.save(fig, filename)

    @staticmethod
    def pca_vs_full(net, bench, title, filename):
        '''
        Input: net (DataFrame) - monthly net returns of the four models; bench (Series) - universe_ew net
        Output: PNG, two panels: value of $1 held in each model relative to the universe, PCA vs no PCA
        '''
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, pair in zip(axes, [['ridge', 'ridge_pca'], ['boosting', 'boosting_pca']]):
            for name in pair:
                rel = (1 + net[name]).cumprod() / (1 + bench).cumprod()
                Plots.line(ax, rel, name, label_end=False)
            ax.axhline(1.0, color='#191919', linewidth=1.0)
            Plots.style(ax, f'{Plots.names[pair[0]]}: without vs with PCA', 'Wealth relative to universe')
            ax.legend(loc='lower left', fontsize=8, frameon=False)
        fig.suptitle(title, x=0.01, ha='left', fontsize=12)
        Plots.save(fig, filename)

    @staticmethod
    def bars(values, title, xlabel, filename, fmt='{:.1%}'):
        '''Input: values (Series) - one number per strategy. Output: horizontal bar chart, value at each bar end.'''
        v = values.sort_values()
        fig, ax = plt.subplots(figsize=(8, 0.45 * len(v) + 1.2))
        ax.barh([Plots.names.get(k, k) for k in v.index], v.values, height=0.6,
                color=[Plots.colors.get(k, '#333333') for k in v.index])
        for i, x in enumerate(v.values):
            ax.annotate(fmt.format(x), (x, i), xytext=(4, 0), textcoords='offset points', va='center', fontsize=8)
        Plots.style(ax, title, '')
        ax.set_xlabel(xlabel)
        if '%' in fmt:
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.grid(axis='y', visible=False)
        Plots.save(fig, filename)

    @staticmethod
    def deciles(table, title, filename):
        '''
        Input: table (DataFrame) - model, decile (1 = lowest score), mean_y (average 3-month demeaned return)
        Output: PNG, one small panel per model
        '''
        models = list(dict.fromkeys(table['model']))
        fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 3.6), sharey=True)
        for ax, m in zip(np.atleast_1d(axes), models):
            g = table[table['model'] == m]
            ax.bar(g['decile'], g['mean_y'] * 100, color=Plots.colors.get(m), width=0.75)
            ax.axhline(0, color='#191919', linewidth=0.8)
            Plots.style(ax, Plots.names.get(m, m), '3-month return vs average (%)' if ax is np.atleast_1d(axes)[0] else '')
            ax.set_xticks(range(1, 11))
            ax.set_xlabel('Score decile (10 = highest)')
        fig.suptitle(title, x=0.01, ha='left', fontsize=12)
        Plots.save(fig, filename)

    @staticmethod
    def cost_lines(table, bench, base_bps, title, filename):
        '''
        Input: table (DataFrame) - strategy, cost_bps, ann_net; bench (str) - benchmark strategy name;
               base_bps (int) - the cost used in the main results
        Output: PNG of annual net return against the cost level
        '''
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for name, g in table.groupby('strategy', sort=False):
            ax.plot(g['cost_bps'], g['ann_net'] * 100, color=Plots.colors.get(name), linestyle=Plots.styles.get(name, '-'),
                    marker='o', markersize=4, linewidth=1.8, label=Plots.names.get(name, name))
        ax.axvline(base_bps, color='#999999', linewidth=0.8, linestyle='--')
        ax.annotate(f'base case {base_bps} bps', (base_bps, ax.get_ylim()[1]), xytext=(4, -10),
                    textcoords='offset points', fontsize=8, color='#666666')
        Plots.style(ax, title, 'Annual net return (%)')
        ax.set_xlabel('Cost per dollar traded (bps)')
        ax.legend(fontsize=8, frameon=False)
        Plots.save(fig, filename)

    @staticmethod
    def rank_corr(monthly, window, title, filename):
        '''
        Input: monthly (DataFrame) - one column per model, monthly rank correlation; window (int) - months
        Output: PNG, one panel per model: monthly bars in gray and the rolling mean in the model color
        '''
        fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True, sharey=True)
        for ax, m in zip(axes.ravel(), monthly.columns):
            s = monthly[m]
            ax.bar(s.index, s.values, width=20, color='#c8c8c8')
            ax.plot(s.index, s.rolling(window).mean(), color=Plots.colors.get(m), linewidth=2,
                    label=f'{window}-month average')
            ax.axhline(0, color='#191919', linewidth=0.8)
            Plots.style(ax, f'{Plots.names.get(m, m)} (mean {s.mean():+.3f})', 'Rank correlation')
            ax.legend(loc='lower left', fontsize=8, frameon=False)
        fig.suptitle(title, x=0.01, ha='left', fontsize=12)
        Plots.save(fig, filename)
