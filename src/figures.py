"""图表与 CSV 文件使用同一份统计结果。"""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.transforms import Bbox
import numpy as np

from .stats import OUT

INK, GRID, GREY = '#213446', '#D6DFE4', '#687784'
ROSE, BLUE, GREEN = '#BF8291', '#446D8D', '#86B7A6'
DARK, TEAL = '#944F63', '#087F72'
UNIT = '缩短率差（百分点）'
STEPS = (100, 500, 1000)
LABELS = ['100 步', '500 步', '1,000 步']
TITLES = {
    2: ('history', '训练和测试均用历史经验时的增益', ['与初始规则比较', '与仅用当轮反馈比较']),
    5: ('feedback', '当轮反馈和历史经验的增益', []),
    6: ('primary', '两个测试集上四路取优的额外增益', ['公开测试集', '独立测试集']),
    7: ('maps', '两种训练方式的逐图比较', []),
    8: ('orders', '训练顺序对额外增益的影响', ['两种训练顺序', '逐组剔除后的增益']),
    9: ('training', '训练轮数与两组平均缩短率之差', ['DACT 100步', 'DACT 500步', 'DACT 1,000步']),
    10: ('rollback', '按验证结果选择版本的收益', ['与全部保留比较', '与随机保留比较']),
}


def fonts():
    for style in ('Regular', 'Bold'):
        fm.fontManager.addfont(Path(__file__).parent / 'fonts' / (style + '.ttf'))
    font = 'Atlas SC'
    mpl.rcParams.update({
        'font.family': [font, 'DejaVu Sans'], 'font.size': 10,
        'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK,
        'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.left': False,
        'axes.spines.right': False, 'axes.edgecolor': INK, 'axes.linewidth': .75,
        'axes.axisbelow': True, 'ytick.major.size': 0, 'ytick.major.pad': 5,
        'xtick.major.size': 3, 'legend.frameon': False, 'pdf.fonttype': 42,
        'svg.fonttype': 'path', 'svg.hashsalt': 'DACT-RSI'})


def fmt(value, digits=6, sign=False):
    return format(value, ('+' if sign else '') + f'.{digits}f').replace('-', '−')


def horizontal(ax, limits, ticks, digits, ylabel=True):
    ax.set_xlim(*limits)
    ax.set_xticks(ticks, [fmt(t, digits) if t else '0' for t in ticks], fontsize=11.5 if ylabel else 9)
    for t in ticks:
        ax.axvline(t, color=GRID if t else GREY, lw=.75, ls='-' if t else '--')
    ax.set_xlabel(UNIT, labelpad=7, fontsize=13 if ylabel else 11)
    if ylabel:
        ax.set_ylim(2.42, -.5)
        ax.set_yticks(range(3), LABELS, fontsize=13)


def expand(ax, values, vertical=False):
    # 当新结果超出原图范围时，扩大坐标轴。
    lo, hi = ax.get_ylim() if vertical else ax.get_xlim()
    left, right = min(values), max(values)
    if lo <= left and right <= hi:
        return
    margin = .05 * max(hi-lo, right-left)
    bounds = min(lo, left-margin), max(hi, right+margin)
    axis = ax.yaxis if vertical else ax.xaxis
    axis.set_major_locator(mpl.ticker.MaxNLocator(nbins=6 if vertical else 3))
    axis.set_major_formatter(mpl.ticker.FuncFormatter(
        lambda v, _: '0' if abs(v) < 1e-12 else fmt(v, 4 if vertical else 5)))
    (ax.set_ylim if vertical else ax.set_xlim)(*bounds)


def intervals(panel, records, number):
    ax = panel(.195, .25, .57, .68)
    if number == 2:
        horizontal(ax, (0, .012), [0, .003, .006, .009, .012], 3)
    elif number == 6:
        horizontal(ax, (-.001, .001), [-.0008, 0, .0008], 4)
    else:
        horizontal(ax, (-.0004, .00215), [0, .001, .002], 3)
    expand(ax, [r[k] for r in records for k in ('low95', 'high95', 'pp')])
    for y, row in enumerate(records):
        lo, hi, val = (row[k] for k in ('low95', 'high95', 'pp'))
        ax.barh(y, hi-lo, left=lo, height=.31, color=GREEN if number == 10 else ROSE)
        ax.vlines(val, y-.155, y+.155, color=INK, lw=1.45)
        ax.text(1.055, y, fmt(val, sign=True), transform=ax.get_yaxis_transform(),
                fontsize=12.2, va='center', weight='bold' if row['primary'] else 'normal')


def feedback(panel, groups):
    ax = panel(.135, .17, .84, .71)
    for i, (marker, color) in enumerate(zip('osD', [BLUE, TEAL, '#A3435D'])):
        rows = [g[i] for g in groups]
        m, lo, hi = (np.array([r[k] for r in rows]) for k in ('pp', 'low95', 'high95'))
        ax.errorbar(np.arange(3)+(i-1)*.225, m, yerr=[m-lo, hi-m], fmt=marker,
                    color=color, mec='white', mew=.85, ms=7.5, capsize=6,
                    label=LABELS[i], lw=1.5)
    ax.set(xlim=(-.49, 2.49), ylim=(-.001, .006), ylabel=UNIT)
    ax.set_yticks(np.arange(-1, 7)/1000, [fmt(i/1000, 3) if i else '0' for i in range(-1, 7)])
    expand(ax, [r[k] for g in groups for r in g for k in ('low95', 'high95')], True)
    ax.set_xticks(range(3), ['仅用当轮反馈\n对比初始规则', '仅测试时用历史经验\n对比仅用当轮反馈',
                             '训练和测试均用历史经验\n对比仅测试时用历史经验'], fontsize=11)
    ax.tick_params(axis='x', length=0)
    ax.spines['left'].set_visible(True)
    ax.grid(axis='y', color=GRID)
    ax.axhline(0, color=GREY, ls='--', lw=.9)
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=3, handlelength=1)


def maps(panel, records):
    ax = panel(.115, .215, .84, .655)
    ax.set(xlim=(0, 100), ylim=(2.55, -.5), xlabel='地图占比（%）')
    ax.set_yticks(range(3), LABELS, fontsize=13)
    left = np.zeros(3)
    labels = ['训练和测试均用历史经验，路线更短', '持平', '仅测试时用历史经验，路线更短']
    totals = [sum(r[k] for k in ('win', 'tie', 'loss')) for r in records]
    for k, col, label in zip(('win', 'tie', 'loss'), (ROSE, '#E3E8EC', '#8BAFCB'), labels):
        values = np.array([100*r[k]/n for r, n in zip(records, totals)])
        ax.barh(range(3), values, left=left, color=col, height=.73, edgecolor='white', label=label)
        for i, v in enumerate(values):
            ax.text(left[i]+v/2, i, f'{v:.2f}%', ha='center', va='center', fontsize=12)
        left += values
    ax.legend(ncol=3, loc='lower center', bbox_to_anchor=(.45, 1), fontsize=11, handlelength=1.6)


def orders(panel, rows, omit):
    ax = panel(.185, .16, .61, .70)
    y = np.arange(1, 9)
    ax.set_yticks(y)
    ax.set_ylim(8.6, .6)
    ax.set_ylabel('剔除的训练组' if omit else '训练组')
    if omit:
        horizontal(ax, (.00018, .00032), [.00018, .00022, .00026, .00030], 5, False)
        ax.axvline(np.mean([r['mean'] for r in rows]), color=GREY, ls='--', label='全部 8 组')
        ax.plot([r['leave_out'] for r in rows], y, 'o', color=DARK, label='其余 7 组')
    else:
        horizontal(ax, (-.0003, .00087), [-.0003, 0, .0003, .0006], 4, False)
        for i, r in enumerate(rows, 1):
            ax.plot([r['original'], r['permuted']], [i, i], color=GREY, lw=1.25)
        for key, marker, color, label in [('original', 'o', BLUE, '原顺序'),
                                          ('permuted', 's', BLUE, '打乱顺序'),
                                          ('mean', 'D', DARK, '组内均值')]:
            ax.plot([r[key] for r in rows], y, marker, color=color, label=label,
                    mfc='white' if key == 'permuted' else color, ms=5.8)
    fields = ('leave_out',) if omit else ('original', 'permuted', 'mean')
    expand(ax, [r[k] for r in rows for k in fields])
    for i, r in enumerate(rows, 1):
        ax.text(1.025, i, fmt(r['leave_out' if omit else 'mean']),
                transform=ax.get_yaxis_transform(), va='center', fontsize=10)
    ax.legend(loc='lower center', bbox_to_anchor=(.51, 1.01), ncol=3, fontsize=10.5,
              columnspacing=1.3, handletextpad=.3, handlelength=1.5)


def training(panel, rows):
    ax = panel(.29, .228, .674, .693)
    x, m, lo, hi = ([r[k] for r in rows] for k in ('rounds', 'pp', 'low95', 'high95'))
    ax.fill_between(x, lo, hi, color='#EBD8DD', zorder=0)
    ax.plot(x, m, '-o', color=DARK, lw=1.65, ms=5.5)
    ax.set(ylim=(-.00325, .00325), xlim=(13, 67), xlabel='训练轮次', ylabel=UNIT)
    ax.set_xticks(x)
    ax.set_yticks(np.arange(-3, 4)/1000, [fmt(i/1000, 3) if i else '0' for i in range(-3, 4)])
    ax.spines['left'].set_visible(True)
    ax.grid(axis='y', color=GRID)
    ax.axhline(0, ls='--', lw=.9, color=GREY)


def export(fig, path, crop=None):
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(path.with_suffix('.'+ext), dpi=400, bbox_inches=crop, facecolor='white')


def draw(data):
    fonts()
    _, effects, order, dev = data
    lookup = {(r['cohort'], r['steps'], r['contrast']): r for r in effects
              if r['sample'] == 'all' and r['protocol'] == 'B'}

    def series(rhs, lhs='R_gate', cohort='F'):
        return [lookup[cohort, step, f'{lhs} - {rhs}'] for step in STEPS]

    groups = [series('no_history', 'F_gate'), series('F_gate')]
    orders_f = sorted((r for r in order if r['cohort'] == 'F' and r['steps'] == 1000),
                      key=lambda r: r['pair'])
    specs = {
        2: [series('H0'), series('no_history')],
        6: [series('F_gate', cohort='E'), groups[1]],
        10: [series('R_all'), series('R_random')],
    }
    folder = OUT/'figures'
    panels = OUT/'panels'
    for directory in (folder, panels):
        directory.mkdir(parents=True, exist_ok=True)
    old = ['framework', 'training', 'quality', 'history', 'primary', 'rollback', 'orders', 'maps']
    captions = ['# RSI实验结果图集', '']
    with PdfPages(OUT/'figures.pdf', metadata={'Title': 'RSI实验结果图集'}) as book:
        for n, (slug, title, labels) in TITLES.items():
            stem = f'Fig{n:02}_{slug}'
            caption = f'图{n} {title}'
            captions.extend(['## '+caption, ''])
            count = len(labels) or 1
            height = {5: 4.29, 7: 3.46,
                      8: 4.52, 9: 3.35}.get(n, 3.03)
            bottom = .38 if labels else 0
            h = height + bottom
            fig = plt.figure(figsize=(10, h))
            mpl.rcParams['font.size'] = {5: 12, 7: 12, 8: 11, 9: 11.5}.get(n, 10)
            for i in range(count):
                def panel(x, y, w, size):
                    return fig.add_axes([(i+x)/count, (bottom+y*height)/h, w/count, size*height/h])

                if n in specs:
                    intervals(panel, specs[n][i], n)
                elif n == 5:
                    feedback(panel, [series('H0', 'no_history'), *groups])
                elif n == 7:
                    maps(panel, groups[1])
                elif n == 8:
                    orders(panel, orders_f, i == 1)
                elif n == 9:
                    training(panel, sorted((r for r in dev if r['steps'] == STEPS[i]),
                                           key=lambda r: r['rounds']))
                if labels:
                    letter = 'abc'[i]
                    name = f'({letter}) {labels[i]}'
                    fig.text((i+.5)/count, .16/h, name, ha='center', va='center', fontsize=12)
                    captions.extend([name, ''])
            export(fig, folder/stem)
            for i in range(len(labels)):
                crop = Bbox.from_bounds(i*10/count, bottom, 10/count, height)
                export(fig, panels/f"Fig{n:02}{'abc'[i]}_{slug}", crop)
            fig.set_figheight(h+.53)
            for ax in fig.axes:
                x, y, w, size = ax.get_position().bounds
                ax.set_position([x, (y*h+.53)/(h+.53), w, size*h/(h+.53)])
            for label in fig.texts:
                label.set_y(.69/(h+.53))
            fig.text(.5, .23/(h+.53), caption, ha='center', va='center', fontsize=14)
            book.savefig(fig, dpi=400)
            plt.close(fig)
    retired = list(enumerate(old, 1)) + [(1, 'workflow'), (3, 'rank'), (4, 'insertion')]
    for i, slug in retired:
        for ext in ('png', 'svg', 'pdf'):
            previous = folder/f'Fig{i:02}_{slug}.{ext}'
            archive = OUT/'legacy_figures'/previous.name
            if previous.exists():
                version = 1
                while archive.exists():
                    archive = archive.with_name(f'{previous.stem}_{version}.{ext}')
                    version += 1
                archive.parent.mkdir(exist_ok=True)
                previous.rename(archive)
    captions.extend(['图2、图6和图10的短线表示均值，色带表示95%置信区间。',
                     '图5的误差线和图9的阴影表示95%置信区间。缩短率差的单位为百分点。'])
    (OUT/'captions.md').write_text('\n'.join(captions)+'\n', encoding='utf8')
