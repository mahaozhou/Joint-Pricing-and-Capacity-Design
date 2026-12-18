"""Figure D.2. Physician allocation, in-person fees and participation under F2."""
import pandas as pd
from _common import bottom, deep, ink, mid, paths, plt, read, save


def draw(data, out):
    points = pd.concat([
        read(data, 'local').query("case.str.startswith('switch')", engine='python'),
        read(data, 'fine').query("case.str.match('narrow-[0-9]')", engine='python'),
    ]).sort_values('d2')
    fig, axes = plt.subplots(1, 3, figsize=(8.25, 2.70))
    fig.subplots_adjust(wspace=.30, left=.055, right=.985, top=.86, bottom=.265)
    titles = ['(a) Virtual physicians', '(b) In-person fee', '(c) Entrants per day']
    for ax, metric, title in zip(axes, ['kv', 'pf', 'X'], titles):
        ax.set_title(title, fontsize=11.8)
        for (n, group), color, marker, style in zip(points.groupby('kv'), [deep, mid, ink],
                                                   ['o', 's', '^'], ['-', '--', ':']):
            ax.plot(group.d2, group[metric], marker=marker, ls=style, lw=1.15, c=color, ms=3.7,
                    mfc=color if n == 4 else 'white', label=rf'$k_v={int(n)}$')
        ax.set(xlabel=r'$\delta_2$', xticks=[.25, .26, .27, .28, .29, .30])
        ax.tick_params(axis='x', labelsize=11.0)
    axes[0].set(yticks=[0, 4, 8, 12, 16], ylim=(0, 16))
    bottom(fig, axes[0].get_legend_handles_labels()[0], y=0.01)
    save(fig, out, 'switch')


if __name__ == '__main__':
    draw(*paths(__doc__))
