"""Figure 4. Nonparticipation penalties and patient entry at (0.40, 0.35)."""
from _common import bottom, deep, mid, paths, plt, read, save


def draw(data, out):
    df = read(data, 'r').query('lam==572 & d1==.4 & d2==.35')
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.78))
    fig.subplots_adjust(left=.095, right=.985, wspace=.22, top=.87, bottom=.265)
    panels = [('X', '(a) All patients', [410, 420, 430, 440]),
              ('xE', '(b) Mandatory in-person patients', [5, 10, 15, 20, 25, 30])]
    segments = {'F1': ([0, 4, 8, 12, 13.77], [13.78, 16, 20, 24, 28, 32, 36, 40]),
                'F2': (range(0, 41, 4),)}
    for ax, (metric, title, ticks) in zip(axes, panels):
        ax.set(title=title, xticks=range(0, 41, 8), yticks=ticks, xlim=(-1, 41),
               ylim=(ticks[0]-2, ticks[-1]+2), xlabel=r'Nonparticipation penalty $r$')
        ax.tick_params(labelsize=10.5)
        ax.axvline(13.775, color='#777777', ls=':', lw=.85)
        for regime, color, marker, style in [('F1', deep, 'o', '-'), ('F2', mid, 's', '--')]:
            series = df[df.regime == regime].sort_values('r')
            for i, levels in enumerate(segments[regime]):
                segment = series[series.r.isin(levels)]
                assert len(segment) == len(levels) and segment.kv.nunique() == 1
                ax.plot(segment.r, segment[metric], ls=style, marker=marker, color=color,
                        mfc='white' if regime == 'F2' else color, ms=4, lw=1.15,
                        label=regime if not i else None)
    axes[0].set_ylabel('Entrants per day')
    axes[1].text(15.2, 27, r'F1 ($k_v: 11\to12$)', fontsize=10.5)
    bottom(fig, axes[0].get_legend_handles_labels()[0], y=0.01)
    save(fig, out, 'penalty')


if __name__ == '__main__':
    draw(*paths(__doc__))
