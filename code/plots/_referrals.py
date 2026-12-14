"""Common referral slices and line segments used in Figures 2 and D.1."""
import numpy as np
from _common import deep, mid


STYLES = {
    'F0': ('#555555', '^', ':', 4.5),
    'F1': (deep, 'o', '-', 3.5),
    'F2': (mid, 's', '--', 5.8),
}
SLICES = [
    ('d2', 'd1', .15, r'In-person to virtual, $\delta_2$'),
    ('d1', 'd2', .10, r'Virtual to in-person, $\delta_1$'),
]


def draw_series(ax, grid, season, column, regimes, metric, handles):
    varying, fixed, value, _ = SLICES[column]
    group = grid[(grid.season == season) & (grid[fixed] == value)]
    for regime in regimes:
        color, marker, style, size = STYLES[regime]
        series = group[group.regime == regime].sort_values(varying)
        assert len(series) == 11 and series[varying].nunique() == 11
        # Connect consecutive points only while the selected allocation is unchanged.
        for _, chunk in series.groupby(series.kv.diff().ne(0).cumsum()):
            handles[regime] = ax.plot(
                chunk[varying], chunk[metric], marker=marker, ls=style, lw=1.08,
                c=color, ms=size, mew=.85, mfc=color if regime == 'F1' else 'white',
                label=regime,
            )[0]


def label_panel(ax, i, j, label):
    title = ('(' + 'abcd'[2*i+j] + ') ' + label + r', $\delta_' + str(j+1)
             + '=' + ['0.15', '0.10'][j] + '$')
    ax.set_title(title, fontsize=11.6)
    ax.set(xlim=(-.015, .515), xticks=np.arange(6)/10)
    if i:
        ax.set_xlabel(SLICES[j][3], labelpad=2)
