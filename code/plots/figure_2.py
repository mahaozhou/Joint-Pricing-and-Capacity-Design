"""Figure 2. Stable-period referral probabilities, staffing and virtual entry."""
from _common import bottom, paths, plt, read, save
from _referrals import draw_series, label_panel


def thresholds(ax, row, col):
    # See Section 6.3 and Supplement D.2 for the aggregate capacity bound.
    line = dict(color='#777777', ls=':', lw=.85, zorder=1)
    note = dict(va='center', fontsize=11.0, color='#444444')
    if col == 0:
        for x in (0.15, 4663/18020):
            ax.axvline(x, **line)
        if row == 0:
            ax.text(0.136, 8.5, r'$t_v=t_f$', ha='right', **note)
            ax.text(4663/18020 + 0.012, 8.5, 'Aggregate\ncapacity bound',
                    ha='left', linespacing=1.08, **note)
    else:
        ax.axvline(23/80, **line)
        if row == 0:
            ax.text(23/80 + 0.012, 15.3, r'$\pi_v=\pi_f$ (F2)', ha='left', **note)


def draw(data, out):
    grid = read(data, 'grid_refined')
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 4.28))
    fig.subplots_adjust(left=.10, right=.985, wspace=.22, hspace=.48, bottom=.17, top=.93)
    handles = {}
    for j in range(2):
        for i, label in enumerate(['Virtual clinicians', 'Virtual entrants per day']):
            ax = axes[i, j]
            thresholds(ax, i, j)
            draw_series(ax, grid, 'steady', j, ['F2', 'F1'], ['kv', 'xv'][i], handles)
            label_panel(ax, i, j, label)
            if i:
                ax.set(ylim=(-27, 620), yticks=[0, 150, 300, 450, 600])
            else:
                ax.set(ylim=(0, 18), yticks=[0, 4, 8, 12, 16])
    bottom(fig, [handles[r] for r in sorted(handles)], y=0.005)
    save(fig, out, 'referrals')


if __name__ == '__main__':
    draw(*paths(__doc__))
