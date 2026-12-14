"""Figure D.1. Staffing by referral probability, period and fee regime."""
from _common import bottom, paths, plt, read, save
from _referrals import draw_series, label_panel


def draw(data, out):
    grid = read(data, 'grid_refined')
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 4.65))
    fig.subplots_adjust(left=.10, right=.985, wspace=.22, hspace=.48, bottom=.17, top=.93)
    handles = {}
    for j in range(2):
        for i, season in enumerate(['steady', 'surge']):
            ax = axes[i, j]
            draw_series(ax, grid, season, j, ['F2', 'F0', 'F1'], 'kv', handles)
            label_panel(ax, i, j, ['Stable period', 'Outbreak period'][i])
            if not j:
                ax.set_ylabel('Virtual clinicians')
            ax.set(ylim=(0, 18), yticks=[0, 4, 8, 12, 16])
    bottom(fig, [handles[r] for r in sorted(handles)], y=0.005)
    save(fig, out, 'staffing')


if __name__ == '__main__':
    draw(*paths(__doc__))
