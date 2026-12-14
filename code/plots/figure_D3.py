"""Figure D.3. F2 versus F1 on the two referral grids."""
import numpy as np
from _common import face, ink, mpl, paths, plt, read, save
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea, VPacker
from matplotlib.patches import Rectangle


PALETTE = {'up': '#397B9D', 'down': '#BF7852', 'flat': '#F8F8F8', 'open': '#C8CDD1'}
HATCH_TINT = '#EAD0C1'
GRID_COLOR = '#D2D6DA'
SPINE_COLOR = '#3A3A3A'


def swatch(category, w=11.5, h=8.5):
    area = DrawingArea(w, h, 0, 0)
    area.add_artist(Rectangle((0, 0), w, h, facecolor=PALETTE[category], edgecolor='none'))
    if category == 'down':
        area.add_artist(Rectangle((0, 0), w, h, facecolor='none', edgecolor=HATCH_TINT,
                                  hatch='///', linewidth=0.0))
    area.add_artist(Rectangle((0, 0), w, h, facecolor='none', edgecolor='#444444', linewidth=0.55))
    return area


def star_swatch(w=11.5, h=9.5):
    area = DrawingArea(w, h, 0, 0)
    area.add_artist(Rectangle((0, 0), w/2, h, facecolor=PALETTE['up'], edgecolor='none'))
    area.add_artist(Rectangle((w/2, 0), w/2, h, facecolor=PALETTE['down'], edgecolor='none'))
    area.add_artist(Rectangle((w/2, 0), w/2, h, facecolor='none', edgecolor=HATCH_TINT,
                              hatch='///', linewidth=0.0))
    area.add_artist(Rectangle((0, 0), w, h, facecolor='none', edgecolor='#1A1A1A', linewidth=1.05))
    area.add_artist(Line2D([w/2], [h/2], marker='*', ms=7.2, mfc='white',
                           mec='#1A1A1A', mew=0.50, ls='none'))
    return area


def label_grid(fig, axes):
    # Use the panel positions after applying the equal aspect ratio.
    pos00, pos11 = axes[0, 0].get_position(), axes[1, 1].get_position()
    xmid = 0.5 * (pos00.x0 + pos11.x1)
    ymid = 0.5 * (pos11.y0 + pos00.y1)
    fig.text(xmid, pos11.y0-.064, r'Virtual to in-person, $\delta_1$',
             ha='center', va='top', fontsize=10.8, color=ink)
    fig.text(pos00.x0-.080, ymid, r'In-person to virtual, $\delta_2$',
             ha='right', va='center', rotation=90, fontsize=10.8, color=ink)
    props = dict(size=10.2, color=ink, family=face)
    items = [TextArea('F2 vs. F1:', textprops=dict(**props, weight='bold'))]
    for category, label in [('up', 'Increase'), ('down', 'Decrease'),
                             ('flat', 'Within tolerance'), ('open', 'Unresolved')]:
        items.append(HPacker(children=[swatch(category), TextArea(label, textprops=props)],
                             align='center', pad=0, sep=4))
    row1 = HPacker(children=items, align='center', pad=0, sep=10)
    text = 'Higher total participation, lower mandatory in-person participation'
    row2 = HPacker(children=[star_swatch(), TextArea(text, textprops=props)],
                   align='center', pad=0, sep=5)
    legend = VPacker(children=[row1, row2], align='center', pad=0, sep=4.5)
    fig.add_artist(AnnotationBbox(legend, (xmid, .015), xycoords='figure fraction',
                                  box_alignment=(.5, 0.), frameon=False, pad=0))


def draw_panel(ax, sample, metric, i, j):
    # The horizontal axis is delta_1. The vertical axis is delta_2.
    vals = sample.pivot(index='d2', columns='d1', values=metric).values
    assert vals.shape == (11, 11)
    for (y, x), category in np.ndenumerate(vals):
        pos = (x-.5, y-.5)
        ax.add_patch(Rectangle(pos, 1, 1, facecolor=PALETTE[category], edgecolor='none', zorder=1))
        if category == 'down':
            ax.add_patch(Rectangle(pos, 1, 1, facecolor='none', edgecolor=HATCH_TINT,
                                   hatch='///', linewidth=0., zorder=2))
    for k in np.arange(.5, 10, 1):
        ax.axhline(k, color=GRID_COLOR, lw=.45, zorder=3)
        ax.axvline(k, color=GRID_COLOR, lw=.45, zorder=3)
    marked = sample[(sample.total == 'up') & (sample.x_E == 'down')]
    for row in marked.itertuples():
        x, y = round(row.d1*20), round(row.d2*20)
        ax.add_patch(Rectangle((x-.48, y-.48), .96, .96, fill=False, lw=1.35,
                               edgecolor='#1A1A1A', zorder=6))
        ax.plot(x, y, marker='*', ms=8.2, mfc='white', mec='#1A1A1A', mew=.60,
                ls='none', zorder=7)
    ax.set(xlim=(-.5, 10.5), ylim=(-.5, 10.5), aspect='equal')
    ticks = np.arange(0, 11, 2)
    labels = [f'{v/20:.1f}' for v in ticks]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels if i == 1 else [])
    ax.set_yticklabels(labels if j == 0 else [])
    ax.tick_params(axis='x', length=3 if i == 1 else 0, labelsize=10.2, pad=2.5)
    ax.tick_params(axis='y', length=3 if j == 0 else 0, labelsize=10.2, pad=2.5)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(.70)
        spine.set_edgecolor(SPINE_COLOR)
        spine.set_zorder(5)
    if i == 0:
        title = ['Total participation', 'Mandatory in-person participation'][j]
        ax.set_title(title, fontsize=10.8, pad=6.5)
    if j == 1:
        text = ['Stable\nperiod', 'Outbreak\nperiod'][i]
        ax.text(1.045, .5, text, transform=ax.transAxes, ha='left', va='center',
                fontsize=10.5, linespacing=1.12, color=ink)


def draw(data, out):
    grid = read(data, 'matched')
    with mpl.rc_context({'hatch.linewidth': .48}):
        fig = plt.figure(figsize=(5.85, 5.24))
        layout = fig.add_gridspec(2, 2, left=.135, right=.865, bottom=.200, top=.942,
                                  wspace=.065, hspace=.065)
        axes = np.array([[fig.add_subplot(layout[i, j]) for j in range(2)] for i in range(2)])
        for j, metric in enumerate(['total', 'x_E']):
            for i, period in enumerate(['steady', 'surge']):
                draw_panel(axes[i, j], grid[grid.season == period], metric, i, j)
        label_grid(fig, axes)
        save(fig, out, 'map')


if __name__ == '__main__':
    draw(*paths(__doc__))
