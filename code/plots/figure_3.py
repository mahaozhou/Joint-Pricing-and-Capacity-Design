"""Figure 3. Changes in daily participation when the virtual fee falls from 60 to 55."""
from _common import deep, ink, paths, plt, read, save


def draw(data, out):
    cases = read(data, 'extra').set_index('case')
    fig, axes = plt.subplots(1, 2, figsize=(7.45, 2.32))
    fig.subplots_adjust(left=.20, right=.985, wspace=.20, bottom=.24, top=.85)
    titles = [r'(a) Case A     $\delta_E>\delta_2$', r'(b) Case B     $\delta_E<\delta_2$']
    for i, (ax, tag, title) in enumerate(zip(axes, 'AB', titles)):
        metrics = ['S', 'xE', 'X']
        diff = cases.loc[f'price-{tag}-55', metrics] - cases.loc[f'price-{tag}-60', metrics]
        ax.axvline(0, color=ink, lw=.65)
        for y, value, color, hatch in zip([2, 1, 0], diff, [deep, '#e1e8ec', '#b4c1ca'], ['', '///', '']):
            ax.barh(y, value, height=.51, facecolor=color, edgecolor=deep, hatch=hatch, lw=.8)
            ax.text(value + (.35 if value > 0 else -.35), y, f'{value:+.2f}'.replace('-', '−'),
                    ha='left' if value > 0 else 'right', va='center', fontsize=10.5)
        labels = ['All patients', 'Mandatory in-person', 'Strategic'] if not i else []
        ax.set(yticks=[0, 1, 2], yticklabels=labels, xticks=[-8, -4, 0, 4, 8],
               xlim=(-10.5, 10.5), ylim=(-.55, 2.55), title=title, xlabel='Change in entrants per day')
        ax.tick_params(labelsize=10.5)
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0)
    save(fig, out, 'participation')


if __name__ == '__main__':
    draw(*paths(__doc__))
