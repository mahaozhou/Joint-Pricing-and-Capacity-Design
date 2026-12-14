"""Style, input paths and vector PDF export shared by the six numerical figures."""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
import pandas as pd


CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
STAGED = CODE.name == 'work' and (CODE / 'data').is_dir()
DATA = CODE / 'data' if STAGED else ROOT / 'results' / 'data'
OUTPUT = ROOT / 'figs' if STAGED else ROOT / 'rebuilt_figures'

fonts = {f.name for f in fm.fontManager.ttflist}
face = next(f for f in ['Times New Roman', 'Liberation Serif', 'STIXGeneral', 'DejaVu Serif']
            if f in fonts)
ink, deep, mid = '#242424', '#344f63', '#5b7486'
mpl.rcParams.update({
    'font.family': face, 'mathtext.fontset': 'stix', 'font.size': 11.2,
    'pdf.fonttype': 42, 'axes.linewidth': .65, 'axes.edgecolor': ink,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 11.8,
    'axes.titlepad': 6, 'axes.labelsize': 11.5, 'xtick.labelsize': 11.0,
    'ytick.labelsize': 11.0, 'legend.frameon': False, 'legend.fontsize': 11.2,
    'xtick.direction': 'out', 'ytick.direction': 'out', 'xtick.major.size': 3,
    'ytick.major.size': 3, 'xtick.major.width': .65, 'ytick.major.width': .65,
    'text.color': ink, 'xtick.color': ink, 'ytick.color': ink, 'axes.labelcolor': ink,
})


def paths(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--data-dir', type=Path, default=DATA, help='Directory of input CSVs')
    parser.add_argument('--output-dir', type=Path, default=OUTPUT, help='Destination for generated PDFs')
    args = parser.parse_args()
    data, out = args.data_dir.resolve(), args.output_dir.resolve()
    if not data.is_dir():
        parser.error('Missing input directory ' + str(data))
    if not STAGED and any(out.is_relative_to(ROOT / name)
                          for name in ('figures', 'results', 'code', 'exhibits')):
        parser.error('Choose an output directory outside the archived inputs and figures.')
    if not __debug__:
        parser.error('Run without -O to keep the data checks active.')
    out.mkdir(exist_ok=True, parents=True)
    print('Figure typeface:', face)
    return data, out


def read(data, name):
    return pd.read_csv(data / (name + '.csv'))


def bottom(fig, handles, y=0.0):
    fig.legend(handles=handles, ncol=len(handles), loc='lower center', bbox_to_anchor=(.5, y),
               columnspacing=2.2, handlelength=2.5, borderaxespad=0.1, borderpad=0.15)


def save(fig, out, name):
    path = out / (name + '.pdf')
    fig.savefig(path, bbox_inches='tight', pad_inches=.02)
    plt.close(fig)
    print('Wrote', path.name)
