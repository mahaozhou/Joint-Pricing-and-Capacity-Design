"""Generate Figures 2, 3, 4, D.1, D.2 and D.3 from the computation tables."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'plots'))
from _common import paths
import figure_2
import figure_3
import figure_4
import figure_D1
import figure_D2
import figure_D3


if __name__ == '__main__':
    data, out = paths(__doc__)
    for figure in (figure_2, figure_3, figure_4, figure_D1, figure_D2, figure_D3):
        figure.draw(data, out)
