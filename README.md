# Joint Pricing and Clinician Allocation in Integrated Outpatient Systems with Recurrent Care Pathways

**Authors:** Haozhou Ma, Ran Liu, and Yu Shi

This repository contains the code and computational materials used to reproduce the numerical results of the paper submitted to *IISE Transactions*.

## Repository structure

- `code/`: Equilibrium analysis, optimization, simulation, and figure-generation code.
- `results/`: Model parameters, computational results, and optimality certificates.
- `exhibits/`: Numerical data for the tables and figures.
- `figures/`: Figures reported in the paper and supplemental material.
- `workflow.csv`: Data files, code files, and expected outputs for reproducing the results.

## Software requirements

The computational experiments were conducted using Python 3.11 and C++17 on Windows 11. The required Python packages are listed in `requirements.txt` (exact tested versions are in `requirements-tested.txt`).

## Reproducing the results

Install the required packages:

```sh
python -m pip install -r requirements.txt
```

Run the following commands from the repository root:

| Task | Command |
| --- | --- |
| Check archive integrity | `python verify_archive.py` |
| Reproduce tables and figures | `python code/reproduce.py --mode exhibits --output-dir rebuilt` |
| Verify optimization certificates | `python code/reproduce.py --mode verify --workers 4 --output-dir verification` |
| Rerun optimization experiments | `python code/reproduce.py --mode solve --workers 4 --output-dir search` |
| Rerun simulation experiments | `python code/reproduce.py --mode simulations --workers 4 --output-dir simulation` |

A C++17 compiler is required to rerun the simulation experiments.

Further information is provided in the [Reproducibility Report](Reproducibility_Report.pdf) and [workflow.csv](workflow.csv). Detailed verification results are available in [results/verification.json](results/verification.json).
