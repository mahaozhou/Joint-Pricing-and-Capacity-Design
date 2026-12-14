# Joint Pricing and Clinician Allocation in Integrated Outpatient Care with Recurrent Care Pathways

This archive covers Sections 3–6 and Supplemental Material A–F. **workflow.csv** maps 25 tasks to their data files, code, expected outputs and run times. Paths start at the archive root. A vertical bar separates files in each cell. Figure 1 is a conceptual diagram outside the numerical workflow.

## Quick start

Extract the archive to a short local path. Run the commands below from the directory containing this README. Use Python 3.11 or 3.12 with assertions enabled. Windows users can replace python with py.

~~~sh
python verify_archive.py
python -m pip install -r requirements.txt
python -B code/reproduce.py --mode exhibits --output-dir rebuilt
python verify_archive.py --rebuilt rebuilt
~~~

The first command uses the standard library to check file hashes, workflow paths and data coverage. Use **requirements.txt** for general installation, or **requirements-tested.txt** under Python 3.11.4 to match the exact tested package versions. The exhibit run uses the supplied optimization certificates and simulation samples. It writes 16 table datasets, six figure datasets and six vector PDFs under **rebuilt/exhibits/** and **rebuilt/figures/**. The final command compares 22 regenerated CSVs to the archive with an absolute numerical tolerance of 1e-9 and checks the six PDF headers. Each new run needs an empty output directory.

## Generate individual figures

Each figure has its own executable script. The scripts read **results/data/** directly and write to **rebuilt_figures/** by default. The commands below run independently of the main optimization and simulation workflow.

| Figure | Command | CSV input in results/data/ | PDF |
|---|---|---|---|
| 2 | python -B code/plots/figure_2.py | grid_refined.csv | referrals.pdf |
| 3 | python -B code/plots/figure_3.py | extra.csv | participation.pdf |
| 4 | python -B code/plots/figure_4.py | r.csv | penalty.pdf |
| D.1 | python -B code/plots/figure_D1.py | grid_refined.csv | staffing.pdf |
| D.2 | python -B code/plots/figure_D2.py | local.csv, fine.csv | switch.pdf |
| D.3 | python -B code/plots/figure_D3.py | matched.csv | map.pdf |

Run **python -B code/plot.py** to generate all six PDFs together. The batch and individual scripts accept the same two optional directory arguments. For example, after the exhibit run, this command draws Figure D.3 from the regenerated data.

~~~sh
python -B code/plots/figure_D3.py --data-dir rebuilt/work/data --output-dir custom_figures
~~~

The scripts share typography and export settings in **code/plots/_common.py**. Figures 2 and D.1 also share the line segmentation functions in **code/plots/_referrals.py**. Each script contains the drawing logic for its figure. The figure data in **exhibits/plot_data/** are compact extracts for inspection. The plotting scripts use the source CSVs named above.

## Additional runs

| Task | Command |
|---|---|
| Replay all rational certificates and rebuild the exhibits | python -B code/reproduce.py --mode verify --workers 4 --output-dir verification |
| Compile both simulators and test one replication per simulator plus one certificate | python -B code/reproduce.py --mode smoke --output-dir smoke |
| Rerun both simulation designs | python -B code/reproduce.py --mode simulations --workers 4 --output-dir simulation |
| Rerun the optimization from model parameters | python -B code/reproduce.py --mode solve --workers 4 --output-dir search |
| Continue an interrupted search | python -B code/reproduce.py --mode resume --workers 4 --output-dir search |

The wrapper stages source and inputs under the chosen output directory. Its execution log and timings are in **execution.log** and **run.json**. Intermediate datasets are in **work/data/**. The solve and verify modes use archived simulation samples. Per-case solver time limits are disabled (`seconds=None`, retaining a 300,000-node safeguard per case) in **code/batch.py** and **code/run.py** so `--mode solve` completes in a single pass from model parameters without initial search trees, while `--mode resume` remains available if a run is interrupted externally.

The simulations and smoke test require a C++17 compiler (`g++`, or Visual Studio `cl.exe` on Windows, selected automatically by **code/cpp_compile.py**). The paired experiment uses the requested worker count. The prescribed-flow simulation uses three threads. Seeded draws can vary across standard libraries. The equilibrium solver uses Python, SciPy and rational arithmetic. No commercial solver, TeX installation, confidential hospital records or network access are needed after installation.

## Data and interpretation

- **results/** holds the scenario definitions and computational results. Periods are labeled steady and surge. Strategic demand is 572 or 878 and reference mandatory in-person demand is 30. There are 18 clinicians, each with capacity for 54 visits in an eight-hour service day. The benefit is 150 and travel cost is 20. The six transition probabilities are scenario inputs. Times ending in _min are in minutes. Blank averages indicate that the corresponding group has no observations.
- **results/data/solver_status.csv** lists 1,399 primary search records, including repeated specifications at different tolerances, and **results/data/diagnostics.csv** holds 30 additional comparisons. Use the certificate path column relative to **results/** to locate a record. **results/data/staff_bounds.csv** records bounds on the raw solver objective by allocation. **results/certificates/** contains all 1,399 primary and 30 diagnostic rational optimality certificates and branch trees. A remaining candidate alone does not prove an exact tie.
- R denotes the reference case, P uses (0.40, 0.35), and H is the additional clinical pathway comparison. In Table C.3, S includes strategic patients only. W restores both groups and counts only strategic fee revenue and penalties. P adds the mandatory group's penalty and F counts all fee revenue and penalties. The exported W criterion adds 300 to the raw bounds. The objective column uses the full criterion for the groups present.
- In Table D.1, O removes both return referrals and Z removes only the regular return referral. **results/data/oneway_eval.csv** (generated by **code/oneway_eval.py**) records the two Section D.1 fixed-policy evaluations of $(p_v,p_f)=(60,80)$ under the full recurrent reference network, reusing the archived certified record `ref-steady-F2-two-2-keep` for $k=(2,16)$ and evaluating $k=(1,17)$ via the generic equilibrium and rational VI verifier. These fixed-policy checks are separate from the 1,429 optimization cases. Tables D.2 and D.3 use outward rounding for reported intervals. In Figure D.3, up, down, flat and open denote an increase, a decrease, a difference within tolerance and an unresolved comparison. The stars identify an increase in total participation and a decrease in mandatory in-person participation. The 121 referral pairs per period exclude local refinements. For H = 0, see **results/data/H0.csv** for equilibrium ranges.
- **results/sim/** contains 360 independent prescribed-flow replications across 11 policies and one extended run. **results/queue/** contains 400 paired replications (100 pairs for each of four policies). Table F.1 includes both panels. A denotes mean delays and C denotes observed queues. DE measures cumulative sojourn time for mandatory in-person entrants. The X and J rows report C minus A and their paired confidence intervals in the difference, low and high columns. Seed generation is in **code/engine/simulation/run_des.py** and **code/queue/run.py**.

## Verification environment

The recorded checks used Windows 11 (12th Gen Intel Core i5-12450H, 32 GB RAM), Python 3.11.4, NumPy 1.25.1, SciPy 1.11.1, pandas 2.2.3, Matplotlib 3.7.2, and Visual Studio 2022 Community (MSVC 14.36.32532 `cl.exe`) with four workers. See **results/verification.json** for exact timings and scope. The report's five-column workflow lists shared run times. Do not sum them across rows. In addition to regenerating all exhibits and Section D.1 fixed-policy checks (36.6 s on the final package), running the smoke test (22.5 s), and replaying all 1,399 primary and 30 diagnostic archived certificates through rational arithmetic (665.7 s), we completed independent full reruns in separate output directories without overwriting any archived outputs: all 360 independent prescribed-flow replications and 400 paired replications (`--mode simulations`, 118.3 s), and a single-pass from-zero optimization of all 1,429 cases using the final unified solver without initial search trees or per-case time limits (`--mode solve`, 4,088.3 s / 68.1 min, retaining a 300,000-node guard). In the from-zero verification, all 1,429 fresh optimization certificates passed rational verification with zero gap violations and zero disjoint bound intervals against the archive, all 484 Figure D.3 grid classifications matched identically, and all simulation confidence intervals matched the archived outputs.

The supplied figures use Times New Roman with STIX math (falling back to Liberation Serif when Times New Roman is unavailable). A different font, PDF timestamp or software version may change the PDF bytes. With the same environment and a fixed PDF timestamp, all six individual scripts and the batch command produce byte-identical PDFs.
