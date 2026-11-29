# riemannian-eeg-mi

Decoding motor imagery from EEG with Riemannian geometry. Each trial is summarised by its spatial
covariance matrix, which lives on the manifold of symmetric positive definite (SPD) matrices, and we
compare methods that treat that geometry differently, all with the same data and protocol:

| Method | Geometry | Code |
|---|---|---|
| CSP + LDA | Euclidean baseline | `notebooks/01_data_baseline.ipynb` |
| MDM, TS+LR (+ session re-centring, filter bank) | Classical Riemannian | `src/riemannian_eeg/classical/` |
| SPDNet (+ Euclidean ablation, session re-centring) | Riemannian neural network | `src/riemannian_eeg/spdnet.py`, `training.py` |

**Data.** BCI Competition IV 2a (`BNCI2014_001` in MOABB): 9 subjects, 4 classes (left hand, right hand,
feet, tongue), 22 EEG channels, two sessions recorded on different days. MOABB downloads it the first
time it is needed (into `data/`, which is not tracked).

**Protocol.** Within subject, across sessions: every method is trained on session 1 and evaluated once on
session 2. Every choice (hyperparameters, number of epochs) is made with session 1 only.

## Installation

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 or later.

```bash
uv sync
```

## Reproducing the results

All results are saved in `results/`. The steps are independent, except the last one, which collects them.

```bash
# 1. Euclidean baseline (CSP + LDA) -> results/csp_lda.csv and its figures
#    Run notebooks/01_data_baseline.ipynb

# 2. Classical Riemannian methods -> results/riemannian_classical.csv
uv run python -m riemannian_eeg.classical.evaluation

# 3. SPDNet: hyperparameter search on session 1 only -> results/tuning/
uv run python scripts/tune_spdnet.py --mode riemann --epochs 400
uv run python scripts/tune_spdnet.py --mode euclid  --epochs 400

# 4. SPDNet with the chosen hyperparameters (5 seeds) -> results/spdnet_*.csv, curves/, *_config.json
uv run python scripts/run_spdnet.py --mode riemann --sizes 16 8 --eps 0.25 --lr-stiefel 0.5 --epochs 400
uv run python scripts/run_spdnet.py --mode euclid  --sizes 16 8 --eps 0.5  --lr-stiefel 0.3 --epochs 400
uv run python scripts/run_spdnet.py --mode riemann --sizes 16 8 --eps 0.25 --lr-stiefel 0.5 --epochs 400 --recenter session --ensemble
uv run python scripts/run_spdnet.py --mode euclid  --sizes 16 8 --eps 0.5  --lr-stiefel 0.3 --epochs 400 --recenter session

# 5. Comparison table, paired tests and figures -> results/comparison_table.{md,tex}, results/figures/
uv run python scripts/make_table.py
```

Each SPDNet run saves its exact configuration and git commit in `results/spdnet_*_config.json`.
The tests of the SPDNet layers (gradients against finite differences, SPD outputs, Stiefel constraint)
need no data:

```bash
uv run pytest
```

## Report

The report is in `report/`, one folder per section, and `report/main.tex` puts them together. Figures and
the comparison table are read directly from `results/`, so re-running `make_table.py` updates the report.

```bash
cd report && latexmk -pdf main.tex
```

| Section | Folder |
|---|---|
| 1. Introduction | `report/introduction/` |
| 2. Mathematical foundations | `report/foundations/` |
| 3. Neural networks on SPD manifolds | `report/spdnet_theory/` |
| 4.1–4.3 Data, protocol and CSP + LDA | `report/data_baseline/` |
| 4.4 Classical Riemannian methods | `report/classical_riemannian/` |
| 4.5 SPDNet, 5. Results | `report/spdnet_results/` |

## Repository structure

```
src/riemannian_eeg/
  data.py          loading and preprocessing (8-30 Hz, 2-6 s window, 22 EEG channels)
  spdnet.py        SPDNet layers (BiMap, ReEig, LogEig), Stiefel optimiser, Riemannian mean
  training.py      SPDNet training protocol (re-centring, choice of epochs, seeds, ensemble)
  classical/       MDM, TS+LR, session re-centring, filter bank and their evaluation
scripts/           tune_spdnet.py, run_spdnet.py, make_table.py
notebooks/         CSP + LDA baseline
tests/             tests of the SPDNet layers
results/           CSV results, configurations, training curves, table and figures
report/            LaTeX report
docs/              working notes in Markdown (drafts of the report)
```
