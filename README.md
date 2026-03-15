# Linearity and Beyond in Double Machine Learning

_Final Project for UCLA STATS 201B, Winter 2026_

This repository studies two related questions in double machine learning (DML):

1. How sensitive PLR-DML is to the choice of nuisance-learning backend across linear and nonlinear nuisance regimes.
2. How a simple basis-expansion extension can move DML beyond the standard linear treatment effect.

The companion paper source and compiled PDF live in [`report/`](./report).

## Repository Structure

The main workflow lives in [`scripts/`](./scripts).

### Part I: Partially Linear Regression

- `data_generation_plinear.py`
  Generates the four partially linear regression datasets and saves them to `data/plinear_data/`.
- `run_plinear_estimators.py`
  Fits the PLR estimators, saves treatment-effect summaries and nuisance predictions to `data/plinear_prediction/`.
- `plot_plinear_nuisance_fits.py`
  Reads the saved PLR prediction artifacts and writes figures to `figures/plinear/`.

### Part II: Nonlinear Treatment Effect Extension

- `data_generation_nlinear.py`
  Generates the fixed nonlinear-treatment dataset and saves it to `data/nlinear_data/`.
- `run_nlinear_estimators.py`
  Runs the nonlinear-treatment extension, saves prediction artifacts and function summaries to `data/nlinear_prediction/`.
- `plot_nlinear_fits.py`
  Reads the saved nonlinear prediction artifacts and writes figures to `figures/nlinear/`.

## Installing Dependencies

This project uses the packages listed in [`requirements.txt`](./requirements.txt).

Create a virtual environment and install them with:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you prefer [`uv`](https://docs.astral.sh/uv/), the superior choice, the same setup can be done with:

```bash
uv venv
uv pip install -r requirements.txt
```

## Reproducing the Results

After installing the dependencies and activating your environment, run the scripts below in sequence.

Run the PLR pipeline:

```bash
python3 scripts/data_generation_plinear.py
python3 scripts/run_plinear_estimators.py
python3 scripts/plot_plinear_nuisance_fits.py
```

Run the nonlinear-extension pipeline:

```bash
python3 scripts/data_generation_nlinear.py
python3 scripts/run_nlinear_estimators.py
python3 scripts/plot_nlinear_fits.py
```

## Output Directories

- `data/plinear_data/`: generated PLR datasets
- `data/plinear_prediction/`: PLR summaries and saved prediction artifacts
- `figures/plinear/`: PLR figures
- `data/nlinear_data/`: generated nonlinear-treatment dataset
- `data/nlinear_prediction/`: nonlinear summaries and saved prediction artifacts
- `figures/nlinear/`: nonlinear-extension figures

## Notes

- The scripts overwrite old pipeline outputs in their target directories before saving new ones.
- XGBoost is configured for GPU-backed histogram trees. If CUDA is unavailable, local behavior may fall back to CPU depending on the environment.
