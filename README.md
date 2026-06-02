# Finding Simple Proofs for First-Order Optimization

Code and notebooks for the numerical examples in "Finding Simple Proofs for
First-Order Optimization."

- `gradient_descent.ipynb`: one-step gradient descent. Compares raw
  certificate weights with exhaustively sparsified ones and recovers the
  fitted interpolation curvatures. Writes
  `figures/gd_functional_residual_combined.*` and
  `figures/gd_fitted_curvature_scan.*`.
- `fast_gradient_method.ipynb`: smooth-convex FGM sparsification. Generates
  the multiplier activity tables and the active-inequality cardinality
  comparison. Writes to `generated/` and `figures/fgm_cardinality_combined.*`.
- `paper_examples/`: shared SDP constructions and plotting helpers.

## Setup

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The notebooks solve the SDPs with CVXPY and MOSEK, so a MOSEK license is
needed.

## Reproducing the figures and tables

Run the notebooks in Jupyter, or from the command line:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute gradient_descent.ipynb --inplace
.venv/bin/jupyter nbconvert --to notebook --execute fast_gradient_method.ipynb --inplace
```

Figures end up in `figures/`, tables and cached solver data in `generated/`.
