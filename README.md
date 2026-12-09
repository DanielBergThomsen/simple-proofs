# Finding Simple Proofs for First-Order Optimization

Code and notebooks for the numerical examples in "Finding Simple Proofs for
First-Order Optimization."

- `gradient_descent.ipynb`: one-step gradient descent. Compares
  hypothesis multipliers before and after exhaustive sparsification and
  identifies fitted smoothness and strong convexity constants. Writes
  `figures/gd_functional_residual_combined.*` and
  `figures/gd_fitted_curvature_scan.*`.
- `fast_gradient_method.ipynb`: certificate sparsification for the fast gradient method on
  smooth convex functions. Generates the active hypothesis tables and the hypothesis
  complexity comparison. Writes to `generated/` and `figures/fgm_cardinality_combined.*`.
- `hypothesis_expansion.ipynb`: effect of expanding the hypothesis set.
  Exhaustively compares the minimum hypothesis complexity of the $N$-step
  gradient descent certificate ($N = 1, 2, 3$, tight performance bound) over the
  interpolation inequalities alone and expanded with the cocoercivity
  inequalities.
- `paper_examples/`: method definitions, shared interpolation and certificate
  routines, sparsification heuristics, and plotting helpers.

## Setup

From the repository root, install the locked environment with uv:

```bash
uv sync --locked
```

Dependencies are declared in `pyproject.toml`, with resolved versions in
`uv.lock`. The project defaults to Python 3.13. The commands below use
`uv run` to select the project environment automatically.

The notebooks solve the SDPs with CVXPY and MOSEK, so a MOSEK license is
needed to recompute the numerical results. Redrawing the figures from the
saved results does not invoke a solver. The figures use LaTeX for their
text and require a working LaTeX installation, including `dvipng` and the
Times fonts.

## Reproducing the figures and tables

To redraw the three paper figures from the checked-in data:

```bash
uv run python -m paper_examples.figures
```

The figures use saved numerical results from `generated/`. The fitted-constant
plot also includes analytical curves.

The notebooks include saved outputs for browsing. To regenerate the numerical
results, tables, and figures from scratch, first rerun the FGM minimum
verification, then execute the notebooks:

```bash
uv run python -m paper_examples.verify_fgm
uv run jupyter nbconvert --to notebook --execute gradient_descent.ipynb --inplace --ExecutePreprocessor.timeout=-1
uv run jupyter nbconvert --to notebook --execute fast_gradient_method.ipynb --inplace --ExecutePreprocessor.timeout=-1
uv run jupyter nbconvert --to notebook --execute hypothesis_expansion.ipynb --inplace --ExecutePreprocessor.timeout=-1
```

The notebook commands update the saved outputs in place and disable the
per-cell timeout to allow the exhaustive searches to finish. The
hypothesis-expansion notebook can take over an hour.

Figures end up in `figures/`, tables and saved numerical results in `generated/`.
See the paper for the experimental setup.

To run the configured code checks:

```bash
uv run ruff check .
uv run ruff format --check .
uv run basedpyright
```
