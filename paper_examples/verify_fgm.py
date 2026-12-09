"""Check the FGM reference hypothesis set for N <= 20 and its minimality for N <= 4.

The checks are independent of the sparsity heuristics.
With L = 1 and the exact target bound, a one-dimensional Huber function attains
the bound. This forces the multipliers of the hypotheses H(u, x_*) to vanish and
puts z = (1, 2*rho, ..., 2*rho) in the kernel of the slack matrix. The resulting
linear equations cheaply exclude most supports. The remaining supports are
checked for nonnegative multipliers and a positive semidefinite slack matrix.
"""

from __future__ import annotations

import json
import math
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cvxpy as cp
import numpy as np

from . import fgm
from .certificates import interpolation, square_matrix, unit

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from .certificates import Hypotheses

TOLERANCE = 1e-9


def exact_target_system(
    n: int,
) -> tuple[Hypotheses, list[int], NDArray[np.float64], NDArray[np.float64]]:
    """Check that the Huber instance attains the target, then build the linear equations it imposes."""
    points = fgm.build_points(n=n, L=1.0)
    hypotheses = interpolation(points, L=1.0, mu=0.0)
    labels = tuple(hypotheses)
    matrices, vectors = zip(*hypotheses.values(), strict=True)
    q_init, q_const = square_matrix(unit(n + 2, 0)), -unit(n + 1, n)
    rho = fgm.target_bound(n, L=1.0)
    slope = 2 * rho
    witness = np.r_[1.0, np.full(n + 1, slope)]
    locations = np.array([point.x @ witness for point in points.values()])
    values = slope * locations[1:] - slope**2 / 2
    if np.min(locations[1:]) < slope - TOLERANCE or abs(values[-1] - rho) > TOLERANCE:
        msg = "Huber instance does not attain the target."
        raise AssertionError(msg)
    for label, matrix, vector in zip(labels, matrices, vectors, strict=True):
        slack = -witness @ matrix @ witness - vector.ravel() @ values
        if (label.endswith("->xs") and slack <= TOLERANCE) or (
            not label.endswith("->xs") and abs(slack) > TOLERANCE
        ):
            msg = f"Unexpected Huber slack for {label}."
            raise AssertionError(msg)
    indices = [i for i, label in enumerate(labels) if not label.endswith("->xs")]
    system = np.column_stack([np.r_[vectors[i].ravel(), matrices[i] @ witness] for i in indices])
    rhs = np.r_[-q_const.ravel(), -rho * q_init @ witness]
    return hypotheses, indices, system, rhs


def check_reference(n: int) -> dict[str, Any]:
    """Check that the reference hypothesis set certifies the exact target."""
    hypotheses, indices, system, rhs = exact_target_system(n)
    labels = tuple(hypotheses)
    matrices = tuple(matrix for matrix, _ in hypotheses.values())
    q_init = square_matrix(unit(n + 2, 0))
    selected = tuple(labels.index(label) for label in fgm.reference_labels(n))
    columns = [indices.index(i) for i in selected]
    weights, _, rank, _ = np.linalg.lstsq(system[:, columns], rhs, rcond=None)
    rho = fgm.target_bound(n, L=1.0)
    slack = rho * q_init + sum(weight * matrices[i] for weight, i in zip(weights, selected, strict=True))
    error = float(np.max(np.abs(system[:, columns] @ weights - rhs)))
    eigenvalue = float(np.linalg.eigvalsh(slack).min())
    if rank != len(selected) or error > TOLERANCE or min(weights) < -TOLERANCE or eigenvalue < -TOLERANCE:
        msg = f"Reference set verification failed at N={n}."
        raise AssertionError(msg)
    return {
        "n": n,
        "rho": rho,
        "active_multipliers": len(selected),
        "labels": [labels[i] for i in selected],
        "multipliers": weights.tolist(),
        "max_linear_residual": error,
        "minimum_slack_eigenvalue": eigenvalue,
    }


def check_underdetermined_support(n: int, hypotheses: Hypotheses, selected: list[int], rho: float) -> str:
    """Check all weights on a support whose linear system is singular."""
    matrices, vectors = zip(*hypotheses.values(), strict=True)
    q_init, q_const = square_matrix(unit(n + 2, 0)), -unit(n + 1, n)
    weights = cp.Variable(len(selected), nonneg=True)
    slack = cp.Constant(rho * q_init) + sum(weights[j] * matrices[i] for j, i in enumerate(selected))
    balance = cp.Constant(q_const) + sum(weights[j] * vectors[i] for j, i in enumerate(selected))
    problem = cp.Problem(cp.Minimize(0), [slack >> 0, balance == 0])
    problem.solve(solver="MOSEK", mosek_params=fgm.TIGHT_MOSEK_PARAMS)
    if problem.status != cp.INFEASIBLE:
        msg = f"A singular support was not ruled out: {problem.status}."
        raise AssertionError(msg)
    return str(problem.status)


def verify_minimum(n: int) -> dict[str, Any]:
    """Enumerate every 2N-support, covering all smaller supports by zero padding."""
    hypotheses, indices, system, rhs = exact_target_system(n)
    labels = tuple(hypotheses)
    matrices = tuple(matrix for matrix, _ in hypotheses.values())
    q_init = square_matrix(unit(n + 2, 0))
    rho = fgm.target_bound(n, L=1.0)
    counts = {"inconsistent": 0, "negative_weights": 0, "indefinite_slack": 0, "singular": 0}
    singular_supports = []
    for subset in combinations(range(len(indices)), 2 * n):
        columns = list(subset)
        weights, _, rank, _ = np.linalg.lstsq(system[:, columns], rhs, rcond=None)
        if np.max(np.abs(system[:, columns] @ weights - rhs)) > TOLERANCE:
            counts["inconsistent"] += 1
            continue
        selected = [indices[i] for i in columns]
        if rank < len(columns):
            status = check_underdetermined_support(n, hypotheses, selected, rho)
            singular_supports.append({"labels": [labels[i] for i in selected], "status": status})
            counts["singular"] += 1
            continue
        if min(weights) < -TOLERANCE:
            counts["negative_weights"] += 1
            continue
        slack = rho * q_init + sum(weight * matrices[i] for weight, i in zip(weights, selected, strict=True))
        if np.linalg.eigvalsh(slack).min() >= -TOLERANCE:
            msg = f"Found a potentially feasible support with at most {2 * n} terms."
            raise AssertionError(msg)
        counts["indefinite_slack"] += 1
    reference = check_reference(n)
    return {
        "n": n,
        "rho": rho,
        "minimum_cardinality": reference["active_multipliers"],
        "supports_enumerated": math.comb(len(indices), 2 * n),
        "rejection_counts": counts,
        "singular_supports": singular_supports,
    }


def main() -> None:
    """Run the checks and save them to generated/fgm_minimum_verification.json."""
    result = {
        "minimum_verification": {str(n): verify_minimum(n) for n in range(1, 5)},
        "reference_set": {str(n): check_reference(n) for n in range(1, 21)},
    }
    output = Path(__file__).resolve().parent.parent / "generated" / "fgm_minimum_verification.json"
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
