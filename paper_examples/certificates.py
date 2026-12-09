"""Sampled points, interpolation hypotheses and the certificate SDP as a CVXPY problem.

A sampled point is stored by its coefficients. Its position x and gradient g are
written in a basis of vectors with Gram matrix G, and its function value f in a
basis of function values s. A pair (M, v) of a matrix and a vector then stands
for the expression trace(M @ G) + v @ s.
"""

from __future__ import annotations

from itertools import permutations
from typing import TYPE_CHECKING, NamedTuple

import cvxpy as cp
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping


class Point(NamedTuple):
    """Coefficients of a sampled point x, its gradient g and its function value f."""

    x: np.ndarray
    g: np.ndarray
    f: np.ndarray


Hypotheses = dict[str, tuple[np.ndarray, np.ndarray]]
Result = tuple[str, float | None, np.ndarray | None]

GOOD_STATUSES = {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}


def unit(dim: int, index: int) -> np.ndarray:
    """Return a coordinate basis vector."""
    vector = np.zeros(dim)
    vector[index] = 1.0
    return vector


def inner_matrix(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Return the symmetric matrix representing an inner product."""
    return 0.5 * (np.outer(left, right) + np.outer(right, left))


def square_matrix(vector: np.ndarray) -> np.ndarray:
    """Return the matrix representing a squared norm."""
    return np.outer(vector, vector)


def interpolation_pairs(points: Mapping[str, Point]) -> tuple[tuple[str, Point, Point], ...]:
    """Enumerate ordered pairs of distinct points, labeled ``source->target``."""
    return tuple(
        (f"{i}->{j}", source, target) for (i, source), (j, target) in permutations(points.items(), 2)
    )


def interpolation(points: Mapping[str, Point], L: float, mu: float) -> Hypotheses:
    """Return the labeled coefficients of smooth strongly convex interpolation.

    The paper writes each hypothesis as H_ij >= 0, with i the source and j the
    target. The returned coefficients (M, v) satisfy trace(M @ G) + v @ s = -H_ij.
    """
    hypotheses = {}
    for label, source, target in interpolation_pairs(points):
        displacement = source.x - target.x
        grad_delta = source.g - target.g
        matrix = inner_matrix(target.g, displacement) + (0.5 / L) * square_matrix(grad_delta)
        if mu:
            shifted = displacement - grad_delta / L
            matrix = matrix + (mu / (2.0 * (1.0 - mu / L))) * square_matrix(shifted)
        hypotheses[label] = (matrix, target.f - source.f)
    return hypotheses


def combine(hypotheses: Hypotheses, weights: cp.Expression) -> tuple[cp.Expression, cp.Expression]:
    """Return the weighted sums of the hypothesis matrices and of their value vectors."""
    matrices, vectors = zip(*hypotheses.values(), strict=True)
    matrix: cp.Expression = cp.Constant(np.zeros(matrices[0].shape))
    vector: cp.Expression = cp.Constant(np.zeros(vectors[0].shape))
    for i, (m, v) in enumerate(hypotheses.values()):
        matrix = matrix + weights[i] * m
        vector = vector + weights[i] * v
    return matrix, vector


def certificate_problem(
    hypotheses: Hypotheses,
    initialization: tuple[np.ndarray | float, np.ndarray | float],
    performance: tuple[np.ndarray | float, np.ndarray | float],
) -> tuple[cp.Variable, cp.Variable, list[cp.Constraint]]:
    """Return the bound rho, the hypothesis multipliers and the constraints of the certificate SDP.

    ``initialization`` and ``performance`` are the coefficients (M, v) of the
    initialization and performance measures, with 0.0 for an absent part. The
    constraints state that

        rho * initialization - performance = sum_h lambda_h * H_h + trace(S @ G)

    with S positive semidefinite, which certifies performance <= rho * initialization.
    """
    rho = cp.Variable()
    multipliers = cp.Variable(len(hypotheses), nonneg=True)
    matrix, vector = combine(hypotheses, multipliers)
    slack = cp.Variable(matrix.shape, symmetric=True)
    constraints = [
        slack >> 0,
        rho * initialization[0] - performance[0] - slack + matrix == 0,
        rho * initialization[1] - performance[1] + vector == 0,
    ]
    return rho, multipliers, constraints


def solve(problem: cp.Problem, rho: cp.Variable, multipliers: cp.Variable) -> Result:
    """Solve with MOSEK and return the status, the bound and the multipliers.

    Multiplier values below 1e-12 are set to zero.
    """
    problem.solve(solver="MOSEK")
    if problem.status not in GOOD_STATUSES or rho.value is None or multipliers.value is None:
        return str(problem.status), None, None
    values = np.array(multipliers.value, dtype=float).reshape(-1)
    values[values < 1e-12] = 0.0
    return str(problem.status), float(rho.value), values
