"""Sampled points, analytical expressions and the candidate-lemma SDP for one step of gradient descent."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cvxpy as cp
import numpy as np

from .certificates import (
    GOOD_STATUSES,
    Point,
    inner_matrix,
    interpolation,
    interpolation_pairs,
    square_matrix,
    unit,
)

if TYPE_CHECKING:
    from collections.abc import Mapping


def closed_form_rate(gamma: float, L: float, mu: float) -> float:
    """Return the sharp one-step function-value contraction."""
    return max((1.0 - gamma * mu) ** 2, (1.0 - gamma * L) ** 2)


def closed_form_multipliers(gamma: float, L: float, mu: float) -> dict[str, float]:
    """Return the multipliers of the analytical three-hypothesis certificate, by hypothesis label."""
    if gamma <= 2.0 / (L + mu):
        return {
            "xs->x0": gamma * mu * (1.0 - gamma * mu),
            "xs->x1": gamma * mu,
            "x0->x1": 1.0 - gamma * mu,
        }
    return {
        "xs->x0": (2.0 - gamma * L) * (gamma * L - 1.0),
        "xs->x1": 2.0 - gamma * L,
        "x0->x1": gamma * L - 1.0,
    }


def closed_form_fitted_constants(gamma: float, L: float, mu: float) -> tuple[float, float]:
    """Return the analytical expressions of the fitted constants (L_gamma, mu_gamma)."""
    if gamma <= 2.0 / (L + mu):
        return 2.0 / gamma - mu, mu
    return L, 2.0 / gamma - L


def build_points(gamma: float) -> dict[str, Point]:
    """Return the sampled points in the Gram basis ``(x0-xs, g0, g1)`` and value basis ``(f0-fs, f1-fs)``."""
    zero_x = np.zeros(3)
    zero_f = np.zeros(2)
    x0_minus_xs = unit(3, 0)
    g0 = unit(3, 1)
    g1 = unit(3, 2)

    return {
        "xs": Point(zero_x, zero_x, zero_f),
        "x0": Point(x0_minus_xs, g0, np.array([1.0, 0.0])),
        "x1": Point(x0_minus_xs - gamma * g0, g1, np.array([0.0, 1.0])),
    }


def _pair_quadratic_parts(
    source: Point, target: Point
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the coefficient matrices of the four quadratic terms of a two-point inequality.

    With i the source and j the target, these represent <g_j, x_i - x_j>,
    ||x_i - x_j||^2, <x_i - x_j, g_i - g_j> and ||g_i - g_j||^2.
    """
    displacement = source.x - target.x
    grad_delta = source.g - target.g
    return (
        inner_matrix(target.g, displacement),
        square_matrix(displacement),
        inner_matrix(displacement, grad_delta),
        square_matrix(grad_delta),
    )


def fit_curvature_constants(
    gamma: float,
    L: float,
    mu: float,
    multipliers: Mapping[str, float],
) -> dict[str, float]:
    """Fit one candidate lemma per hypothesis in ``multipliers``, with quadratic coefficients shared.

    The hypothesis multipliers are held fixed and must certify the sharp bound
    to absolute tolerance 1e-8 in the function values. Each candidate must follow
    from its interpolation hypothesis, and the SDP minimizes the trace of the
    weighted sum of the candidates. Returns the fitted constants L and mu, the
    function-value residual, and the largest entrywise difference between the
    candidate matrices and the interpolation matrices for the fitted constants.
    """
    points = build_points(gamma)
    hypotheses = interpolation(points, L=L, mu=mu)
    pairs = {label: (source, target) for label, source, target in interpolation_pairs(points)}

    rate = closed_form_rate(gamma, L=L, mu=mu)
    value_balance = rate * (points["x0"].f - points["xs"].f) - (points["x1"].f - points["xs"].f)
    for label, weight in multipliers.items():
        value_balance = value_balance + weight * hypotheses[label][1]
    value_residual = float(np.max(np.abs(value_balance)))
    if value_residual > 1e-8:
        msg = f"The fixed multipliers leave a function-value residual of {value_residual:.3e}."
        raise ValueError(msg)

    coeff_xx = cp.Variable()
    coeff_xg = cp.Variable()
    coeff_gg = cp.Variable()
    constraints: list[cp.Constraint] = [coeff_xx >= 0.0, coeff_xg <= 0.0, coeff_gg >= 0.0]
    aggregate = cp.Constant(np.zeros((3, 3)))
    candidates = {}
    for label, weight in multipliers.items():
        base, xx, xg, gg = _pair_quadratic_parts(*pairs[label])
        candidate = base + coeff_xx * xx + coeff_xg * xg + coeff_gg * gg
        constraints.append(hypotheses[label][0] - candidate >> 0.0)
        aggregate = aggregate + weight * candidate
        candidates[label] = candidate
    constraints.append(aggregate >> 0.0)
    problem = cp.Problem(cp.Minimize(cp.trace(aggregate)), constraints)
    problem.solve(solver="MOSEK")
    if problem.status not in GOOD_STATUSES:
        msg = f"Candidate-lemma SDP failed with status {problem.status}."
        raise RuntimeError(msg)

    xg_value, gg_value = np.array([coeff_xg.value, coeff_gg.value], dtype=float).tolist()
    mu_hat = -xg_value / (2.0 * gg_value)
    # At zero strong convexity the solver can slightly violate coeff_xg <= 0.
    if -1e-9 * L <= mu_hat < 0.0:
        mu_hat = 0.0
    L_hat = mu_hat + 1.0 / (2.0 * gg_value)
    fitted = interpolation(points, L=L_hat, mu=mu_hat)
    matrix_fit_error = max(
        float(np.max(np.abs(np.asarray(candidate.value, dtype=float) - fitted[label][0])))
        for label, candidate in candidates.items()
    )
    return {"L": L_hat, "mu": mu_hat, "value_residual": value_residual, "matrix_fit_error": matrix_fit_error}
