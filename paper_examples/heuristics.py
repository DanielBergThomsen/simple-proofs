"""Sparsity heuristics as sequences of weighted solves of the certificate SDP."""

from __future__ import annotations

from collections.abc import Callable

import cvxpy as cp
import numpy as np

from .certificates import GOOD_STATUSES, Result, solve

WeightedSolve = Callable[[np.ndarray], Result]

ACTIVITY_THRESHOLD = 1e-3
STOPPING_THRESHOLD = 1e-7
RHO_TOL = 5e-8
MIN_SCALE = 1e-4
MAX_SCALE = 1e12
LOG_SUM_DELTA = 1e-3
LOG_SUM_ITERS = 11
CAPPED_THETAS = (0.1, 0.2, 0.3, 0.4, 0.5)
CAPPED_ITERS_PER_THETA = 4


def weighted_solver(
    rho: cp.Variable, multipliers: cp.Variable, constraints: list[cp.Constraint], rho_bar: float
) -> WeightedSolve:
    """Build the weighted SDP at the fixed target rho_bar and return a solver that accepts new weights."""
    weights = cp.Parameter(multipliers.shape)
    problem = cp.Problem(cp.Minimize(weights @ multipliers), [*constraints, rho <= rho_bar])

    def solve_weights(values: np.ndarray) -> Result:
        weights.value = values
        return solve(problem, rho, multipliers)

    return solve_weights


def log_sum(
    solve_weights: WeightedSolve,
    scales: np.ndarray,
    iterations: int = LOG_SUM_ITERS,
    delta: float = LOG_SUM_DELTA,
) -> Result:
    """Run log-sum reweighting with multiplier scales M_h.

    The first solve minimizes sum(lambda_h / M_h). Each of the following
    ``iterations`` solves uses the weights 1 / (lambda_h + delta * M_h).
    Log-sum uses M_h = 1.
    """
    result = solve_weights(1.0 / scales)
    for _ in range(iterations):
        multipliers = result[2]
        if multipliers is None:
            return result
        result = solve_weights(1.0 / (multipliers + delta * scales))
    return result


def multiplier_scales(
    solve_weights: WeightedSolve,
    size: int,
    min_scale: float = MIN_SCALE,
    max_scale: float = MAX_SCALE,
) -> np.ndarray:
    """Estimate each scale M_h by maximizing lambda_h over certificates that meet the target.

    The scales are clipped to [min_scale, max_scale], and an unbounded maximum gives max_scale.
    """
    scales = np.zeros(size)
    for i in range(size):
        weights = np.zeros(size)
        weights[i] = -1.0
        status, _, multipliers = solve_weights(weights)
        if status in {cp.UNBOUNDED, cp.UNBOUNDED_INACCURATE}:
            scales[i] = max_scale
        elif multipliers is None:
            msg = f"Failed to compute the scale of hypothesis {i}: {status}"
            raise RuntimeError(msg)
        else:
            scales[i] = min(max_scale, multipliers[i])
    return np.maximum(scales, min_scale)


def capped_l1(
    solve_weights: WeightedSolve,
    scales: np.ndarray,
    rho_bar: float,
    theta_grid: tuple[float, ...] = CAPPED_THETAS,
    max_updates: int = CAPPED_ITERS_PER_THETA,
    stopping_threshold: float = STOPPING_THRESHOLD,
    activity_threshold: float = ACTIVITY_THRESHOLD,
) -> Result:
    """Run capped l1 reweighting for each theta and keep the certificate with the fewest active multipliers.

    Every run starts from the certificate minimizing sum(lambda_h / M_h) and stops
    early when the multipliers above ``stopping_threshold`` repeat. Ties go to the
    smallest theta.
    """
    initial = solve_weights(1.0 / scales)
    initial_multipliers = initial[2]
    if initial_multipliers is None:
        return initial
    best, best_count = initial, float("inf")
    for theta in sorted(theta_grid):
        current, multipliers = initial, initial_multipliers
        last_active: list[int] | None = None
        for _ in range(max_updates):
            weights = np.where(multipliers / scales < theta, 1.0, 0.0) / scales
            current = solve_weights(weights)
            multipliers = current[2]
            if multipliers is None:
                return current
            active = active_indices(multipliers, stopping_threshold)
            if active == last_active:
                break
            last_active = active
        check_result(f"capped l1 (theta={theta:g})", current, rho_bar)
        count = len(active_indices(multipliers, activity_threshold))
        if count < best_count:
            best, best_count = current, count
    return best


def active_indices(multipliers: np.ndarray, threshold: float) -> list[int]:
    """Return the indices of the multipliers above the threshold."""
    return np.flatnonzero(multipliers > threshold).tolist()


def check_result(name: str, result: Result, rho_bar: float) -> tuple[str, float, np.ndarray]:
    """Return the result if the solve succeeded and its bound exceeds rho_bar by at most RHO_TOL.

    Raise a RuntimeError otherwise.
    """
    status, rho, multipliers = result
    if status not in GOOD_STATUSES or rho is None or multipliers is None:
        msg = f"{name} solve failed: {status}"
        raise RuntimeError(msg)
    if rho > rho_bar + RHO_TOL:
        msg = f"{name} returned rho={rho:.12g} above the target {rho_bar:.12g}"
        raise RuntimeError(msg)
    return status, float(rho), np.asarray(multipliers, dtype=float)
