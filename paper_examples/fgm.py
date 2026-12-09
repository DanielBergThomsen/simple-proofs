"""Sampled points, target bound, reference hypothesis set and refit for the fast gradient method.

For N iterations, the Gram basis is

    z = (x_0 - x_*, g_0, ..., g_{N-1}, g_N),

and the function-value basis is

    s = (f_0-f_*, ..., f_{N-1}-f_*, f_N-f_*),

where index k < N refers to y_k and index N refers to x_N.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cvxpy as cp
import numpy as np
from cvxpy.error import SolverError

from .certificates import Point, combine, square_matrix, unit
from .heuristics import ACTIVITY_THRESHOLD, active_indices, check_result

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .certificates import Hypotheses, Result

TIGHT_MOSEK_PARAMS = {
    "MSK_DPAR_INTPNT_CO_TOL_PFEAS": 1e-10,
    "MSK_DPAR_INTPNT_CO_TOL_DFEAS": 1e-10,
    "MSK_DPAR_INTPNT_CO_TOL_REL_GAP": 1e-10,
}


def target_bound(n: int, L: float) -> float:
    """Return the FGM target bound 2L/((N+2)(N+3))."""
    return 2.0 * L / ((n + 2) * (n + 3))


def numerical_target(n: int, L: float) -> float:
    """Return the numerical target rho_bar, the target bound plus 1e-9."""
    return target_bound(n, L) + 1e-9


def reference_labels(n: int) -> tuple[str, ...]:
    """Return the labels of the 2N+1 hypotheses in the reference hypothesis set."""
    labels = [f"xs->y{k}" for k in range(n)]
    labels.extend(f"y{k}->y{k + 1}" for k in range(n - 1))
    labels.extend((f"y{n - 1}->x{n}", f"xs->x{n}"))
    return tuple(labels)


def build_points(n: int, L: float) -> dict[str, Point]:
    """Return coefficients for ``xs, y0, ..., y_{n-1}, x_n``."""
    q_dim = n + 2
    v_dim = n + 1
    x0 = unit(q_dim, 0)
    zero_q = np.zeros(q_dim)
    zero_v = np.zeros(v_dim)
    points = {"xs": Point(zero_q.copy(), zero_q.copy(), zero_v)}

    x_prev = x0.copy()
    y_curr = x0.copy()
    x_next = x0.copy()
    for k in range(n):
        gk = unit(q_dim, 1 + k)
        fk = unit(v_dim, k)
        points[f"y{k}"] = Point(y_curr.copy(), gk, fk)
        x_next = y_curr - (1.0 / L) * gk
        if k < n - 1:
            beta = k / (k + 3.0)
            y_next = x_next + beta * (x_next - x_prev)
            x_prev = x_next
            y_curr = y_next

    points[f"x{n}"] = Point(x_next.copy(), unit(q_dim, n + 1), unit(v_dim, n))
    return points


def _refit_support(hypotheses: Hypotheses, n: int, bound: float) -> dict[str, float]:
    """Refit only the selected multipliers at the exact target bound and check the certificate."""
    weights = cp.Variable(len(hypotheses), nonneg=True)
    matrix, vector = combine(hypotheses, weights)
    slack = bound * square_matrix(unit(n + 2, 0)) + matrix
    final_gap = unit(n + 1, n)
    # With L = 1, the tight Huber example puts this vector in the kernel of the slack.
    # Its first entry is one, so PSD on the remaining coordinates suffices.
    witness = np.r_[1.0, np.full(n + 1, 2 * bound)]
    problem = cp.Problem(cp.Minimize(0), [vector == final_gap, slack @ witness == 0, slack[1:, 1:] >> 0])
    problem.solve(solver="MOSEK", mosek_params=TIGHT_MOSEK_PARAMS)
    if weights.value is None:
        msg = f"No certificate on the selected support (solver status {problem.status})."
        raise ValueError(msg)
    weights.value = np.maximum(weights.value, 0.0)
    balance_error = np.max(np.abs(vector.value - final_gap))
    min_eigenvalue = np.linalg.eigvalsh(np.asarray(slack.value, dtype=float))[0]
    if not (balance_error <= 1e-9 and min_eigenvalue >= -1e-9):
        msg = f"Refit balance error {balance_error:.3g}, minimum slack eigenvalue {min_eigenvalue:.3g}."
        raise ValueError(msg)
    return dict(zip(hypotheses, weights.value.tolist(), strict=True))


def cardinality_row(
    n: int, L: float, hypotheses: Hypotheses, results: Mapping[str, Result]
) -> dict[str, object]:
    """Record the active multiplier count and refit multipliers of each method's result at N."""
    labels = tuple(hypotheses)
    rho_bar = numerical_target(n, L)
    methods = {}
    for name, result in results.items():
        status, rho, multipliers = check_result(name, result, rho_bar)
        selected = {labels[i]: hypotheses[labels[i]] for i in active_indices(multipliers, ACTIVITY_THRESHOLD)}
        try:
            refit = _refit_support(selected, n, target_bound(n, L))
        except (ValueError, SolverError) as error:
            error.add_note(f"Support from {name} at N={n}: {tuple(selected)}")
            raise
        methods[name] = {
            "status": status,
            "rho": rho,
            "active_multipliers": len(selected),
            "refit_multipliers": refit,
        }
    return {
        "n": n,
        "reference_size": 2 * n + 1,
        "methods": methods,
    }
