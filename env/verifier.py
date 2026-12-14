"""Zero-hallucination symbolic and numeric antiderivative verifier."""

from __future__ import annotations

import numpy as np
import sympy as sp

from env.state import IntegralState

_INVALID_NODES = (sp.Integral, sp.Derivative, sp.nan, sp.zoo, sp.oo, -sp.oo)
_SPOTCHECK_SEED = 20261214
_SPOTCHECK_INTERVALS: tuple[tuple[float, float], ...] = (
    (-10.0, -2.0),
    (-2.0, -0.15),
    (0.15, 2.0),
    (2.0, 10.0),
)
_POINTS_PER_INTERVAL = 6
_MIN_FINITE_POINTS = 8


def _has_invalid_nodes(expr: sp.Basic) -> bool:
    """Return True if expr contains unevaluated calculus ops or invalid constants."""
    return bool(expr.has(*_INVALID_NODES))


def _has_composite_sign(expr: sp.Basic, eval_var: sp.Symbol) -> bool:
    """Return True if expr has sign(u) for a non-atomic u (from diff(Abs(u)))."""
    return any(
        isinstance(node, sp.sign) and node.args[0] != eval_var
        for node in sp.preorder_traversal(expr)
    )


def _is_symbolic_zero(delta: sp.Basic, eval_var: sp.Symbol) -> tuple[bool, bool]:
    """Check whether delta simplifies symbolically to 0 or a non-zero constant.

    Returns (is_zero, is_definite_nonzero).
    """
    if delta == 0:
        return True, False

    if _has_composite_sign(delta, eval_var):
        return False, False

    if delta.has(sp.tan) and sp.trigsimp(sp.cancel(delta.rewrite(sp.cos))) == 0:
        return True, False

    for simp_fn in (sp.trigsimp, sp.powsimp):
        if simp_fn(delta) == 0:
            return True, False

    simplified = sp.simplify(delta)
    if simplified == 0:
        return True, False

    if (
        simplified.is_number
        and not simplified.has(sp.Piecewise, sp.nan, sp.zoo, sp.oo, -sp.oo)
        and simplified.is_zero is False
    ):
        return False, True

    return False, False


def _to_real_finite(val: object) -> float | None:
    """Convert scalar evaluation result to a finite float, or None if invalid."""
    arr = np.asarray(val)
    if arr.ndim != 0:
        return None
    scalar = arr.item()
    if isinstance(scalar, complex):
        if abs(scalar.imag) > 1e-9:
            return None
        scalar = scalar.real
    try:
        fval = float(scalar)
    except (TypeError, ValueError):
        return None
    return fval if np.isfinite(fval) else None


def _numeric_spot_check(
    diff_expr: sp.Basic,
    integrand: sp.Basic,
    eval_var: sp.Symbol,
) -> bool:
    """Deterministic seeded NumPy spot-check across positive and negative intervals."""
    extra_symbols = (diff_expr.free_symbols | integrand.free_symbols) - {eval_var}
    if extra_symbols:
        return False

    try:
        f_diff = sp.lambdify(eval_var, diff_expr, modules=["numpy"])
        f_integ = sp.lambdify(eval_var, integrand, modules=["numpy"])
    except Exception:
        return False

    rng = np.random.default_rng(_SPOTCHECK_SEED)
    test_points = np.concatenate(
        [
            rng.uniform(low, high, size=_POINTS_PER_INTERVAL)
            for low, high in _SPOTCHECK_INTERVALS
        ]
    )

    diff_vals: list[float] = []
    integ_vals: list[float] = []
    with np.errstate(all="ignore"):
        for pt in test_points:
            x_val = np.float64(pt)
            try:
                raw_d = f_diff(x_val)
                raw_i = f_integ(x_val)
            except (ZeroDivisionError, ValueError, TypeError, OverflowError):
                continue

            real_d = _to_real_finite(raw_d)
            real_i = _to_real_finite(raw_i)
            if real_d is not None and real_i is not None:
                diff_vals.append(real_d)
                integ_vals.append(real_i)

    if len(diff_vals) < _MIN_FINITE_POINTS:
        return False

    return bool(
        np.allclose(
            np.asarray(diff_vals, dtype=np.float64),
            np.asarray(integ_vals, dtype=np.float64),
            rtol=1e-6,
            atol=1e-7,
        )
    )


def verify_antiderivative(
    candidate: sp.Basic,
    integrand: sp.Basic,
    var: sp.Symbol | None = None,
) -> bool:
    """Strictly verify whether d/d(var)(candidate) == integrand."""
    if not isinstance(candidate, sp.Basic) or not isinstance(integrand, sp.Basic):
        return False
    if _has_invalid_nodes(candidate) or _has_invalid_nodes(integrand):
        return False

    target_var = var if var is not None else sp.Symbol("x")
    if candidate.has(sp.Abs) or integrand.has(sp.Abs):
        eval_var = sp.Symbol(target_var.name, real=True, nonzero=True)
        eval_cand = candidate.subs(target_var, eval_var)
        eval_integ = integrand.subs(target_var, eval_var)
    else:
        eval_var = target_var
        eval_cand = candidate
        eval_integ = integrand

    diff_expr = sp.diff(eval_cand, eval_var)
    if _has_invalid_nodes(diff_expr):
        return False

    # Stage 1: Exact symbolic check
    delta = diff_expr - eval_integ
    is_zero, is_definite_nonzero = _is_symbolic_zero(delta, eval_var)
    if is_zero:
        return True
    if is_definite_nonzero:
        return False

    # Stage 2: Deterministic numeric spot-check fallback
    return _numeric_spot_check(diff_expr, eval_integ, eval_var)


def verify_state(state: IntegralState) -> bool:
    """Verify whether a solved IntegralState holds a valid antiderivative."""
    if state.has_integrals:
        return False
    return verify_antiderivative(state.expr, state.target_integrand, var=state.var)
