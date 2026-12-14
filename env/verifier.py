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
_PARAM_RANGE: tuple[float, float] = (2.5, 10.0)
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
    """Deterministic seeded NumPy spot-check across var and any symbolic parameters."""
    extra_params = sorted(
        (diff_expr.free_symbols | integrand.free_symbols) - {eval_var},
        key=lambda sym: sym.name,
    )
    lambdify_args = [eval_var, *extra_params]

    try:
        f_diff = sp.lambdify(lambdify_args, diff_expr, modules=["numpy"])
        f_integ = sp.lambdify(lambdify_args, integrand, modules=["numpy"])
    except Exception:
        return False

    rng = np.random.default_rng(_SPOTCHECK_SEED)
    test_points = np.concatenate(
        [
            rng.uniform(low, high, size=_POINTS_PER_INTERVAL)
            for low, high in _SPOTCHECK_INTERVALS
        ]
    )
    param_matrix = (
        rng.uniform(
            _PARAM_RANGE[0],
            _PARAM_RANGE[1],
            size=(len(test_points), len(extra_params)),
        )
        if extra_params
        else None
    )

    diff_vals: list[float] = []
    integ_vals: list[float] = []
    with np.errstate(all="ignore"):
        for idx, pt in enumerate(test_points):
            x_val = np.float64(pt)
            param_vals = (
                [np.float64(v) for v in param_matrix[idx]]
                if param_matrix is not None
                else []
            )
            try:
                raw_d = f_diff(x_val, *param_vals)
                raw_i = f_integ(x_val, *param_vals)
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

    # Retry Stage 1 with positive real assumptions on parameters when Abs/sqrt/Pow blocks simplification
    extra_params = sorted(
        (eval_cand.free_symbols | eval_integ.free_symbols) - {eval_var},
        key=lambda sym: sym.name,
    )
    if extra_params and (
        eval_cand.has(sp.Abs, sp.Pow) or eval_integ.has(sp.Abs, sp.Pow)
    ):
        pos_var = sp.Symbol(target_var.name, real=True, nonzero=True)
        pos_subs = [(eval_var, pos_var)] + [
            (sym, sp.Symbol(sym.name, real=True, positive=True)) for sym in extra_params
        ]
        pos_cand = eval_cand.subs(pos_subs)
        pos_integ = eval_integ.subs(pos_subs)
        pos_diff = sp.diff(pos_cand, pos_var)
        if not _has_invalid_nodes(pos_diff):
            is_zero, is_definite_nonzero = _is_symbolic_zero(
                pos_diff - pos_integ, pos_var
            )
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
