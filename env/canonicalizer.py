"""Multi-variable canonicalization and iterated integral decomposition.

Zero PyTorch imports allowed in env/.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import sympy as sp

CANONICAL_VAR = sp.Symbol("x")
CANONICAL_PARAMS: tuple[sp.Symbol, sp.Symbol] = (
    sp.Symbol("p0"),
    sp.Symbol("p1"),
)


@dataclass(frozen=True)
class CanonicalMap:
    """Immutable bidirectional mapping between original symbols and (x, p0, p1)."""

    var: sp.Symbol
    canonical_var: sp.Symbol
    param_to_canonical: tuple[tuple[sp.Symbol, sp.Symbol], ...]
    canonical_to_orig: tuple[tuple[sp.Symbol, sp.Symbol], ...]


def _safe_substitute(
    expr: sp.Basic,
    pairs: Sequence[tuple[sp.Symbol, sp.Symbol]],
) -> sp.Basic:
    """Collision-safe symbol substitution via temporary Dummy placeholders."""
    if not pairs:
        return expr
    dummies = [sp.Dummy(f"canon_{idx}_{src.name}") for idx, (src, _) in enumerate(pairs)]
    step1 = [(src, dum) for (src, _), dum in zip(pairs, dummies)]
    step2 = [(dum, dst) for (_, dst), dum in zip(pairs, dummies)]
    return expr.subs(step1).subs(step2)


def canonicalize_expr(
    expr: sp.Basic,
    var: sp.Symbol,
) -> tuple[sp.Basic, CanonicalMap]:
    """Map var -> x and up to 2 extra sorted free symbols -> p0, p1."""
    if not isinstance(expr, sp.Basic):
        raise TypeError(f"Expected sympy.Basic, got {type(expr).__name__}")
    if not isinstance(var, sp.Symbol):
        raise TypeError(f"Expected sympy.Symbol, got {type(var).__name__}")

    extra_params = sorted(
        (sym for sym in expr.free_symbols if sym != var),
        key=lambda sym: sym.name,
    )
    if len(extra_params) > len(CANONICAL_PARAMS):
        raise ValueError(
            f"At most {len(CANONICAL_PARAMS)} extra free parameters supported, "
            f"got {len(extra_params)}: {extra_params}"
        )

    param_pairs = tuple(
        (orig_param, CANONICAL_PARAMS[idx])
        for idx, orig_param in enumerate(extra_params)
    )
    forward_pairs: tuple[tuple[sp.Symbol, sp.Symbol], ...] = (
        (var, CANONICAL_VAR),
    ) + param_pairs
    reverse_pairs = tuple((canon, orig) for orig, canon in forward_pairs)

    cmap = CanonicalMap(
        var=var,
        canonical_var=CANONICAL_VAR,
        param_to_canonical=param_pairs,
        canonical_to_orig=reverse_pairs,
    )
    canonical_expr = _safe_substitute(expr, forward_pairs)
    return canonical_expr, cmap


def decanonicalize(expr: sp.Basic, cmap: CanonicalMap) -> sp.Basic:
    """Restore original variable and parameter symbols from a CanonicalMap."""
    if not isinstance(expr, sp.Basic):
        raise TypeError(f"Expected sympy.Basic, got {type(expr).__name__}")
    return _safe_substitute(expr, cmap.canonical_to_orig)


def solve_iterated_integral(
    integrand: sp.Basic,
    vars: Sequence[sp.Symbol],
    solve_single_fn: Callable[[sp.Basic], sp.Basic | None],
) -> sp.Basic | None:
    """Solve single or iterated integrals inside-out over vars via canonicalization."""
    if not vars:
        raise ValueError("vars must contain at least one integration variable")

    current = integrand
    for var in vars:
        canonical_expr, cmap = canonicalize_expr(current, var)
        solved_canonical = solve_single_fn(canonical_expr)
        if solved_canonical is None:
            return None
        current = decanonicalize(solved_canonical, cmap)
    return current
