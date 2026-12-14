"""Unit tests for env/canonicalizer.py."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import sympy as sp

from data.generator import solve_with_bfs
from env.canonicalizer import canonicalize_expr, decanonicalize, solve_iterated_integral
from env.tokenizer import DEFAULT_VOCAB, encode_expr


def test_no_torch_imports_in_env_canonicalizer() -> None:
    canon_path = Path(__file__).resolve().parent.parent / "env" / "canonicalizer.py"
    tree = ast.parse(canon_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    assert "torch" not in imported
    assert "sympy" in imported


def test_canonicalize_arbitrary_vars_and_deterministic_param_sorting() -> None:
    t = sp.Symbol("t")
    theta = sp.Symbol("theta")
    a = sp.Symbol("a")
    k = sp.Symbol("k")

    expr1 = a * sp.sin(k * t) + t**2
    canon1, cmap1 = canonicalize_expr(expr1, t)
    assert canon1 == sp.Symbol("p0") * sp.sin(sp.Symbol("p1") * sp.Symbol("x")) + sp.Symbol("x") ** 2
    assert DEFAULT_VOCAB.unk_id not in encode_expr(canon1).token_ids
    assert decanonicalize(canon1, cmap1) == expr1

    expr2 = sp.cos(a * theta) / (theta**2 + k**2)
    canon2, cmap2 = canonicalize_expr(expr2, theta)
    assert canon2 == sp.cos(sp.Symbol("p0") * sp.Symbol("x")) / (
        sp.Symbol("x") ** 2 + sp.Symbol("p1") ** 2
    )
    assert DEFAULT_VOCAB.unk_id not in encode_expr(canon2).token_ids
    assert decanonicalize(canon2, cmap2) == expr2


def test_collision_safe_round_trips_and_too_many_params_error() -> None:
    x = sp.Symbol("x")
    y = sp.Symbol("y")
    p0 = sp.Symbol("p0")
    p1 = sp.Symbol("p1")

    # var is y while extra symbol is x (would collide with naive sequential subs)
    expr_xy = x * sp.exp(y) + p0
    canon_xy, cmap_xy = canonicalize_expr(expr_xy, y)
    assert canon_xy == p1 * sp.exp(x) + p0
    assert decanonicalize(canon_xy, cmap_xy) == expr_xy

    # var is p0 while extra symbols are x and p1
    expr_swap = p0**2 * x + p1
    canon_swap, cmap_swap = canonicalize_expr(expr_swap, p0)
    assert canon_swap == x**2 * p1 + p0
    assert decanonicalize(canon_swap, cmap_swap) == expr_swap

    # More than 2 extra free parameters raises ValueError
    a, b, c = sp.symbols("a b c")
    with pytest.raises(ValueError):
        canonicalize_expr(a * x**2 + b * x + c, x)


def test_solve_iterated_double_integral_end_to_end() -> None:
    x = sp.Symbol("x")
    y = sp.Symbol("y")

    def _solve_canon(canon_expr: sp.Basic) -> sp.Basic | None:
        solved = solve_with_bfs(canon_expr, max_depth=6, max_expansions=120, var=x)
        return solved.expr if solved is not None else None

    integrand = x * sp.exp(y)
    antideriv = solve_iterated_integral(integrand, [x, y], _solve_canon)
    assert antideriv is not None
    assert sp.simplify(sp.diff(antideriv, x, y) - integrand) == 0

    # Also test reverse integration order [y, x]
    antideriv_rev = solve_iterated_integral(integrand, [y, x], _solve_canon)
    assert antideriv_rev is not None
    assert sp.simplify(sp.diff(antideriv_rev, y, x) - integrand) == 0

    # Empty vars fails cleanly
    with pytest.raises(ValueError):
        solve_iterated_integral(integrand, [], _solve_canon)
