"""Unit tests for env/state.py."""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import sympy as sp

from env.state import IntegralState

X = sp.Symbol("x")


def test_no_torch_imports_in_env_state() -> None:
    state_path = Path(__file__).resolve().parent.parent / "env" / "state.py"
    tree = ast.parse(state_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    assert "torch" not in imported
    assert "sympy" in imported


def test_from_integrand_defaults_and_properties() -> None:
    integrand = X**2 + sp.sin(X)
    state = IntegralState.from_integrand(integrand)

    assert state.expr == sp.Integral(integrand, X)
    assert state.target_integrand == integrand
    assert state.var == X
    assert state.step_count == 0
    assert state.max_steps == 32
    assert state.history == ()
    assert state.is_solved is False
    assert state.has_integrals is True
    assert state.is_terminal is False
    assert state.canonical_key == sp.srepr(sp.Integral(integrand, X))


def test_immutability_and_mcts_branch_isolation() -> None:
    root = IntegralState.from_integrand(X**2 + 2 * X, max_steps=4)

    with pytest.raises(FrozenInstanceError):
        root.step_count = 1  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        root.is_solved = True  # type: ignore[misc]

    branch_a = root.next_state(
        sp.Integral(X**2, X) + sp.Integral(2 * X, X),
        action=((0,), 1),
    )
    branch_b = root.next_state(
        X**3 / 3 + X**2,
        action=((0,), 2),
        is_solved=True,
    )

    # Root must remain completely untouched
    assert root.step_count == 0
    assert root.history == ()
    assert root.is_solved is False
    assert root.has_integrals is True

    assert branch_a.step_count == 1
    assert branch_a.history == (((0,), 1),)
    assert branch_a.has_integrals is True
    assert branch_a.is_terminal is False

    assert branch_b.step_count == 1
    assert branch_b.history == (((0,), 2),)
    assert branch_b.has_integrals is False
    assert branch_b.is_solved is True
    assert branch_b.is_terminal is True


def test_hashing_and_set_deduplication() -> None:
    s1 = IntegralState.from_integrand(sp.cos(X))
    s2 = IntegralState.from_integrand(sp.cos(X))
    s3 = s1.next_state(sp.sin(X), action=((), 0), is_solved=True)

    assert s1 == s2
    assert hash(s1) == hash(s2)
    assert len({s1, s2, s3}) == 2

    state_scores = {s1: 0.5, s3: 1.0}
    assert state_scores[s2] == 0.5
    assert state_scores[s3] == 1.0


def test_terminal_on_max_steps_and_validation() -> None:
    s = IntegralState.from_integrand(X, max_steps=2)
    s1 = s.next_state(sp.Integral(X, X), action=((0,), 0))
    assert s1.is_terminal is False

    s2 = s1.next_state(sp.Integral(X, X), action=((0,), 0))
    assert s2.step_count == 2
    assert s2.is_solved is False
    assert s2.is_terminal is True

    with pytest.raises(ValueError):
        IntegralState(expr=X, target_integrand=X, step_count=-1)
    with pytest.raises(ValueError):
        IntegralState(expr=X, target_integrand=X, max_steps=0)
