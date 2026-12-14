"""Unit tests for env/verifier.py."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import sympy as sp

from env import verifier
from env.state import IntegralState
from env.verifier import verify_antiderivative, verify_state

X = sp.Symbol("x")


def test_no_torch_imports_in_env_verifier() -> None:
    verifier_path = Path(__file__).resolve().parent.parent / "env" / "verifier.py"
    tree = ast.parse(verifier_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    assert "torch" not in imported
    assert "numpy" in imported
    assert "sympy" in imported


@pytest.mark.parametrize(
    ("candidate", "integrand"),
    [
        # Polynomials and arbitrary constant shifts
        (X**3 / 3 + 2 * X, X**2 + 2),
        (X**3 / 3 + 2 * X + 7, X**2 + 2),
        (X**4 / 4 - sp.Rational(3, 2) * X**2 + 5 * X - 11, X**3 - 3 * X + 5),
        # log(|x|) and composite Abs forms
        (sp.log(sp.Abs(X)), 1 / X),
        (sp.log(sp.Abs(X)) + 7, 1 / X),
        (sp.log(sp.Abs(X**2 - 1)), 2 * X / (X**2 - 1)),
        # Trig identities (differing by constants or algebraically equivalent)
        (sp.sin(X) ** 2, sp.sin(2 * X)),
        (-sp.cos(2 * X) / 2, sp.sin(2 * X)),
        (-sp.cos(X) ** 2 + 7, 2 * sp.sin(X) * sp.cos(X)),
        (X / 2 - sp.sin(2 * X) / 4, sp.sin(X) ** 2),
        # Integration by parts results
        (X * sp.exp(X) - sp.exp(X), X * sp.exp(X)),
        (X * sp.sin(X) + sp.cos(X) + 7, X * sp.cos(X)),
        (sp.exp(X) * (sp.sin(X) - sp.cos(X)) / 2, sp.exp(X) * sp.sin(X)),
        ((X**2 - 2) * sp.sin(X) + 2 * X * sp.cos(X), X**2 * sp.cos(X)),
    ],
)
def test_valid_antiderivatives(candidate: sp.Basic, integrand: sp.Basic) -> None:
    assert verify_antiderivative(candidate, integrand, var=X) is True


def test_custom_variable_verification() -> None:
    t = sp.Symbol("t")
    assert verify_antiderivative(sp.sin(3 * t) / 3 + 7, sp.cos(3 * t), var=t) is True
    assert verify_antiderivative(sp.sin(3 * t), sp.cos(3 * t), var=t) is False


def test_symbolic_parameter_verification() -> None:
    p0 = sp.Symbol("p0")
    p1 = sp.Symbol("p1")
    assert verify_antiderivative(sp.atan(X / p0) / p0, 1 / (X**2 + p0**2), var=X) is True
    assert verify_antiderivative(sp.asin(X / p0), 1 / sp.sqrt(p0**2 - X**2), var=X) is True
    assert (
        verify_antiderivative(
            (p0 * X - 1) * sp.exp(p0 * X) / p0**2, X * sp.exp(p0 * X), var=X
        )
        is True
    )
    assert (
        verify_antiderivative(
            p0 * sp.sin(p1 * X**2) / (2 * p1), p0 * X * sp.cos(p1 * X**2), var=X
        )
        is True
    )
    assert verify_antiderivative(sp.atan(X / p0), 1 / (X**2 + p0**2), var=X) is False
    assert verify_antiderivative(sp.asin(p0 * X), 1 / sp.sqrt(p0**2 - X**2), var=X) is False


@pytest.mark.parametrize(
    ("candidate", "integrand"),
    [
        # Off by constant factor
        (X**3, X**2),
        (2 * sp.sin(X), sp.cos(X)),
        # Wrong sign
        (sp.cos(X), sp.sin(X)),
        (-sp.exp(X), sp.exp(X)),
        (-sp.log(sp.Abs(X)), 1 / X),
        # Still containing Integral or Derivative
        (sp.Integral(X**2, X), X**2),
        (X**3 / 3 + sp.Integral(0, X), X**2),
        (sp.Derivative(X**3 / 3, X), X**2),
        # Invalid constants
        (sp.nan, X),
        (sp.zoo, 1 / X),
        (sp.oo, X),
        (-sp.oo, X),
        (X**2 + sp.nan, 2 * X),
        # Non-zero constant discrepancy
        (2 * X, sp.Integer(1)),
        # Extra unbound symbol
        (sp.Symbol("a") * X, sp.Integer(1)),
    ],
)
def test_invalid_antiderivatives(candidate: sp.Basic, integrand: sp.Basic) -> None:
    assert verify_antiderivative(candidate, integrand, var=X) is False


def test_stage2_numeric_spotcheck_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    # Force Stage 1 to be inconclusive so Stage 2 numeric fallback is exercised directly.
    monkeypatch.setattr(verifier, "_is_symbolic_zero", lambda *_args: (False, False))

    assert verify_antiderivative(sp.sin(X) ** 2, sp.sin(2 * X), var=X) is True
    assert verify_antiderivative(-sp.cos(2 * X) / 2, sp.sin(2 * X), var=X) is True
    assert verify_antiderivative(sp.log(sp.Abs(X)) + 7, 1 / X, var=X) is True
    # Positive-only domain (sqrt(x)) still has >= 8 finite points in positive intervals
    assert verify_antiderivative(sp.Rational(2, 3) * X ** sp.Rational(3, 2), sp.sqrt(X), var=X) is True

    assert verify_antiderivative(sp.cos(X), sp.sin(X), var=X) is False
    assert verify_antiderivative(X**3, X**2, var=X) is False
    # Multi-parameter Stage 2 fallback check
    p0 = sp.Symbol("p0")
    p1 = sp.Symbol("p1")
    assert (
        verify_antiderivative(
            p0 * sp.sin(p1 * X**2) / (2 * p1), p0 * X * sp.cos(p1 * X**2), var=X
        )
        is True
    )
    assert verify_antiderivative(sp.asin(X / p0), 1 / sp.sqrt(p0**2 - X**2), var=X) is True
    assert verify_antiderivative(p0 * X, p1 * X, var=X) is False
    # Insufficient finite real points (< 8) in Stage 2 must return False
    assert verify_antiderivative(sp.sqrt(-(X**2) - 1), -X / sp.sqrt(-(X**2) - 1), var=X) is False


def test_verify_state_wrapper() -> None:
    init_state = IntegralState.from_integrand(X * sp.exp(X))
    assert verify_state(init_state) is False

    wrong_state = init_state.next_state(X * sp.exp(X), action=((), 1), is_solved=True)
    assert verify_state(wrong_state) is False

    solved_state = init_state.next_state(
        X * sp.exp(X) - sp.exp(X), action=((), 2), is_solved=True
    )
    assert verify_state(solved_state) is True
