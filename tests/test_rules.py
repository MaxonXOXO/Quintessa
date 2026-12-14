"""Unit tests for env/rules.py."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import sympy as sp

from env.rules import (
    RuleID,
    apply_rule,
    get_legal_actions,
    replace_at_path,
)
from env.state import IntegralState
from env.tokenizer import encode_expr
from env.verifier import verify_antiderivative, verify_state

X = sp.Symbol("x")


def _find_subexpr_path(expr: sp.Basic, target: sp.Basic) -> tuple[int, ...]:
    """Return the first AST path in encode_expr(expr) matching target."""
    tok = encode_expr(expr)
    for ref in tok.node_refs:
        if ref is not None and ref.expr == target:
            return ref.ast_path
    raise AssertionError(f"Sub-expression {target!r} not found in {expr!r}")


def test_no_torch_and_no_sympy_integrate_in_env_rules() -> None:
    rules_path = Path(__file__).resolve().parent.parent / "env" / "rules.py"
    source = rules_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    imported: set[str] = set()
    called_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
            for alias in node.names:
                assert alias.name != "integrate"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                called_names.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                called_names.add(node.func.attr)

    assert "torch" not in imported
    assert "sympy" in imported
    assert "integrate" not in called_names


def test_rule_id_enum_completeness() -> None:
    assert len(RuleID) == 22
    assert [int(r) for r in RuleID] == list(range(22))


def test_replace_at_path() -> None:
    expr = sp.Integral(sp.sin(2 * X) + X**2, X)
    path = _find_subexpr_path(expr, sp.sin(2 * X))
    replaced = replace_at_path(expr, path, sp.cos(X))
    assert replaced == sp.Integral(sp.cos(X) + X**2, X)

    assert replace_at_path(expr, (), X**3) == X**3
    with pytest.raises(IndexError):
        replace_at_path(expr, (99,), X)


def test_integral_decomposition_rules() -> None:
    # 0: LINEARITY_SPLIT
    s_add = IntegralState.from_integrand(X**2 + sp.sin(X) + 1)
    s_split = apply_rule(s_add, (), RuleID.LINEARITY_SPLIT)
    assert s_split is not None
    assert s_split.expr == (
        sp.Integral(X**2, X) + sp.Integral(sp.sin(X), X) + sp.Integral(1, X)
    )
    assert apply_rule(IntegralState.from_integrand(X**2), (), RuleID.LINEARITY_SPLIT) is None

    # 1: CONSTANT_FACTOR_OUT
    s_mul = IntegralState.from_integrand(3 * sp.sin(X))
    s_out = apply_rule(s_mul, (), RuleID.CONSTANT_FACTOR_OUT)
    assert s_out is not None
    assert s_out.expr == 3 * sp.Integral(sp.sin(X), X)
    assert apply_rule(IntegralState.from_integrand(sp.sin(X)), (), RuleID.CONSTANT_FACTOR_OUT) is None
    assert apply_rule(IntegralState.from_integrand(sp.Integer(5)), (), RuleID.CONSTANT_FACTOR_OUT) is None


@pytest.mark.parametrize(
    ("integrand", "rule_id", "expected"),
    [
        (sp.Integer(5), RuleID.INTEGRATE_CONST, 5 * X),
        (X, RuleID.INTEGRATE_POWER, X**2 / 2),
        (X**3, RuleID.INTEGRATE_POWER, X**4 / 4),
        (X ** sp.Rational(1, 2), RuleID.INTEGRATE_POWER, sp.Rational(2, 3) * X ** sp.Rational(3, 2)),
        (1 / X, RuleID.INTEGRATE_RECIPROCAL, sp.log(sp.Abs(X))),
        (1 / (2 * X + 3), RuleID.INTEGRATE_RECIPROCAL, sp.log(sp.Abs(2 * X + 3)) / 2),
        (sp.exp(3 * X - 1), RuleID.INTEGRATE_EXP, sp.exp(3 * X - 1) / 3),
        (sp.sin(2 * X + 1), RuleID.INTEGRATE_SIN, -sp.cos(2 * X + 1) / 2),
        (sp.cos(-3 * X + 2), RuleID.INTEGRATE_COS, -sp.sin(-3 * X + 2) / 3),
        (sp.tan(2 * X), RuleID.INTEGRATE_TAN, -sp.log(sp.Abs(sp.cos(2 * X))) / 2),
        (1 / sp.cos(3 * X - 1) ** 2, RuleID.INTEGRATE_INV_COS_SQ, sp.tan(3 * X - 1) / 3),
    ],
)
def test_direct_elementary_rules_valid(
    integrand: sp.Basic, rule_id: RuleID, expected: sp.Basic
) -> None:
    s0 = IntegralState.from_integrand(integrand)
    s1 = apply_rule(s0, (), rule_id)
    assert s1 is not None
    assert s1.is_solved is True
    assert sp.simplify(s1.expr - expected) == 0
    assert verify_state(s1) is True


@pytest.mark.parametrize(
    ("integrand", "rule_id"),
    [
        (X, RuleID.INTEGRATE_CONST),
        (1 / X, RuleID.INTEGRATE_POWER),
        (1 / (X**2 + 1), RuleID.INTEGRATE_RECIPROCAL),
        (sp.exp(X**2), RuleID.INTEGRATE_EXP),
        (sp.sin(X**2), RuleID.INTEGRATE_SIN),
        (sp.cos(X**2), RuleID.INTEGRATE_COS),
        (sp.tan(X**2), RuleID.INTEGRATE_TAN),
        (1 / sp.cos(X**2) ** 2, RuleID.INTEGRATE_INV_COS_SQ),
    ],
)
def test_direct_elementary_rules_inapplicable(integrand: sp.Basic, rule_id: RuleID) -> None:
    s0 = IntegralState.from_integrand(integrand)
    assert apply_rule(s0, (), rule_id) is None


@pytest.mark.parametrize(
    "integrand",
    [
        2 * X * sp.cos(X**2),
        X * sp.exp(X**2),
        sp.sin(X) * sp.cos(X),
        sp.exp(X) / (sp.exp(X) + 1),
        sp.tan(sp.log(X)) / X,
        X / sp.cos(X**2) ** 2,
        (2 * X + 1) * (X**2 + X) ** 3,
    ],
)
def test_u_sub_chain_valid(integrand: sp.Basic) -> None:
    s0 = IntegralState.from_integrand(integrand)
    s1 = apply_rule(s0, (), RuleID.U_SUB_CHAIN)
    assert s1 is not None
    assert s1.is_solved is True
    assert not s1.expr.has(sp.Dummy)
    assert verify_state(s1) is True


def test_u_sub_chain_inapplicable() -> None:
    assert apply_rule(IntegralState.from_integrand(sp.sin(X**2)), (), RuleID.U_SUB_CHAIN) is None
    assert apply_rule(IntegralState.from_integrand(X * sp.exp(X)), (), RuleID.U_SUB_CHAIN) is None


def test_ibp_liate_and_swap() -> None:
    # LIATE on x * exp(x): u=x, dv=exp(x)
    s_xexp = IntegralState.from_integrand(X * sp.exp(X))
    s_liate = apply_rule(s_xexp, (), RuleID.IBP_LIATE)
    assert s_liate is not None
    assert s_liate.expr == X * sp.exp(X) - sp.Integral(sp.exp(X), X)

    # LIATE on standalone log(x): u=log(x), dv=1
    s_log = IntegralState.from_integrand(sp.log(X))
    s_log_liate = apply_rule(s_log, (), RuleID.IBP_LIATE)
    assert s_log_liate is not None
    assert s_log_liate.expr == X * sp.log(X) - sp.Integral(1, X)
    assert apply_rule(s_log, (), RuleID.IBP_SWAP) is None

    # LIATE on x * log(x): u=log(x), dv=x; SWAP cannot integrate dv=log(x)
    s_xlog = IntegralState.from_integrand(X * sp.log(X))
    s_xlog_liate = apply_rule(s_xlog, (), RuleID.IBP_LIATE)
    assert s_xlog_liate is not None
    assert s_xlog_liate.expr == X**2 * sp.log(X) / 2 - sp.Integral(X / 2, X)
    assert apply_rule(s_xlog, (), RuleID.IBP_SWAP) is None

    # Cyclic exp(x) * sin(x): LIATE picks u=sin(x), SWAP picks u=exp(x)
    s_cyc = IntegralState.from_integrand(sp.exp(X) * sp.sin(X))
    cyc_liate = apply_rule(s_cyc, (), RuleID.IBP_LIATE)
    cyc_swap = apply_rule(s_cyc, (), RuleID.IBP_SWAP)
    assert cyc_liate is not None and cyc_swap is not None
    assert cyc_liate.expr != cyc_swap.expr

    # Non-integrable dv returns None
    assert apply_rule(IntegralState.from_integrand(X * sp.exp(X**2)), (), RuleID.IBP_LIATE) is None


def test_algebraic_and_trig_rules() -> None:
    # 13: ALG_EXPAND
    s_exp = IntegralState.from_integrand((X + 1) ** 2)
    s_exp1 = apply_rule(s_exp, _find_subexpr_path(s_exp.expr, (X + 1) ** 2), RuleID.ALG_EXPAND)
    assert s_exp1 is not None
    assert s_exp1.expr == sp.Integral(X**2 + 2 * X + 1, X)
    assert apply_rule(IntegralState.from_integrand(X**2), (0,), RuleID.ALG_EXPAND) is None

    # 14: ALG_FACTOR
    s_fac = IntegralState.from_integrand(X**2 - 1)
    s_fac1 = apply_rule(s_fac, (0,), RuleID.ALG_FACTOR)
    assert s_fac1 is not None
    assert s_fac1.expr == sp.Integral((X - 1) * (X + 1), X)
    assert apply_rule(IntegralState.from_integrand(X**2 + 1), (0,), RuleID.ALG_FACTOR) is None

    # 15: ALG_CANCEL
    s_can = IntegralState.from_integrand((X**2 - 1) / (X - 1))
    s_can1 = apply_rule(s_can, (0,), RuleID.ALG_CANCEL)
    assert s_can1 is not None
    assert s_can1.expr == sp.Integral(X + 1, X)
    assert apply_rule(IntegralState.from_integrand(X + 1), (0,), RuleID.ALG_CANCEL) is None

    # 16: ALG_APART
    s_ap = IntegralState.from_integrand(1 / (X**2 - 1))
    s_ap1 = apply_rule(s_ap, (0,), RuleID.ALG_APART)
    assert s_ap1 is not None
    assert s_ap1.expr == sp.Integral(sp.apart(1 / (X**2 - 1), X), X)
    # Non-rational function returns None
    assert apply_rule(IntegralState.from_integrand(sp.sin(X) / (X + 1)), (0,), RuleID.ALG_APART) is None

    # 17: TRIG_POWER_REDUCE
    s_sin2 = IntegralState.from_integrand(sp.sin(X) ** 2)
    s_sin2_r = apply_rule(s_sin2, (0,), RuleID.TRIG_POWER_REDUCE)
    assert s_sin2_r is not None
    assert s_sin2_r.expr == sp.Integral((1 - sp.cos(2 * X)) / 2, X)

    s_cos2 = IntegralState.from_integrand(sp.cos(3 * X) ** 2)
    s_cos2_r = apply_rule(s_cos2, (0,), RuleID.TRIG_POWER_REDUCE)
    assert s_cos2_r is not None
    assert s_cos2_r.expr == sp.Integral((1 + sp.cos(6 * X)) / 2, X)

    s_sin4 = IntegralState.from_integrand(sp.sin(X) ** 4)
    s_sin4_r = apply_rule(s_sin4, (0,), RuleID.TRIG_POWER_REDUCE)
    assert s_sin4_r is not None
    assert s_sin4_r.expr == sp.Integral(((1 - sp.cos(2 * X)) / 2) ** 2, X)

    # 18-21: Calculus 2 v2 rules
    p0 = sp.Symbol("p0")
    p1 = sp.Symbol("p1")

    # 18: INTEGRATE_ATAN
    s_atan1 = apply_rule(IntegralState.from_integrand(1 / (X**2 + 4)), (), RuleID.INTEGRATE_ATAN)
    assert s_atan1 is not None and s_atan1.is_solved and sp.simplify(s_atan1.expr - sp.atan(X / 2) / 2) == 0
    s_atan_p = apply_rule(IntegralState.from_integrand(1 / (X**2 + p0**2)), (), RuleID.INTEGRATE_ATAN)
    assert s_atan_p is not None and s_atan_p.is_solved and s_atan_p.expr == sp.atan(X / p0) / p0
    assert apply_rule(IntegralState.from_integrand(1 / (X**2 - 1)), (), RuleID.INTEGRATE_ATAN) is None
    assert apply_rule(IntegralState.from_integrand(1 / (X**2 + p0)), (), RuleID.INTEGRATE_ATAN) is None

    # 19: INTEGRATE_ASIN
    s_asin1 = apply_rule(IntegralState.from_integrand(1 / sp.sqrt(9 - 4 * X**2)), (), RuleID.INTEGRATE_ASIN)
    assert s_asin1 is not None and s_asin1.is_solved and sp.simplify(s_asin1.expr - sp.asin(2 * X / 3) / 2) == 0
    s_asin_p = apply_rule(IntegralState.from_integrand(1 / sp.sqrt(p0**2 - X**2)), (), RuleID.INTEGRATE_ASIN)
    assert s_asin_p is not None and s_asin_p.is_solved and s_asin_p.expr == sp.asin(X / p0)
    assert apply_rule(IntegralState.from_integrand(1 / sp.sqrt(X**2 - 1)), (), RuleID.INTEGRATE_ASIN) is None

    # 20: TRIG_PRODUCT_TO_SUM
    s_pts = IntegralState.from_integrand(sp.sin(2 * X) * sp.cos(X))
    s_pts1 = apply_rule(s_pts, (0,), RuleID.TRIG_PRODUCT_TO_SUM)
    assert s_pts1 is not None
    assert sp.simplify(s_pts1.expr.args[0] - (sp.sin(3 * X) + sp.sin(X)) / 2) == 0
    assert apply_rule(IntegralState.from_integrand(sp.sin(X) * sp.cos(X)), (0,), RuleID.TRIG_PRODUCT_TO_SUM) is None

    # 21: TRIG_PYTHAGOREAN
    s_tan2 = IntegralState.from_integrand(sp.tan(X) ** 2)
    s_tan2_r = apply_rule(s_tan2, (0,), RuleID.TRIG_PYTHAGOREAN)
    assert s_tan2_r is not None
    assert s_tan2_r.expr == sp.Integral(1 / sp.cos(X) ** 2 - 1, X)

    s_pyth = IntegralState.from_integrand(sp.sin(X) ** 2 + sp.cos(X) ** 2 + X)
    s_pyth_r = apply_rule(s_pyth, (0,), RuleID.TRIG_PYTHAGOREAN)
    assert s_pyth_r is not None
    assert s_pyth_r.expr == sp.Integral(X + 1, X)
    assert apply_rule(IntegralState.from_integrand(sp.sin(X) ** 2 + sp.cos(2 * X) ** 2), (0,), RuleID.TRIG_PYTHAGOREAN) is None

    # Symbolic parameter rules (p0, p1)
    assert apply_rule(IntegralState.from_integrand(p0 * sp.exp(X)), (), RuleID.CONSTANT_FACTOR_OUT) is not None
    assert apply_rule(IntegralState.from_integrand(p0), (), RuleID.INTEGRATE_CONST).expr == p0 * X
    assert apply_rule(IntegralState.from_integrand(sp.exp(p0 * X)), (), RuleID.INTEGRATE_EXP).expr == sp.exp(p0 * X) / p0
    assert apply_rule(IntegralState.from_integrand(p0 * X * sp.cos(p1 * X**2)), (), RuleID.U_SUB_CHAIN).is_solved is True
    assert apply_rule(IntegralState.from_integrand(X * sp.exp(p0 * X)), (), RuleID.IBP_LIATE) is not None

    assert apply_rule(IntegralState.from_integrand(sp.sin(X) ** 3), (0,), RuleID.TRIG_POWER_REDUCE) is None


def test_apply_rule_guards_and_legal_actions() -> None:
    s0 = IntegralState.from_integrand(X**2 + 1)
    assert apply_rule(s0, (99,), RuleID.LINEARITY_SPLIT) is None
    assert apply_rule(s0, (1, 0), RuleID.ALG_EXPAND) is None  # inside Integral Tuple
    assert apply_rule(s0, (), 999) is None

    actions = get_legal_actions(s0)
    assert actions
    for path, rid in actions:
        nxt = apply_rule(s0, path, rid)
        assert nxt is not None
        assert nxt.expr != s0.expr

    solved = s0.next_state(X**3 / 3 + X, action=((), 0), is_solved=True)
    assert apply_rule(solved, (), RuleID.ALG_EXPAND) is None
    assert get_legal_actions(solved) == []


def _step_by_target(
    state: IntegralState, target_subexpr: sp.Basic, rule_id: RuleID
) -> IntegralState:
    path = _find_subexpr_path(state.expr, target_subexpr)
    nxt = apply_rule(state, path, rule_id)
    assert nxt is not None, f"Rule {rule_id.name} failed on {target_subexpr!r} in {state.expr!r}"
    return nxt


def test_multistep_end_to_end_solves() -> None:
    # 1. (x + 1)**2 via expand -> split -> factor -> power/const
    s = IntegralState.from_integrand((X + 1) ** 2)
    s = _step_by_target(s, (X + 1) ** 2, RuleID.ALG_EXPAND)
    s = _step_by_target(s, s.expr, RuleID.LINEARITY_SPLIT)
    s = _step_by_target(s, sp.Integral(2 * X, X), RuleID.CONSTANT_FACTOR_OUT)
    s = _step_by_target(s, sp.Integral(X**2, X), RuleID.INTEGRATE_POWER)
    s = _step_by_target(s, sp.Integral(X, X), RuleID.INTEGRATE_POWER)
    s = _step_by_target(s, sp.Integral(1, X), RuleID.INTEGRATE_CONST)
    assert s.is_solved is True
    assert verify_state(s) is True

    # 2. 2*x*cos(x**2) via constant_factor_out -> u_sub_chain
    s = IntegralState.from_integrand(2 * X * sp.cos(X**2))
    s = _step_by_target(s, s.expr, RuleID.CONSTANT_FACTOR_OUT)
    s = _step_by_target(s, sp.Integral(X * sp.cos(X**2), X), RuleID.U_SUB_CHAIN)
    assert s.is_solved is True
    assert verify_state(s) is True

    # 3. x*exp(x) via IBP_LIATE -> INTEGRATE_EXP
    s = IntegralState.from_integrand(X * sp.exp(X))
    s = _step_by_target(s, s.expr, RuleID.IBP_LIATE)
    s = _step_by_target(s, sp.Integral(sp.exp(X), X), RuleID.INTEGRATE_EXP)
    assert s.is_solved is True
    assert verify_state(s) is True

    # 4. log(x) via IBP_LIATE -> INTEGRATE_CONST
    s = IntegralState.from_integrand(sp.log(X))
    s = _step_by_target(s, s.expr, RuleID.IBP_LIATE)
    s = _step_by_target(s, sp.Integral(1, X), RuleID.INTEGRATE_CONST)
    assert s.is_solved is True
    assert verify_state(s) is True

    # 5. sin(x)**2 via TRIG_POWER_REDUCE -> LINEARITY_SPLIT -> factor/direct
    s = IntegralState.from_integrand(sp.sin(X) ** 2)
    s = _step_by_target(s, sp.sin(X) ** 2, RuleID.TRIG_POWER_REDUCE)
    s = _step_by_target(s, s.expr, RuleID.LINEARITY_SPLIT)
    s = _step_by_target(s, sp.Integral(-sp.cos(2 * X) / 2, X), RuleID.CONSTANT_FACTOR_OUT)
    s = _step_by_target(s, sp.Integral(sp.Rational(1, 2), X), RuleID.INTEGRATE_CONST)
    s = _step_by_target(s, sp.Integral(sp.cos(2 * X), X), RuleID.INTEGRATE_COS)
    assert s.is_solved is True
    assert verify_state(s) is True

    # 6. 1/(x**2 - 1) via ALG_APART -> LINEARITY_SPLIT -> CONSTANT_FACTOR_OUT -> INTEGRATE_RECIPROCAL
    s = IntegralState.from_integrand(1 / (X**2 - 1))
    s = _step_by_target(s, 1 / (X**2 - 1), RuleID.ALG_APART)
    s = _step_by_target(s, s.expr, RuleID.LINEARITY_SPLIT)
    s = _step_by_target(s, sp.Integral(sp.Rational(1, 2) / (X - 1), X), RuleID.CONSTANT_FACTOR_OUT)
    s = _step_by_target(s, sp.Integral(-sp.Rational(1, 2) / (X + 1), X), RuleID.CONSTANT_FACTOR_OUT)
    s = _step_by_target(s, sp.Integral(1 / (X - 1), X), RuleID.INTEGRATE_RECIPROCAL)
    s = _step_by_target(s, sp.Integral(1 / (X + 1), X), RuleID.INTEGRATE_RECIPROCAL)
    assert s.is_solved is True
    assert verify_state(s) is True

    # 7. x**2 * exp(x) via repeated IBP_LIATE
    s = IntegralState.from_integrand(X**2 * sp.exp(X))
    s = _step_by_target(s, s.expr, RuleID.IBP_LIATE)
    s = _step_by_target(s, sp.Integral(2 * X * sp.exp(X), X), RuleID.CONSTANT_FACTOR_OUT)
    s = _step_by_target(s, sp.Integral(X * sp.exp(X), X), RuleID.IBP_LIATE)
    s = _step_by_target(s, sp.Integral(sp.exp(X), X), RuleID.INTEGRATE_EXP)
    assert s.is_solved is True
    assert verify_state(s) is True

    # 8. tan(x)**2 via TRIG_PYTHAGOREAN -> LINEARITY_SPLIT -> INTEGRATE_INV_COS_SQ + INTEGRATE_CONST
    s = IntegralState.from_integrand(sp.tan(X) ** 2)
    s = _step_by_target(s, sp.tan(X) ** 2, RuleID.TRIG_PYTHAGOREAN)
    s = _step_by_target(s, s.expr, RuleID.LINEARITY_SPLIT)
    s = _step_by_target(s, sp.Integral(1 / sp.cos(X) ** 2, X), RuleID.INTEGRATE_INV_COS_SQ)
    s = _step_by_target(s, sp.Integral(-1, X), RuleID.INTEGRATE_CONST)
    assert s.is_solved is True
    assert verify_state(s) is True

    # 9. sin(2*x)*cos(x) via TRIG_PRODUCT_TO_SUM -> LINEARITY_SPLIT -> CONSTANT_FACTOR_OUT -> INTEGRATE_SIN
    s = IntegralState.from_integrand(sp.sin(2 * X) * sp.cos(X))
    s = _step_by_target(s, sp.sin(2 * X) * sp.cos(X), RuleID.TRIG_PRODUCT_TO_SUM)
    s = _step_by_target(s, s.expr, RuleID.LINEARITY_SPLIT)
    s = _step_by_target(s, sp.Integral(sp.sin(3 * X) / 2, X), RuleID.CONSTANT_FACTOR_OUT)
    s = _step_by_target(s, sp.Integral(sp.sin(X) / 2, X), RuleID.CONSTANT_FACTOR_OUT)
    s = _step_by_target(s, sp.Integral(sp.sin(3 * X), X), RuleID.INTEGRATE_SIN)
    s = _step_by_target(s, sp.Integral(sp.sin(X), X), RuleID.INTEGRATE_SIN)
    assert s.is_solved is True
    assert verify_state(s) is True

    # 10. 1/(x**2 + p0**2) directly via INTEGRATE_ATAN
    p0 = sp.Symbol("p0")
    s = IntegralState.from_integrand(1 / (X**2 + p0**2))
    s = _step_by_target(s, s.expr, RuleID.INTEGRATE_ATAN)
    assert s.is_solved is True
    assert verify_state(s) is True


@pytest.mark.parametrize(
    "integrand",
    [
        (X + 1) ** 2,
        2 * X * sp.cos(X**2),
        X * sp.exp(X),
        sp.log(X),
        sp.sin(X) ** 2,
        1 / (X**2 - 1),
        (X**2 - 1) / (X - 1),
        sp.exp(X) * sp.sin(X),
        3 * sp.tan(2 * X) + 1 / sp.cos(X) ** 2,
    ],
)
def test_rule_transitions_preserve_derivative_soundness(integrand: sp.Basic) -> None:
    s0 = IntegralState.from_integrand(integrand)
    actions = get_legal_actions(s0)
    assert actions

    for path, rid in actions:
        s1 = apply_rule(s0, path, rid)
        assert s1 is not None
        assert verify_antiderivative(s1.expr, integrand, var=X) or (
            s1.has_integrals and _derivatives_match(s0.expr, s1.expr)
        )


def _derivatives_match(old_expr: sp.Basic, new_expr: sp.Basic) -> bool:
    xr = sp.Symbol("x", real=True, nonzero=True)
    d_old = sp.diff(old_expr.subs(X, xr), xr)
    d_new = sp.diff(new_expr.subs(X, xr), xr)
    delta = d_old - d_new
    if delta == 0:
        return True
    # Fast numeric check first when no unevaluated Integral remains in delta;
    # otherwise simplify symbolically (or fall back to numeric spot-check for Abs/Piecewise).
    if not delta.has(sp.Integral):
        from env.verifier import _numeric_spot_check

        if _numeric_spot_check(d_new, d_old, xr):
            return True
    simp = sp.simplify(delta)
    if simp == 0:
        return True
    if not delta.has(sp.Integral):
        return False
    # Integral terms remain (e.g., IBP_SWAP introducing log(Abs(x - 1))):
    # differentiate the simplified delta check on non-Integral vs Integral parts via Piecewise fallback
    return isinstance(simp, sp.Piecewise) and simp.args[-1] == (0, True)
