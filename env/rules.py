"""Deterministic SymPy rewrite rule engine for symbolic integration.

Zero PyTorch imports and no calls to SymPy's built-in integrate() are allowed here.
"""

from __future__ import annotations

from enum import IntEnum

import sympy as sp

from env.state import IntegralState
from env.tokenizer import encode_expr
from env.verifier import verify_antiderivative

_INVALID_OUTPUT_NODES = (sp.nan, sp.zoo, sp.oo, -sp.oo)


class RuleID(IntEnum):
    """Discrete rewrite rule identifiers matching System 1 Choice head logits."""

    # Integral Decomposition
    LINEARITY_SPLIT = 0
    CONSTANT_FACTOR_OUT = 1

    # Direct Elementary Antiderivatives
    INTEGRATE_CONST = 2
    INTEGRATE_POWER = 3
    INTEGRATE_RECIPROCAL = 4
    INTEGRATE_EXP = 5
    INTEGRATE_SIN = 6
    INTEGRATE_COS = 7
    INTEGRATE_TAN = 8
    INTEGRATE_INV_COS_SQ = 9

    # Calculus Transformations
    U_SUB_CHAIN = 10
    IBP_LIATE = 11
    IBP_SWAP = 12

    # Algebraic & Trig Rewrites
    ALG_EXPAND = 13
    ALG_FACTOR = 14
    ALG_CANCEL = 15
    ALG_APART = 16
    TRIG_POWER_REDUCE = 17

    # Calculus 2 Extensions (v2)
    INTEGRATE_ATAN = 18
    INTEGRATE_ASIN = 19
    TRIG_PRODUCT_TO_SUM = 20
    TRIG_PYTHAGOREAN = 21


_INTEGRAL_RULES: frozenset[RuleID] = frozenset(
    {
        RuleID.LINEARITY_SPLIT,
        RuleID.CONSTANT_FACTOR_OUT,
        RuleID.INTEGRATE_CONST,
        RuleID.INTEGRATE_POWER,
        RuleID.INTEGRATE_RECIPROCAL,
        RuleID.INTEGRATE_EXP,
        RuleID.INTEGRATE_SIN,
        RuleID.INTEGRATE_COS,
        RuleID.INTEGRATE_TAN,
        RuleID.INTEGRATE_INV_COS_SQ,
        RuleID.U_SUB_CHAIN,
        RuleID.IBP_LIATE,
        RuleID.IBP_SWAP,
        RuleID.INTEGRATE_ATAN,
        RuleID.INTEGRATE_ASIN,
    }
)


def _get_subexpr_checked(
    expr: sp.Basic, ast_path: tuple[int, ...]
) -> tuple[sp.Basic, bool]:
    """Return (subexpr, inside_integral_limits) or raise IndexError on bad path."""
    cur: sp.Basic = expr
    inside_limits = False
    for child_idx in ast_path:
        if isinstance(cur, sp.Integral) and child_idx == 1:
            inside_limits = True
        if child_idx < 0 or child_idx >= len(cur.args):
            raise IndexError(f"Invalid AST path {ast_path} on {expr!r}")
        cur = cur.args[child_idx]
    return cur, inside_limits


def replace_at_path(
    expr: sp.Basic,
    ast_path: tuple[int, ...],
    new_subexpr: sp.Basic,
) -> sp.Basic:
    """Replace the sub-expression at ast_path and rebuild the expression tree."""
    if not ast_path:
        return new_subexpr

    idx = ast_path[0]
    if idx < 0 or idx >= len(expr.args):
        raise IndexError(f"AST child index {idx} out of range for {expr!r}")

    updated_child = replace_at_path(expr.args[idx], ast_path[1:], new_subexpr)
    new_args = list(expr.args)
    new_args[idx] = updated_child
    return expr.func(*new_args)


def _match_linear(expr: sp.Basic, var: sp.Symbol) -> tuple[sp.Basic, sp.Basic] | None:
    """Match a*var + b with a != 0 and a, b free of var."""
    if not expr.has(var):
        return None
    expanded = sp.expand(expr)
    b, ax = expanded.as_independent(var, as_Add=True)
    a, x_part = ax.as_independent(var, as_Mul=True)
    if x_part == var and not a.has(var) and not b.has(var) and a != 0:
        return a, b
    return None


def _extract_indefinite_integral(
    node: sp.Basic, expected_var: sp.Symbol
) -> tuple[sp.Basic, sp.Tuple] | None:
    """Return (integrand, var_tuple) if node is an indefinite Integral in expected_var."""
    if not isinstance(node, sp.Integral):
        return None
    integrand, var_tuple = node.args
    if not isinstance(var_tuple, sp.Tuple) or len(var_tuple) != 1:
        return None
    if var_tuple[0] != expected_var:
        return None
    return integrand, var_tuple


def _positive_sqrt(expr: sp.Basic) -> sp.Basic | None:
    """Return symbolic positive square root for positive numbers or squared symbols."""
    factors = expr.args if isinstance(expr, sp.Mul) else (expr,)
    sqrt_parts: list[sp.Basic] = []
    for fac in factors:
        if fac.is_number:
            if not (fac.is_real and fac > 0):
                return None
            sqrt_parts.append(sp.sqrt(fac))
        elif (
            isinstance(fac, sp.Pow)
            and isinstance(fac.exp, sp.Integer)
            and int(fac.exp) >= 2
            and int(fac.exp) % 2 == 0
        ):
            power = int(fac.exp) // 2
            sqrt_parts.append(fac.base if power == 1 else fac.base**power)
        else:
            return None
    return sp.Mul(*sqrt_parts)


def _apply_direct_elementary(
    integrand: sp.Basic, var: sp.Symbol, rule_id: RuleID
) -> sp.Basic | None:
    """Apply one of the direct elementary antiderivative rules (Rules 2-9, 18-19)."""
    if rule_id == RuleID.INTEGRATE_CONST:
        return integrand * var if not integrand.has(var) else None

    if rule_id == RuleID.INTEGRATE_POWER:
        if integrand == var:
            return var**2 / 2
        if isinstance(integrand, sp.Pow) and integrand.base == var:
            n = integrand.exp
            if not n.has(var) and n != -1 and sp.simplify(n + 1) != 0:
                return var ** (n + 1) / (n + 1)
        return None

    if rule_id == RuleID.INTEGRATE_RECIPROCAL:
        if isinstance(integrand, sp.Pow) and integrand.exp == -1:
            lin = _match_linear(integrand.base, var)
            if lin is not None:
                a, _ = lin
                return sp.log(sp.Abs(integrand.base)) / a
        return None

    if rule_id == RuleID.INTEGRATE_EXP and integrand.func is sp.exp:
        lin = _match_linear(integrand.args[0], var)
        if lin is not None:
            a, _ = lin
            return sp.exp(integrand.args[0]) / a
        return None

    if rule_id == RuleID.INTEGRATE_SIN and integrand.func is sp.sin:
        lin = _match_linear(integrand.args[0], var)
        if lin is not None:
            a, _ = lin
            return -sp.cos(integrand.args[0]) / a
        return None

    if rule_id == RuleID.INTEGRATE_COS and integrand.func is sp.cos:
        lin = _match_linear(integrand.args[0], var)
        if lin is not None:
            a, _ = lin
            return sp.sin(integrand.args[0]) / a
        return None

    if rule_id == RuleID.INTEGRATE_TAN and integrand.func is sp.tan:
        lin = _match_linear(integrand.args[0], var)
        if lin is not None:
            a, _ = lin
            return -sp.log(sp.Abs(sp.cos(integrand.args[0]))) / a
        return None

    if (
        rule_id == RuleID.INTEGRATE_INV_COS_SQ
        and isinstance(integrand, sp.Pow)
        and integrand.exp == -2
        and integrand.base.func is sp.cos
    ):
        lin = _match_linear(integrand.base.args[0], var)
        if lin is not None:
            a, _ = lin
            return sp.tan(integrand.base.args[0]) / a
        return None

    if (
        rule_id == RuleID.INTEGRATE_ATAN
        and isinstance(integrand, sp.Pow)
        and integrand.exp == -1
    ):
        expanded = sp.expand(integrand.base)
        b, quad = expanded.as_independent(var, as_Add=True)
        a, x_pow = quad.as_independent(var, as_Mul=True)
        if x_pow == var**2 and not a.has(var) and not b.has(var):
            sa = _positive_sqrt(a)
            sb = _positive_sqrt(b)
            if sa is not None and sb is not None:
                return sp.atan(var * sa / sb) / (sa * sb)
        return None

    if (
        rule_id == RuleID.INTEGRATE_ASIN
        and isinstance(integrand, sp.Pow)
        and integrand.exp == sp.Rational(-1, 2)
    ):
        inner = sp.expand(integrand.base)
        a, quad = inner.as_independent(var, as_Add=True)
        neg_b, x_pow = quad.as_independent(var, as_Mul=True)
        if x_pow == var**2 and not a.has(var) and not neg_b.has(var):
            sa = _positive_sqrt(a)
            sb = _positive_sqrt(-neg_b)
            if sa is not None and sb is not None:
                return sp.asin(var * sb / sa) / sb
        return None

    return None


_DIRECT_RULE_IDS: tuple[RuleID, ...] = (
    RuleID.INTEGRATE_CONST,
    RuleID.INTEGRATE_POWER,
    RuleID.INTEGRATE_RECIPROCAL,
    RuleID.INTEGRATE_EXP,
    RuleID.INTEGRATE_SIN,
    RuleID.INTEGRATE_COS,
    RuleID.INTEGRATE_TAN,
    RuleID.INTEGRATE_INV_COS_SQ,
    RuleID.INTEGRATE_ATAN,
    RuleID.INTEGRATE_ASIN,
)


def _integrate_direct(expr: sp.Basic, var: sp.Symbol) -> sp.Basic | None:
    """Compute elementary antiderivative for IBP v without calling sympy.integrate."""
    if isinstance(expr, sp.Add):
        parts = [_integrate_direct(term, var) for term in expr.args]
        return sp.Add(*parts) if all(p is not None for p in parts) else None

    const, rest = expr.as_independent(var, as_Mul=True)
    if const != 1 and rest != 1 and not const.has(var):
        inner = _integrate_direct(rest, var)
        return const * inner if inner is not None else None

    for rid in _DIRECT_RULE_IDS:
        res = _apply_direct_elementary(expr, var, rid)
        if res is not None:
            return res
    return None


def _match_elementary_u(expr: sp.Basic, u: sp.Symbol) -> sp.Basic | None:
    """Match c * f(u) where f(u) is an elementary non-constant form, returning c * F(u)."""
    const, f_part = expr.as_independent(u, as_Mul=True)
    if const.has(u) or not f_part.has(u):
        return None

    antideriv: sp.Basic | None = None
    if f_part == u:
        antideriv = u**2 / 2
    elif isinstance(f_part, sp.Pow):
        if f_part.base == u and not f_part.exp.has(u):
            n = f_part.exp
            if n == -1:
                antideriv = sp.log(sp.Abs(u))
            elif sp.simplify(n + 1) != 0:
                antideriv = u ** (n + 1) / (n + 1)
        elif f_part.exp == -2 and f_part.base.func is sp.cos and f_part.base.args[0] == u:
            antideriv = sp.tan(u)
    elif f_part.func is sp.exp and f_part.args[0] == u:
        antideriv = sp.exp(u)
    elif f_part.func is sp.sin and f_part.args[0] == u:
        antideriv = -sp.cos(u)
    elif f_part.func is sp.cos and f_part.args[0] == u:
        antideriv = sp.sin(u)
    elif f_part.func is sp.tan and f_part.args[0] == u:
        antideriv = -sp.log(sp.Abs(sp.cos(u)))

    return const * antideriv if antideriv is not None else None


def _collect_usub_candidates(integrand: sp.Basic, var: sp.Symbol) -> list[sp.Basic]:
    """Collect non-trivial inner substitution candidates g(x) from integrand AST."""
    seen: set[sp.Basic] = set()
    candidates: list[sp.Basic] = []

    def _add(cand: sp.Basic) -> None:
        if cand != var and cand.has(var) and cand not in seen:
            seen.add(cand)
            candidates.append(cand)

    for node in sp.preorder_traversal(integrand):
        if node.func in (sp.sin, sp.cos, sp.tan, sp.exp, sp.log, sp.Abs):
            _add(node.args[0])
            _add(node)
        elif isinstance(node, sp.Pow) and not node.exp.has(var):
            _add(node.base)
            if node.base.func is sp.cos and node.exp == -2:
                _add(node.base.args[0])
    return candidates


def _apply_u_sub_chain(integrand: sp.Basic, var: sp.Symbol) -> sp.Basic | None:
    """Match Integral(c * f(g(x)) * g'(x), x) and emit c * F(g(x))."""
    if not integrand.has(var):
        return None

    u_sym = sp.Dummy("u_sub")
    for g in _collect_usub_candidates(integrand, var):
        dg = sp.diff(g, var)
        if dg == 0:
            continue
        for ratio in (integrand / dg, sp.cancel(integrand / dg)):
            sub = ratio.subs(g, u_sym)
            if sub.has(var):
                continue
            antideriv_u = _match_elementary_u(sub, u_sym)
            if antideriv_u is None:
                continue
            result = antideriv_u.subs(u_sym, g)
            if not result.has(u_sym):
                return result
    return None


def _liate_priority(factor: sp.Basic) -> tuple[int, str]:
    """Return LIATE priority (Log > InvTrig > Algebraic > Trig > Exp) with tie-breaker."""
    if factor.has(sp.log):
        rank = 5
    elif factor.has(sp.atan, sp.asin, sp.acos, sp.acot, sp.asec, sp.acsc):
        rank = 4
    elif not factor.has(sp.sin, sp.cos, sp.tan, sp.exp):
        rank = 3
    elif factor.has(sp.sin, sp.cos, sp.tan) and not factor.has(sp.exp):
        rank = 2
    elif factor.has(sp.exp):
        rank = 1
    else:
        rank = 0
    return (rank, sp.srepr(factor))


def _apply_ibp(
    integrand: sp.Basic,
    var_tuple: sp.Tuple,
    var: sp.Symbol,
    *,
    swap: bool,
) -> sp.Basic | None:
    """Apply integration by parts using LIATE ordering (or swapped top two factors)."""
    if not integrand.has(var) or isinstance(integrand, sp.Add):
        return None

    const, var_part = integrand.as_independent(var, as_Mul=True)
    if var_part == 1:
        return None

    factors = list(var_part.args) if isinstance(var_part, sp.Mul) else [var_part]
    factors.sort(key=_liate_priority, reverse=True)

    candidate_splits: list[tuple[sp.Basic, sp.Basic]] = []
    if len(factors) == 1:
        if (
            not swap
            and factors[0].has(sp.log, sp.atan, sp.asin, sp.acos)
            and _integrate_direct(factors[0], var) is None
        ):
            candidate_splits.append((const * factors[0], sp.Integer(1)))
    else:
        if swap:
            u_fac = factors[1]
            rest_factors = [factors[0]] + factors[2:]
            candidate_splits.append((const * u_fac, sp.Mul(*rest_factors)))
        else:
            candidate_splits.append((const * factors[0], sp.Mul(*factors[1:])))
            if len(factors) > 2:
                candidate_splits.append(
                    (const * sp.Mul(*factors[:-1]), factors[-1])
                )

    for u, dv in candidate_splits:
        v = _integrate_direct(dv, var)
        if v is None:
            continue
        du = sp.diff(u, var)
        return u * v - sp.Integral(v * du, var_tuple)
    return None


def _reduce_even_trig_power(node: sp.Pow) -> sp.Basic | None:
    """Rewrite sin(A)**(2k) or cos(A)**(2k) into half-angle cos(2*A) form."""
    if not (isinstance(node.exp, sp.Integer) and int(node.exp) >= 2 and int(node.exp) % 2 == 0):
        return None
    base = node.base
    k = int(node.exp) // 2
    if base.func is sp.sin:
        reduced = (1 - sp.cos(2 * base.args[0])) / 2
        return reduced**k
    if base.func is sp.cos:
        reduced = (1 + sp.cos(2 * base.args[0])) / 2
        return reduced**k
    return None


def _apply_trig_power_reduce(subexpr: sp.Basic) -> sp.Basic | None:
    """Apply power reduction to sin(A)**(2k) / cos(A)**(2k) nodes or Mul factors."""
    if isinstance(subexpr, sp.Pow):
        return _reduce_even_trig_power(subexpr)

    if isinstance(subexpr, sp.Mul):
        changed = False
        new_args: list[sp.Basic] = []
        for arg in subexpr.args:
            reduced = _reduce_even_trig_power(arg) if isinstance(arg, sp.Pow) else None
            if reduced is not None:
                new_args.append(reduced)
                changed = True
            else:
                new_args.append(arg)
        if changed:
            return sp.Mul(*new_args)
    return None


def _apply_integral_rule(
    node: sp.Basic, var: sp.Symbol, rule_id: RuleID
) -> sp.Basic | None:
    """Dispatch integral rules (0-12) on an indefinite Integral node."""
    extracted = _extract_indefinite_integral(node, var)
    if extracted is None:
        return None
    integrand, var_tuple = extracted

    if rule_id == RuleID.LINEARITY_SPLIT:
        if isinstance(integrand, sp.Add):
            return sp.Add(*(sp.Integral(term, var_tuple) for term in integrand.args))
        return None

    if rule_id == RuleID.CONSTANT_FACTOR_OUT:
        const, rest = integrand.as_independent(var, as_Mul=True)
        if const != 1 and rest != 1 and not const.has(var):
            return const * sp.Integral(rest, var_tuple)
        return None

    if rule_id in _DIRECT_RULE_IDS:
        return _apply_direct_elementary(integrand, var, rule_id)

    if rule_id == RuleID.U_SUB_CHAIN:
        return _apply_u_sub_chain(integrand, var)

    if rule_id == RuleID.IBP_LIATE:
        return _apply_ibp(integrand, var_tuple, var, swap=False)

    if rule_id == RuleID.IBP_SWAP:
        return _apply_ibp(integrand, var_tuple, var, swap=True)

    return None


def _apply_trig_product_to_sum(subexpr: sp.Basic) -> sp.Basic | None:
    """Rewrite sin(A)*cos(B), sin(A)*sin(B), cos(A)*cos(B) (A != B) into half-angle sums."""
    if not isinstance(subexpr, sp.Mul):
        return None

    args = list(subexpr.args)
    trig_indices = [
        idx for idx, arg in enumerate(args) if arg.func in (sp.sin, sp.cos)
    ]
    for pos_i, i in enumerate(trig_indices):
        fi = args[i]
        arg_a = fi.args[0]
        for j in trig_indices[pos_i + 1 :]:
            fj = args[j]
            arg_b = fj.args[0]
            if arg_a == arg_b:
                continue

            if fi.func is sp.sin and fj.func is sp.cos:
                combined = (sp.sin(arg_a + arg_b) + sp.sin(arg_a - arg_b)) / 2
            elif fi.func is sp.cos and fj.func is sp.sin:
                combined = (sp.sin(arg_b + arg_a) + sp.sin(arg_b - arg_a)) / 2
            elif fi.func is sp.sin and fj.func is sp.sin:
                combined = (sp.cos(arg_a - arg_b) - sp.cos(arg_a + arg_b)) / 2
            else:
                combined = (sp.cos(arg_a - arg_b) + sp.cos(arg_a + arg_b)) / 2

            rest = [arg for k, arg in enumerate(args) if k not in (i, j)]
            return sp.Mul(*rest, combined) if rest else combined
    return None


def _extract_trig_sq_term(
    term: sp.Basic,
) -> tuple[type[sp.Basic], sp.Basic, sp.Basic] | None:
    """Match coeff * sin(A)**2 or coeff * cos(A)**2, returning (func, A, coeff)."""
    if isinstance(term, sp.Pow):
        coeff: sp.Basic = sp.Integer(1)
        pow_node = term
    elif isinstance(term, sp.Mul):
        pow_nodes = [
            a
            for a in term.args
            if isinstance(a, sp.Pow)
            and a.base.func in (sp.sin, sp.cos)
            and isinstance(a.exp, sp.Integer)
            and int(a.exp) == 2
        ]
        if len(pow_nodes) != 1:
            return None
        pow_node = pow_nodes[0]
        others = [a for a in term.args if a is not pow_node]
        coeff = sp.Mul(*others) if others else sp.Integer(1)
    else:
        return None

    if (
        isinstance(pow_node, sp.Pow)
        and pow_node.base.func in (sp.sin, sp.cos)
        and isinstance(pow_node.exp, sp.Integer)
        and int(pow_node.exp) == 2
    ):
        return pow_node.base.func, pow_node.base.args[0], coeff
    return None


def _apply_trig_pythagorean(subexpr: sp.Basic) -> sp.Basic | None:
    """Rewrite tan(A)**2 -> 1/cos(A)**2 - 1 and sin(A)**2 + cos(A)**2 -> 1."""
    if (
        isinstance(subexpr, sp.Pow)
        and subexpr.base.func is sp.tan
        and isinstance(subexpr.exp, sp.Integer)
        and int(subexpr.exp) == 2
    ):
        arg = subexpr.base.args[0]
        return 1 / sp.cos(arg) ** 2 - 1

    if isinstance(subexpr, sp.Add):
        args = list(subexpr.args)
        seen_sin: dict[sp.Basic, tuple[int, sp.Basic]] = {}
        seen_cos: dict[sp.Basic, tuple[int, sp.Basic]] = {}
        for idx, term in enumerate(args):
            matched = _extract_trig_sq_term(term)
            if matched is None:
                continue
            func, inner_arg, coeff = matched
            if func is sp.sin:
                if inner_arg in seen_cos and seen_cos[inner_arg][1] == coeff:
                    j, _ = seen_cos[inner_arg]
                    rest = [t for k, t in enumerate(args) if k not in (idx, j)]
                    return sp.Add(coeff, *rest)
                seen_sin[inner_arg] = (idx, coeff)
            else:
                if inner_arg in seen_sin and seen_sin[inner_arg][1] == coeff:
                    j, _ = seen_sin[inner_arg]
                    rest = [t for k, t in enumerate(args) if k not in (idx, j)]
                    return sp.Add(coeff, *rest)
                seen_cos[inner_arg] = (idx, coeff)
    return None


def _apply_algebraic_rule(
    subexpr: sp.Basic, var: sp.Symbol, rule_id: RuleID
) -> sp.Basic | None:
    """Dispatch algebraic and trig rewrites (13-17, 20-21) on non-Integral nodes."""
    if isinstance(subexpr, (sp.Integral, sp.Tuple)) or not subexpr.args:
        return None

    if rule_id == RuleID.ALG_EXPAND:
        return sp.expand(subexpr)
    if rule_id == RuleID.ALG_FACTOR:
        return sp.factor(subexpr)
    if rule_id == RuleID.ALG_CANCEL:
        return sp.cancel(subexpr)
    if rule_id == RuleID.ALG_APART:
        if subexpr.has(var) and not subexpr.has(sp.Integral) and subexpr.is_rational_function(var):
            return sp.apart(subexpr, var)
        return None
    if rule_id == RuleID.TRIG_POWER_REDUCE:
        return _apply_trig_power_reduce(subexpr)
    if rule_id == RuleID.TRIG_PRODUCT_TO_SUM:
        return _apply_trig_product_to_sum(subexpr)
    if rule_id == RuleID.TRIG_PYTHAGOREAN:
        return _apply_trig_pythagorean(subexpr)
    return None


def apply_rule(
    state: IntegralState,
    ast_path: tuple[int, ...],
    rule_id: int | RuleID,
) -> IntegralState | None:
    """Apply rule_id at ast_path on state, returning a new IntegralState or None."""
    if state.is_terminal:
        return None

    try:
        rid = RuleID(int(rule_id))
    except ValueError:
        return None

    try:
        subexpr, inside_limits = _get_subexpr_checked(state.expr, ast_path)
    except IndexError:
        return None

    if inside_limits:
        return None

    if rid in _INTEGRAL_RULES:
        new_subexpr = _apply_integral_rule(subexpr, state.var, rid)
    else:
        new_subexpr = _apply_algebraic_rule(subexpr, state.var, rid)

    if new_subexpr is None or new_subexpr.has(*_INVALID_OUTPUT_NODES):
        return None

    try:
        new_expr = replace_at_path(state.expr, ast_path, new_subexpr)
    except (IndexError, ValueError):
        return None

    if new_expr == state.expr or new_expr.has(*_INVALID_OUTPUT_NODES):
        return None

    is_solved = False
    if not new_expr.has(sp.Integral):
        if not verify_antiderivative(new_expr, state.target_integrand, state.var):
            return None
        is_solved = True

    return state.next_state(
        new_expr,
        action=(ast_path, int(rid)),
        is_solved=is_solved,
    )


def get_legal_actions(
    state: IntegralState,
) -> list[tuple[tuple[int, ...], RuleID]]:
    """Scan tokenized AST nodes and return all valid (ast_path, RuleID) transitions."""
    if state.is_terminal:
        return []

    tokenized = encode_expr(state.expr)
    actions: list[tuple[tuple[int, ...], RuleID]] = []

    for ref in tokenized.node_refs:
        if ref is None:
            continue
        # Synthetic Rational child paths point inside atomic Rationals (args == ()).
        if not ref.expr.args and isinstance(ref.expr, sp.Integer) and ref.path:
            try:
                _get_subexpr_checked(state.expr, ref.path)
            except IndexError:
                continue

        candidate_rules = (
            tuple(rid for rid in RuleID if rid in _INTEGRAL_RULES)
            if isinstance(ref.expr, sp.Integral)
            else tuple(rid for rid in RuleID if rid not in _INTEGRAL_RULES)
        )
        for rid in candidate_rules:
            if apply_rule(state, ref.path, rid) is not None:
                actions.append((ref.path, rid))

    return actions
