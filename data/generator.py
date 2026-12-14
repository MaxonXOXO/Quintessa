"""Reverse-curriculum symbolic integration problem generator and BFS solver.

Pure Python/SymPy/NumPy only (zero PyTorch imports).
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq

import numpy as np
import sympy as sp

from env.rules import apply_rule, get_legal_actions
from env.state import IntegralState
from env.tokenizer import DEFAULT_VOCAB, encode_expr
from env.verifier import verify_antiderivative

MAX_TOKEN_LEN = 96
MAX_TOKEN_LEN_TIER4 = 128
_NONZERO_COEFFS: tuple[int, ...] = (-4, -3, -2, -1, 1, 2, 3, 4)
_POS_COEFFS: tuple[int, ...] = (1, 2, 3, 4)
_SMALL_CONSTS: tuple[int, ...] = (-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5)


@dataclass(frozen=True)
class GeneratedProblem:
    """Immutable generated symbolic integration problem with verified reference."""

    integrand: sp.Basic
    reference_antiderivative: sp.Basic
    tier: int
    canonical_key: str


class ProblemGenerator:
    """Deterministic curriculum generator across Tiers 1, 2, and 3."""

    def __init__(self, seed: int = 42, var: sp.Symbol | None = None) -> None:
        self._rng = np.random.default_rng(seed)
        self.var = var if var is not None else sp.Symbol("x")

    def _choice(self, choices: tuple[int, ...]) -> int:
        idx = int(self._rng.integers(0, len(choices)))
        return choices[idx]

    def _rand_linear(self, nonzero_b: bool = False) -> sp.Basic:
        a = self._choice(_NONZERO_COEFFS)
        b_pool = _NONZERO_COEFFS if nonzero_b else _SMALL_CONSTS
        b = self._choice(b_pool)
        return a * self.var + b

    def _tier1_pair(self) -> tuple[sp.Basic, sp.Basic]:
        x = self.var
        kind = int(self._rng.integers(0, 8))

        if kind == 0:  # polynomial via F(x) -> diff
            coeffs = [self._choice(_SMALL_CONSTS) for _ in range(3)]
            coeffs[int(self._rng.integers(0, 3))] = self._choice(_NONZERO_COEFFS)
            ref = coeffs[0] * x + coeffs[1] * x**2 / 2 + coeffs[2] * x**3 / 3
            return sp.diff(ref, x), ref

        if kind == 1:  # constant multiple of power
            c = self._choice(_NONZERO_COEFFS)
            p = self._choice((1, 2, 3, 4))
            ref = sp.Rational(c, p + 1) * x ** (p + 1)
            return c * x**p, ref

        if kind == 2:  # sin(a*x + b)
            lin = self._rand_linear()
            a = sp.diff(lin, x)
            c = self._choice((1, 2, 3, -1, -2))
            return c * sp.sin(lin), -c * sp.cos(lin) / a

        if kind == 3:  # cos(a*x + b)
            lin = self._rand_linear()
            a = sp.diff(lin, x)
            c = self._choice((1, 2, 3, -1, -2))
            return c * sp.cos(lin), c * sp.sin(lin) / a

        if kind == 4:  # exp(a*x + b)
            lin = self._rand_linear()
            a = sp.diff(lin, x)
            c = self._choice((1, 2, 3, -1, -2))
            return c * sp.exp(lin), c * sp.exp(lin) / a

        if kind == 5:  # 1 / (a*x + b)
            lin = self._rand_linear()
            a = sp.diff(lin, x)
            return 1 / lin, sp.log(sp.Abs(lin)) / a

        if kind == 6:  # tan(a*x + b)
            lin = self._rand_linear()
            a = sp.diff(lin, x)
            return sp.tan(lin), -sp.log(sp.Abs(sp.cos(lin))) / a

        # kind == 7: 1 / cos(a*x + b)**2
        lin = self._rand_linear()
        a = sp.diff(lin, x)
        return 1 / sp.cos(lin) ** 2, sp.tan(lin) / a

    def _tier2_pair(self) -> tuple[sp.Basic, sp.Basic]:
        x = self.var
        kind = int(self._rng.integers(0, 6))

        if kind == 0:  # linear combination of Tier 1 terms
            f1, r1 = self._tier1_pair()
            f2, r2 = self._tier1_pair()
            return f1 + f2, r1 + r2

        if kind == 1:  # expanded (a*x + b)**2
            a = self._choice((-3, -2, -1, 1, 2, 3))
            b = self._choice((-3, -2, -1, 1, 2, 3))
            lin = a * x + b
            ref = lin**3 / (3 * a)
            return sp.expand(lin**2), ref

        a = self._choice(_POS_COEFFS)
        b = self._choice((-3, -2, -1, 1, 2, 3))
        inner = a * x**2 + b

        if kind == 2:  # sin(a*x**2 + b) -> diff
            ref = sp.sin(inner)
            return sp.diff(ref, x), ref

        if kind == 3:  # exp(a*x**2 + b) -> diff
            ref = sp.exp(inner)
            return sp.diff(ref, x), ref

        if kind == 4:  # log(Abs(a*x**2 + b)) with positive inner for clean rational integrand
            pos_inner = a * x**2 + self._choice(_POS_COEFFS)
            ref = sp.log(sp.Abs(pos_inner))
            return sp.diff(sp.log(pos_inner), x), ref

        # kind == 5: (a*x**2 + b)**n -> diff
        n = self._choice((2, 3, 4))
        ref = inner**n
        return sp.diff(ref, x), ref

    def _tier3_pair(self) -> tuple[sp.Basic, sp.Basic]:
        x = self.var
        kind = int(self._rng.integers(0, 7))
        a = self._choice((-3, -2, -1, 1, 2, 3))

        if kind == 0:  # x * exp(a*x)
            ref = (a * x - 1) * sp.exp(a * x) / (a**2)
            return x * sp.exp(a * x), ref

        if kind == 1:  # x * sin(a*x)
            ref = (sp.sin(a * x) - a * x * sp.cos(a * x)) / (a**2)
            return x * sp.sin(a * x), ref

        if kind == 2:  # x * cos(a*x)
            ref = (sp.cos(a * x) + a * x * sp.sin(a * x)) / (a**2)
            return x * sp.cos(a * x), ref

        if kind == 3:  # log(a*x + b) with a > 0 so real domain is nonempty
            a_pos = self._choice((1, 2, 3))
            b = self._choice((-3, -2, -1, 0, 1, 2, 3))
            lin = a_pos * x + b
            ref = lin * sp.log(lin) / a_pos - x
            return sp.log(lin), ref

        if kind == 4:  # sin(a*x)**2
            a_pos = self._choice((1, 2, 3))
            ref = x / 2 - sp.sin(2 * a_pos * x) / (4 * a_pos)
            return sp.sin(a_pos * x) ** 2, ref

        if kind == 5:  # cos(a*x)**2
            a_pos = self._choice((1, 2, 3))
            ref = x / 2 + sp.sin(2 * a_pos * x) / (4 * a_pos)
            return sp.cos(a_pos * x) ** 2, ref

        # kind == 6: 1 / ((x - r1)*(x - r2)) expanded so ALG_APART is required
        r1 = self._choice((-4, -3, -2, -1, 0, 1, 2, 3, 4))
        r2 = r1
        while r2 == r1:
            r2 = self._choice((-4, -3, -2, -1, 0, 1, 2, 3, 4))
        denom = sp.expand((x - r1) * (x - r2))
        integrand = sp.together(1 / denom)
        ref = (sp.log(sp.Abs(x - r1)) - sp.log(sp.Abs(x - r2))) / (r1 - r2)
        return integrand, ref

    def _tier4_pair(self) -> tuple[sp.Basic, sp.Basic]:
        x = self.var
        p0 = sp.Symbol("p0")
        p1 = sp.Symbol("p1")
        kind = int(self._rng.integers(0, 11))

        if kind == 0:  # Repeated ILATE: x**2 * exp(a*x)
            a = self._choice((-2, -1, 1, 2))
            ref = (a**2 * x**2 - 2 * a * x + 2) * sp.exp(a * x) / (a**3)
            return x**2 * sp.exp(a * x), ref

        if kind == 1:  # Repeated ILATE: x**2 * sin(a*x)
            a = self._choice((-2, -1, 1, 2))
            ref = (
                -(a**2) * x**2 * sp.cos(a * x) + 2 * a * x * sp.sin(a * x) + 2 * sp.cos(a * x)
            ) / (a**3)
            return x**2 * sp.sin(a * x), ref

        if kind == 2:  # Repeated ILATE: x**2 * cos(a*x)
            a = self._choice((-2, -1, 1, 2))
            ref = (
                a**2 * x**2 * sp.sin(a * x) + 2 * a * x * sp.cos(a * x) - 2 * sp.sin(a * x)
            ) / (a**3)
            return x**2 * sp.cos(a * x), ref

        if kind == 3:  # tan(a*x)**2 + 1 / (x**2 + b**2)
            a = self._choice((1, 2))
            b = self._choice((1, 2, 3))
            ref = sp.tan(a * x) / a - x + sp.atan(x / b) / b
            return sp.tan(a * x) ** 2 + 1 / (x**2 + b**2), ref

        if kind == 4:  # sin(a*x)*cos(b*x) + x*exp(c*x), a != b
            a = self._choice((1, 2, 3))
            b = a
            while b == a:
                b = self._choice((1, 2, 3))
            c = self._choice((-2, -1, 1, 2))
            ref_trig = -sp.cos((a + b) * x) / (2 * (a + b)) - sp.cos((a - b) * x) / (
                2 * (a - b)
            )
            ref_ibp = (c * x - 1) * sp.exp(c * x) / (c**2)
            return sp.sin(a * x) * sp.cos(b * x) + x * sp.exp(c * x), ref_trig + ref_ibp

        if kind == 5:  # 1/sqrt(a**2 - x**2) + sin(b*x)**2
            a = self._choice((1, 2, 3))
            b = self._choice((1, 2))
            ref = sp.asin(x / a) + x / 2 - sp.sin(2 * b * x) / (4 * b)
            return 1 / sp.sqrt(a**2 - x**2) + sp.sin(b * x) ** 2, ref

        if kind == 6:  # Compound: partial fractions + u-sub or IBP
            r1 = self._choice((-3, -2, -1, 0, 1, 2, 3))
            r2 = r1
            while r2 == r1:
                r2 = self._choice((-3, -2, -1, 0, 1, 2, 3))
            c = self._choice((-2, -1, 1, 2))
            frac = sp.together(1 / sp.expand((x - r1) * (x - r2)))
            ref_frac = (sp.log(sp.Abs(x - r1)) - sp.log(sp.Abs(x - r2))) / (r1 - r2)
            if int(self._rng.integers(0, 2)) == 0:
                return frac + 2 * c * x * sp.cos(c * x**2), ref_frac + sp.sin(c * x**2)
            ref_ibp = (c * x - 1) * sp.exp(c * x) / (c**2)
            return frac + x * sp.exp(c * x), ref_frac + ref_ibp

        if kind == 7:  # Symbolic parameter IBP: x * exp(p0*x)
            ref = (p0 * x - 1) * sp.exp(p0 * x) / (p0**2)
            return x * sp.exp(p0 * x), ref

        if kind == 8:  # Symbolic parameter trig power: sin(p0*x)**2
            ref = x / 2 - sp.sin(2 * p0 * x) / (4 * p0)
            return sp.sin(p0 * x) ** 2, ref

        if kind == 9:  # Symbolic parameter atan: 1 / (x**2 + p0**2)
            return 1 / (x**2 + p0**2), sp.atan(x / p0) / p0

        # kind == 10: Symbolic parameter u-sub: p0 * x * cos(p1 * x**2)
        return p0 * x * sp.cos(p1 * x**2), p0 * sp.sin(p1 * x**2) / (2 * p1)

    def _is_valid_problem(
        self, integrand: sp.Basic, reference: sp.Basic, max_tokens: int = MAX_TOKEN_LEN
    ) -> bool:
        if integrand == 0 or sp.simplify(integrand) == 0:
            return False

        tok = encode_expr(integrand)
        if len(tok) > max_tokens or DEFAULT_VOCAB.unk_id in tok.token_ids:
            return False

        ref_tok = encode_expr(reference)
        if DEFAULT_VOCAB.unk_id in ref_tok.token_ids:
            return False

        return verify_antiderivative(reference, integrand, var=self.var)

    def generate_one(self, tier: int) -> GeneratedProblem:
        """Generate a single filtered, verified problem for tier in {1, 2, 3, 4}."""
        if tier not in (1, 2, 3, 4):
            raise ValueError(f"tier must be 1, 2, 3, or 4, got {tier}")

        pair_fn = {
            1: self._tier1_pair,
            2: self._tier2_pair,
            3: self._tier3_pair,
            4: self._tier4_pair,
        }[tier]
        max_tokens = MAX_TOKEN_LEN_TIER4 if tier == 4 else MAX_TOKEN_LEN

        for _ in range(100):
            integrand, ref = pair_fn()
            if self._is_valid_problem(integrand, ref, max_tokens=max_tokens):
                return GeneratedProblem(
                    integrand=integrand,
                    reference_antiderivative=ref,
                    tier=tier,
                    canonical_key=sp.srepr(integrand),
                )

        raise RuntimeError(f"Failed to generate valid tier-{tier} problem within 100 attempts")

    def generate_batch(self, n: int, tier: int) -> list[GeneratedProblem]:
        """Generate a batch of n problems for the specified curriculum tier."""
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        return [self.generate_one(tier) for _ in range(n)]


def _priority_key(
    state: IntegralState, tie_breaker: int
) -> tuple[int, int, int, int, int]:
    """Compute best-first search priority favoring simpler remaining integrals."""
    integrals = [
        node for node in sp.preorder_traversal(state.expr) if isinstance(node, sp.Integral)
    ]
    max_int_len = max((len(encode_expr(node)) for node in integrals), default=0)
    token_len = len(encode_expr(state.expr))
    return (
        max_int_len + 2 * state.step_count,
        len(integrals),
        token_len,
        state.step_count,
        tie_breaker,
    )


def solve_with_bfs(
    integrand: sp.Basic,
    max_depth: int = 5,
    max_expansions: int = 120,
    var: sp.Symbol | None = None,
) -> IntegralState | None:
    """Search for an exact step-by-step solve using env rules and BFS/best-first."""
    if max_depth < 1 or max_expansions < 1:
        return None

    root = IntegralState.from_integrand(integrand, var=var, max_steps=max_depth)
    visited: set[str] = {root.canonical_key}
    counter = 0
    heap: list[tuple[tuple[int, int, int, int, int], IntegralState]] = [
        (_priority_key(root, counter), root)
    ]

    expansions = 0
    while heap and expansions < max_expansions:
        _, state = heapq.heappop(heap)
        if state.is_solved:
            return state
        if state.step_count >= max_depth:
            continue

        expansions += 1
        for ast_path, rule_id in get_legal_actions(state):
            nxt = apply_rule(state, ast_path, rule_id)
            if nxt is None:
                continue
            if nxt.is_solved:
                return nxt
            key = nxt.canonical_key
            if key in visited or nxt.step_count >= max_depth:
                continue
            visited.add(key)
            counter += 1
            heapq.heappush(heap, (_priority_key(nxt, counter), nxt))

    return None
