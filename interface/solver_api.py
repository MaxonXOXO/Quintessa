"""Public solver API and CLI for Quintessa neuro-symbolic integration."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import re
import sys
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import sympy as sp

from env.canonicalizer import (
    CANONICAL_VAR,
    canonicalize_expr,
    decanonicalize,
    solve_iterated_integral,
)
from env.rules import RuleID, apply_rule
from env.state import IntegralState
from env.verifier import verify_antiderivative
from model.heads import QuintessaSystemOne
from model.transformer import ModelConfig
from scripts.checkpoint import load_checkpoint
from scripts.train_supervised import resolve_device
from search.mcts import MCTS, SearchConfig

_LN_PATTERN = re.compile(r"\bln\s*\(")


@dataclass(frozen=True)
class ProofStep:
    """Single verified rewrite step in a Quintessa proof trace."""

    step: int
    rule: str
    expr: str
    latex: str


@dataclass(frozen=True)
class SolveResponse:
    """Structured response returned by QuintessaSolver.solve."""

    solved: bool
    verified: bool
    integrand: str
    variables: list[str]
    antiderivative: str | None
    latex: str | None
    steps: list[ProofStep]
    simulations_run: int
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize SolveResponse into a JSON-compatible dictionary."""
        return asdict(self)

    def to_json(self) -> str:
        """Serialize SolveResponse into a JSON string."""
        return json.dumps(self.to_dict())


def _normalize_integrand_str(integrand_str: str) -> str:
    """Normalize common math syntax (^ -> **, ln( -> log() for SymPy parsing."""
    text = integrand_str.strip().replace("^", "**")
    return _LN_PATTERN.sub("log(", text)


def _verify_solution(
    antideriv: sp.Basic,
    integrand: sp.Basic,
    var_syms: list[sp.Symbol],
) -> bool:
    """Strictly verify single or iterated antiderivative by differentiation."""
    if len(var_syms) == 1:
        return verify_antiderivative(antideriv, integrand, var=var_syms[0])

    cur = antideriv
    for outer_var in reversed(var_syms[1:]):
        if cur.has(sp.Abs):
            real_v = sp.Symbol(outer_var.name, real=True, nonzero=True)
            cur = sp.diff(cur.subs(outer_var, real_v), real_v).subs(real_v, outer_var)
        else:
            cur = sp.diff(cur, outer_var)
        if cur.has(sp.Integral, sp.Derivative, sp.nan, sp.zoo, sp.oo, -sp.oo):
            return False

    return verify_antiderivative(cur, integrand, var=var_syms[0])


class QuintessaSolver:
    """End-to-end symbolic integration API backed by System 1 + MCTS + Verifier."""

    def __init__(
        self,
        config_path: str | Path,
        ckpt_path: str | Path,
        device: str = "cpu",
        num_simulations: int | None = None,
    ) -> None:
        cfg_path = Path(config_path)
        self.model_config = ModelConfig.from_yaml(cfg_path)
        search_cfg = SearchConfig.from_yaml(cfg_path)
        if num_simulations is not None:
            search_cfg = replace(search_cfg, num_simulations=int(num_simulations))
        self.search_config = search_cfg

        self.device = resolve_device(device)
        self.model = QuintessaSystemOne(self.model_config).to(self.device)
        load_checkpoint(Path(ckpt_path), self.model, optimizer=None, map_location=self.device)
        self.model.eval()
        self.mcts = MCTS(
            evaluator=self.model.predict_state,
            config=self.search_config,
            seed=42,
        )

    def _error_response(
        self,
        integrand_str: str,
        var_names: list[str],
        error: str,
        simulations_run: int = 0,
    ) -> SolveResponse:
        return SolveResponse(
            solved=False,
            verified=False,
            integrand=integrand_str,
            variables=var_names,
            antiderivative=None,
            latex=None,
            steps=[],
            simulations_run=simulations_run,
            error=error,
        )

    def solve(
        self,
        integrand_str: str,
        variables: list[str] | None = None,
    ) -> SolveResponse:
        """Parse integrand_str and solve single or iterated integral safely."""
        var_names = ["x"] if not variables else [str(v).strip() for v in variables]
        if not isinstance(integrand_str, str) or not integrand_str.strip():
            return self._error_response(str(integrand_str), var_names, "Integrand must be a non-empty string")

        for name in var_names:
            if not name.isidentifier():
                return self._error_response(
                    integrand_str, var_names, f"Invalid integration variable name: {name!r}"
                )

        normalized = _normalize_integrand_str(integrand_str)
        try:
            parsed = sp.sympify(normalized)
        except Exception as exc:
            return self._error_response(
                integrand_str, var_names, f"Failed to parse integrand: {exc}"
            )

        if not isinstance(parsed, sp.Basic):
            return self._error_response(
                integrand_str,
                var_names,
                f"Parsed expression is not a valid SymPy expression: {type(parsed).__name__}",
            )

        var_syms = [sp.Symbol(name) for name in var_names]
        total_sims = 0
        solved_stages: list[tuple[sp.Basic, IntegralState]] = []

        def _solve_single(canon_expr: sp.Basic) -> sp.Basic | None:
            nonlocal total_sims
            res = self.mcts.solve(
                canon_expr, var=CANONICAL_VAR, add_dirichlet_noise=False
            )
            total_sims += res.simulations_run
            if not res.solved or res.final_state is None:
                return None
            solved_stages.append((canon_expr, res.final_state))
            return res.final_state.expr

        try:
            antideriv = solve_iterated_integral(parsed, var_syms, _solve_single)
        except Exception as exc:
            return self._error_response(
                str(parsed), var_names, str(exc), simulations_run=total_sims
            )

        if antideriv is None:
            return self._error_response(
                str(parsed),
                var_names,
                "Could not solve integral within search budget",
                simulations_run=total_sims,
            )

        if not _verify_solution(antideriv, parsed, var_syms):
            return self._error_response(
                str(parsed),
                var_names,
                "Candidate antiderivative failed strict symbolic/numeric verification",
                simulations_run=total_sims,
            )

        # Replay each stage's history and decanonicalize intermediate expressions
        steps: list[ProofStep] = []
        step_counter = 0
        cur_expr = parsed
        try:
            for stage_var, (canon_expr, final_state) in zip(var_syms, solved_stages):
                _, cmap = canonicalize_expr(cur_expr, stage_var)
                replay = IntegralState.from_integrand(
                    canon_expr, var=CANONICAL_VAR, max_steps=final_state.max_steps
                )
                for ast_path, rule_id in final_state.history:
                    nxt = apply_rule(replay, ast_path, rule_id)
                    if nxt is None:
                        raise RuntimeError("Failed to replay solved trajectory step")
                    replay = nxt
                    step_counter += 1
                    decanon_expr = decanonicalize(replay.expr, cmap)
                    steps.append(
                        ProofStep(
                            step=step_counter,
                            rule=RuleID(int(rule_id)).name,
                            expr=str(decanon_expr),
                            latex=sp.latex(decanon_expr),
                        )
                    )
                cur_expr = decanonicalize(final_state.expr, cmap)
        except Exception as exc:
            return self._error_response(
                str(parsed),
                var_names,
                f"Proof trace replay failed: {exc}",
                simulations_run=total_sims,
            )

        return SolveResponse(
            solved=True,
            verified=True,
            integrand=str(parsed),
            variables=var_names,
            antiderivative=str(antideriv),
            latex=sp.latex(antideriv),
            steps=steps,
            simulations_run=total_sims,
            error=None,
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Solve symbolic integrals with QuintessaSystemOne + MCTS"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/v2_integration.yaml"))
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--integrand", type=str, required=True)
    parser.add_argument("--vars", nargs="+", default=["x"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--simulations", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    solver = QuintessaSolver(
        config_path=args.config,
        ckpt_path=args.ckpt,
        device=args.device,
        num_simulations=args.simulations,
    )
    res = solver.solve(args.integrand, variables=args.vars)
    if res.solved and res.verified:
        print(f"Integrand:      {res.integrand} (vars={res.variables})")
        print(f"Antiderivative: {res.antiderivative}")
        print(f"LaTeX:          {res.latex}")
        print(f"Simulations:    {res.simulations_run}")
        print("Proof Trace:")
        for step in res.steps:
            print(f"  {step.step}. [{step.rule}] -> {step.expr}")
    else:
        print(f"Unsolved: {res.error} (simulations={res.simulations_run})")


if __name__ == "__main__":
    main()
