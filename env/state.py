"""Immutable, hashable MCTS search state for symbolic integration."""

from __future__ import annotations

from dataclasses import dataclass, field

import sympy as sp

AstPath = tuple[int, ...]
Action = tuple[AstPath, int]


@dataclass(frozen=True)
class IntegralState:
    """Immutable search state representing a symbolic integration problem."""

    expr: sp.Basic
    target_integrand: sp.Basic
    var: sp.Symbol = field(default_factory=lambda: sp.Symbol("x"))
    step_count: int = 0
    max_steps: int = 32
    history: tuple[Action, ...] = ()
    is_solved: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.expr, sp.Basic):
            raise TypeError(f"expr must be sympy.Basic, got {type(self.expr).__name__}")
        if not isinstance(self.target_integrand, sp.Basic):
            raise TypeError(
                f"target_integrand must be sympy.Basic, got {type(self.target_integrand).__name__}"
            )
        if not isinstance(self.var, sp.Symbol):
            raise TypeError(f"var must be sympy.Symbol, got {type(self.var).__name__}")
        if self.step_count < 0:
            raise ValueError(f"step_count must be >= 0, got {self.step_count}")
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}")

        normalized_history = tuple(
            (tuple(int(idx) for idx in path), int(rule_id))
            for path, rule_id in self.history
        )
        object.__setattr__(self, "history", normalized_history)

    @classmethod
    def from_integrand(
        cls,
        integrand: sp.Basic,
        var: sp.Symbol | None = None,
        max_steps: int = 32,
    ) -> IntegralState:
        """Wrap an integrand f(x) into an initial unevaluated Integral(f(x), x) state."""
        target_var = var if var is not None else sp.Symbol("x")
        return cls(
            expr=sp.Integral(integrand, target_var),
            target_integrand=integrand,
            var=target_var,
            step_count=0,
            max_steps=max_steps,
            history=(),
            is_solved=False,
        )

    @property
    def has_integrals(self) -> bool:
        """Return True if the current expression still contains unevaluated Integrals."""
        return bool(self.expr.has(sp.Integral))

    @property
    def is_terminal(self) -> bool:
        """Return True if the state is solved or has reached its step budget."""
        return self.is_solved or self.step_count >= self.max_steps

    @property
    def canonical_key(self) -> str:
        """Return deterministic SymPy srepr string for MCTS transposition lookups."""
        return sp.srepr(self.expr)

    def next_state(
        self,
        new_expr: sp.Basic,
        action: Action,
        is_solved: bool = False,
    ) -> IntegralState:
        """Return a new IntegralState after applying an action without mutating self."""
        ast_path, rule_id = action
        normalized_action: Action = (tuple(int(idx) for idx in ast_path), int(rule_id))
        return IntegralState(
            expr=new_expr,
            target_integrand=self.target_integrand,
            var=self.var,
            step_count=self.step_count + 1,
            max_steps=self.max_steps,
            history=self.history + (normalized_action,),
            is_solved=bool(is_solved),
        )
