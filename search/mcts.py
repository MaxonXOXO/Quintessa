"""System 2 P-UCB Monte Carlo Tree Search over symbolic integration states."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Callable

import numpy as np
import sympy as sp
import yaml

from env.rules import RuleID, apply_rule, get_legal_actions
from env.state import IntegralState

Action = tuple[tuple[int, ...], RuleID]
EvaluatorFn = Callable[
    [IntegralState, list[Action]],
    tuple[dict[Action, float], float],
]


@dataclass(frozen=True)
class SearchConfig:
    """Hyperparameters governing P-UCB MCTS search."""

    num_simulations: int = 64
    c_puct: float = 1.5
    max_steps: int = 32
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25
    value_discount: float = 0.95
    stop_on_first_solve: bool = True

    def __post_init__(self) -> None:
        if self.num_simulations < 1:
            raise ValueError(f"num_simulations must be >= 1, got {self.num_simulations}")
        if self.c_puct < 0.0:
            raise ValueError(f"c_puct must be >= 0, got {self.c_puct}")
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}")
        if not (0.0 < self.value_discount <= 1.0):
            raise ValueError(
                f"value_discount must be in (0, 1], got {self.value_discount}"
            )
        if self.dirichlet_alpha <= 0.0:
            raise ValueError(
                f"dirichlet_alpha must be > 0, got {self.dirichlet_alpha}"
            )
        if not (0.0 <= self.dirichlet_epsilon <= 1.0):
            raise ValueError(
                f"dirichlet_epsilon must be in [0, 1], got {self.dirichlet_epsilon}"
            )

    @classmethod
    def from_yaml(cls, path: str | Path) -> SearchConfig:
        """Load SearchConfig from a YAML file (reads 'search' section if present)."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        section = raw["search"] if isinstance(raw, dict) and "search" in raw else raw
        return cls(
            num_simulations=int(section["num_simulations"]),
            c_puct=float(section["c_puct"]),
            max_steps=int(section["max_steps"]),
            dirichlet_alpha=float(section.get("dirichlet_alpha", 0.3)),
            dirichlet_epsilon=float(section.get("dirichlet_epsilon", 0.25)),
            value_discount=float(section.get("value_discount", 0.95)),
            stop_on_first_solve=bool(section.get("stop_on_first_solve", True)),
        )


@dataclass(frozen=True)
class SearchResult:
    """Result summary and improved root policy targets from an MCTS search."""

    solved: bool
    final_state: IntegralState | None
    root_action_visits: dict[Action, int]
    root_action_probs: dict[Action, float]
    simulations_run: int
    nodes_expanded: int


@dataclass
class MCTSNode:
    """Tree node inside the System 2 MCTS search tree."""

    state: IntegralState
    parent: MCTSNode | None = None
    action_from_parent: Action | None = None
    prior: float = 0.0
    visit_count: int = 0
    value_sum: float = 0.0
    max_value: float = 0.0
    children: dict[Action, MCTSNode] = field(default_factory=dict)
    is_expanded: bool = False

    @property
    def q_value(self) -> float:
        """Mean backed-up value through this node."""
        return self.value_sum / self.visit_count if self.visit_count > 0 else 0.0

    def puct_score(self, c_puct: float) -> float:
        """Compute AlphaZero P-UCB score relative to this node's parent."""
        parent_visits = self.parent.visit_count if self.parent is not None else 0
        exploration = (
            c_puct * self.prior * math.sqrt(parent_visits) / (1 + self.visit_count)
        )
        return self.q_value + exploration


class MCTS:
    """P-UCB Monte Carlo Tree Search bridging env/ rules and System 1 evaluator."""

    def __init__(
        self,
        evaluator: EvaluatorFn,
        config: SearchConfig,
        seed: int | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.config = config
        self._rng = np.random.default_rng(seed)

    @staticmethod
    def _normalize_priors(
        raw_priors: dict[Action, float],
        actions: list[Action],
    ) -> dict[Action, float]:
        cleaned: dict[Action, float] = {}
        total = 0.0
        for act in actions:
            p = float(raw_priors.get(act, 0.0))
            if not math.isfinite(p) or p < 0.0:
                p = 0.0
            cleaned[act] = p
            total += p

        if total <= 0.0:
            uniform = 1.0 / len(actions)
            return {act: uniform for act in actions}
        return {act: p / total for act, p in cleaned.items()}

    def _apply_dirichlet(
        self, priors: dict[Action, float], actions: list[Action]
    ) -> dict[Action, float]:
        noise = self._rng.dirichlet([self.config.dirichlet_alpha] * len(actions))
        eps = self.config.dirichlet_epsilon
        return {
            act: (1.0 - eps) * priors[act] + eps * float(noise[idx])
            for idx, act in enumerate(actions)
        }

    def _expand_node(
        self,
        node: MCTSNode,
        path_keys: set[str],
        is_root: bool,
        add_dirichlet_noise: bool,
    ) -> tuple[float, MCTSNode, IntegralState | None]:
        """Expand node lazily; return (value, backprop_start_node, immediate_solved_state)."""
        legal_actions = get_legal_actions(node.state)
        candidates: list[tuple[Action, IntegralState]] = []
        for action in legal_actions:
            nxt = apply_rule(node.state, action[0], action[1])
            if nxt is None or nxt.canonical_key in path_keys:
                continue
            candidates.append((action, nxt))

        node.is_expanded = True
        if not candidates:
            return 0.0, node, None

        filtered_actions = [act for act, _ in candidates]
        raw_priors, raw_value = self.evaluator(node.state, filtered_actions)
        priors = self._normalize_priors(raw_priors, filtered_actions)
        if is_root and add_dirichlet_noise:
            priors = self._apply_dirichlet(priors, filtered_actions)

        val = float(raw_value)
        if not math.isfinite(val):
            val = 0.0
        val = max(0.0, min(1.0, val))

        solved_child: MCTSNode | None = None
        for action, nxt in candidates:
            child = MCTSNode(
                state=nxt,
                parent=node,
                action_from_parent=action,
                prior=priors[action],
            )
            node.children[action] = child
            if nxt.is_solved and solved_child is None:
                solved_child = child

        if solved_child is not None:
            return 1.0, solved_child, solved_child.state

        return val, node, None

    def search(
        self,
        root_state: IntegralState,
        add_dirichlet_noise: bool = False,
    ) -> SearchResult:
        """Run up to config.num_simulations P-UCB rollouts from root_state."""
        if root_state.is_solved:
            return SearchResult(
                solved=True,
                final_state=root_state,
                root_action_visits={},
                root_action_probs={},
                simulations_run=0,
                nodes_expanded=0,
            )

        root = MCTSNode(state=root_state)
        solved_state: IntegralState | None = None
        simulations_run = 0
        nodes_expanded = 0

        for _ in range(self.config.num_simulations):
            simulations_run += 1

            # 1. Select
            node = root
            path_keys: set[str] = {node.state.canonical_key}
            while node.is_expanded and node.children and not node.state.is_terminal:
                node = max(
                    node.children.values(),
                    key=lambda ch: ch.puct_score(self.config.c_puct),
                )
                path_keys.add(node.state.canonical_key)

            # 2. Evaluate & Expand
            backprop_node = node
            if node.state.is_solved:
                value = 1.0
                if solved_state is None:
                    solved_state = node.state
            elif node.state.is_terminal or node.is_expanded:
                value = 0.0
            else:
                nodes_expanded += 1
                value, backprop_node, immediate_solved = self._expand_node(
                    node=node,
                    path_keys=path_keys,
                    is_root=(node is root),
                    add_dirichlet_noise=add_dirichlet_noise,
                )
                if immediate_solved is not None and solved_state is None:
                    solved_state = immediate_solved

            # 3. Backpropagate
            cur: MCTSNode | None = backprop_node
            cur_val = value
            while cur is not None:
                cur.visit_count += 1
                cur.value_sum += cur_val
                if cur_val > cur.max_value:
                    cur.max_value = cur_val
                cur = cur.parent
                cur_val *= self.config.value_discount

            if solved_state is not None and self.config.stop_on_first_solve:
                break

        root_action_visits = {
            act: child.visit_count for act, child in root.children.items()
        }
        total_visits = sum(root_action_visits.values())
        if total_visits > 0:
            root_action_probs = {
                act: visits / total_visits for act, visits in root_action_visits.items()
            }
        elif root.children:
            uniform = 1.0 / len(root.children)
            root_action_probs = {act: uniform for act in root.children}
        else:
            root_action_probs = {}

        return SearchResult(
            solved=solved_state is not None,
            final_state=solved_state,
            root_action_visits=root_action_visits,
            root_action_probs=root_action_probs,
            simulations_run=simulations_run,
            nodes_expanded=nodes_expanded,
        )

    def solve(
        self,
        integrand: sp.Basic,
        var: sp.Symbol | None = None,
        add_dirichlet_noise: bool = False,
    ) -> SearchResult:
        """Convenience wrapper starting MCTS from Integral(integrand, var)."""
        root_state = IntegralState.from_integrand(
            integrand, var=var, max_steps=self.config.max_steps
        )
        return self.search(root_state, add_dirichlet_noise=add_dirichlet_noise)
