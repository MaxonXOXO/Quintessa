"""System 2 P-UCB Monte Carlo Tree Search over symbolic integration states."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import random
from typing import Any, Callable

import numpy as np
import sympy as sp
import yaml

from env.rules import RuleID, apply_rule, get_legal_actions
from env.state import IntegralState

Action = tuple[tuple[int, ...], Any]
EvaluatorFn = Callable[
    [Any, list[Action]],
    tuple[dict[Action, float], float],
]
BatchEvaluatorFn = Callable[
    [list[Any]],
    list[tuple[dict[Action, float], float]],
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
    final_state: Any | None
    root_action_visits: dict[Action, int]
    root_action_probs: dict[Action, float]
    simulations_run: int
    nodes_expanded: int


MCTSSearchResult = SearchResult


@dataclass
class MCTSNode:
    """Tree node inside the System 2 MCTS search tree."""

    state: Any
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
        prior_temp: float = 1.0,
        dirichlet_alpha: float = 0.0,
        dirichlet_eps: float = 0.0,
        min_prior_prob: float = 0.0,
        rollout_depth: int = 0,
        rollout_temp: float = 0.0,
    ) -> None:
        if prior_temp <= 0.0:
            raise ValueError(f"prior_temp must be > 0, got {prior_temp}")
        if dirichlet_alpha < 0.0:
            raise ValueError(f"dirichlet_alpha must be >= 0, got {dirichlet_alpha}")
        if not (0.0 <= dirichlet_eps <= 1.0):
            raise ValueError(f"dirichlet_eps must be in [0, 1], got {dirichlet_eps}")
        if not (0.0 <= min_prior_prob <= 1.0):
            raise ValueError(f"min_prior_prob must be in [0, 1], got {min_prior_prob}")
        if rollout_depth < 0:
            raise ValueError(f"rollout_depth must be >= 0, got {rollout_depth}")
        if rollout_temp < 0.0:
            raise ValueError(f"rollout_temp must be >= 0, got {rollout_temp}")

        self.evaluator = evaluator
        self.config = config
        self.prior_temp = float(prior_temp)
        self.dirichlet_alpha = float(dirichlet_alpha)
        self.dirichlet_eps = float(dirichlet_eps)
        self.min_prior_prob = float(min_prior_prob)
        self.rollout_depth = int(rollout_depth)
        self.rollout_temp = float(rollout_temp)
        self._rng = np.random.default_rng(seed)
        self.rng = random.Random(seed)

    @property
    def predict_fn(self) -> EvaluatorFn:
        """Alias for the single-state evaluator function."""
        return self.evaluator

    @staticmethod
    def _state_legal_actions(state: Any) -> list[Action]:
        if isinstance(state, IntegralState):
            return list(get_legal_actions(state))
        if hasattr(state, "get_legal_actions"):
            return list(state.get_legal_actions())
        return list(get_legal_actions(state))

    @staticmethod
    def _state_apply_action(state: Any, action: Action) -> Any | None:
        if isinstance(state, IntegralState):
            return apply_rule(state, action[0], action[1])
        if hasattr(state, "apply_action"):
            return state.apply_action(action)
        return apply_rule(state, action[0], action[1])

    def _collect_candidates(
        self, state: Any, path_keys: set[str]
    ) -> list[tuple[Action, Any]]:
        legal_actions = self._state_legal_actions(state)
        candidates: list[tuple[Action, Any]] = []
        for action in legal_actions:
            nxt = self._state_apply_action(state, action)
            if nxt is None or nxt.canonical_key in path_keys:
                continue
            candidates.append((action, nxt))
        return candidates

    def _prepare_priors(self, raw_priors: list[float], is_root: bool) -> list[float]:
        if not raw_priors:
            return []

        cleaned = [
            float(p) if math.isfinite(float(p)) and float(p) >= 0.0 else 0.0
            for p in raw_priors
        ]
        total = sum(cleaned)
        if total <= 0.0:
            priors = [1.0 / len(cleaned)] * len(cleaned)
        else:
            priors = [p / total for p in cleaned]

        if self.prior_temp != 1.0 and len(priors) > 1:
            inv_t = 1.0 / self.prior_temp
            softened = [max(p, 1e-12) ** inv_t for p in priors]
            s_total = sum(softened)
            priors = [p / s_total for p in softened]

        if (
            is_root
            and self.dirichlet_eps > 0.0
            and self.dirichlet_alpha > 0.0
            and len(priors) > 1
        ):
            gammas = [self.rng.gammavariate(self.dirichlet_alpha, 1.0) for _ in priors]
            g_sum = sum(gammas)
            if g_sum > 0.0:
                noise = [g / g_sum for g in gammas]
            else:
                noise = [1.0 / len(priors)] * len(priors)
            eps = self.dirichlet_eps
            priors = [(1.0 - eps) * p + eps * n for p, n in zip(priors, noise)]

        if self.min_prior_prob > 0.0 and len(priors) > 1:
            floor = min(self.min_prior_prob, 1.0 / len(priors))
            floored = [max(p, floor) for p in priors]
            f_total = sum(floored)
            priors = [p / f_total for p in floored]

        return priors

    def _apply_expansion(
        self,
        node: MCTSNode,
        candidates: list[tuple[Action, Any]],
        raw_priors: dict[Action, float],
        raw_value: float,
        is_root: bool,
        add_dirichlet_noise: bool,
    ) -> tuple[float, MCTSNode, Any | None]:
        filtered_actions = [act for act, _ in candidates]
        norm_map = self._normalize_priors(raw_priors, filtered_actions)
        prepared = self._prepare_priors(
            [norm_map[act] for act in filtered_actions],
            is_root=is_root,
        )
        priors = {act: p for act, p in zip(filtered_actions, prepared)}
        if is_root and add_dirichlet_noise and self.dirichlet_eps <= 0.0:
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

    def _backpropagate(self, start_node: MCTSNode, value: float) -> None:
        cur: MCTSNode | None = start_node
        cur_val = value
        while cur is not None:
            cur.visit_count += 1
            cur.value_sum += cur_val
            if cur_val > cur.max_value:
                cur.max_value = cur_val
            cur = cur.parent
            cur_val *= self.config.value_discount

    @staticmethod
    def _build_search_result(
        root: MCTSNode,
        solved_state: Any | None,
        simulations_run: int,
        nodes_expanded: int,
    ) -> SearchResult:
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

    def _select_rollout_action(
        self,
        acts: list[Action],
        probs_by_action: dict[Action, float],
    ) -> Action:
        """Select greedy argmax or temperature-sampled rollout action."""
        if self.rollout_temp <= 0.0 or len(acts) == 1:
            return max(acts, key=lambda a: probs_by_action.get(a, 0.0))

        cleaned = [
            float(probs_by_action.get(a, 0.0))
            if math.isfinite(float(probs_by_action.get(a, 0.0)))
            and float(probs_by_action.get(a, 0.0)) >= 0.0
            else 0.0
            for a in acts
        ]
        total = sum(cleaned)
        if total <= 0.0:
            priors = [1.0 / len(acts)] * len(acts)
        else:
            priors = [p / total for p in cleaned]

        inv_t = 1.0 / self.rollout_temp
        softened = [max(p, 1e-12) ** inv_t for p in priors]
        s_total = sum(softened)
        priors = [p / s_total for p in softened]

        if self.min_prior_prob > 0.0:
            floor = min(self.min_prior_prob, 1.0 / len(priors))
            floored = [max(p, floor) for p in priors]
            f_total = sum(floored)
            priors = [p / f_total for p in floored]

        u = self.rng.random()
        cum = 0.0
        for act, p in zip(acts, priors):
            cum += p
            if u <= cum:
                return act
        return acts[-1]

    @staticmethod
    def _terminal_partial_credit(state: Any) -> float:
        soft = float(getattr(state, "soft_score", 0.0) or 0.0)
        exact = float(getattr(state, "pass_ratio", 0.0) or 0.0)
        return max(soft, exact) * 0.5

    def _rollout_from_node(
        self,
        node: MCTSNode,
        leaf_value: float,
    ) -> tuple[float, Any | None]:
        """Run up to self.rollout_depth policy-guided steps from a newly expanded node."""
        if self.rollout_depth <= 0 or not node.children:
            return leaf_value, None

        child_acts = list(node.children.keys())
        first_act = self._select_rollout_action(
            child_acts, {a: ch.prior for a, ch in node.children.items()}
        )
        rollout_state = node.children[first_act].state
        if rollout_state.is_solved:
            return 1.0, rollout_state
        if rollout_state.is_terminal:
            return max(leaf_value, self._terminal_partial_credit(rollout_state)), None

        for _ in range(1, self.rollout_depth):
            acts = self._state_legal_actions(rollout_state)
            if not acts:
                break
            raw_priors, _ = self.evaluator(rollout_state, acts)
            norm = self._normalize_priors(raw_priors, acts)
            best_act = self._select_rollout_action(acts, norm)
            nxt = self._state_apply_action(rollout_state, best_act)
            if nxt is None:
                break
            rollout_state = nxt
            if rollout_state.is_solved:
                return 1.0, rollout_state
            if rollout_state.is_terminal:
                return max(leaf_value, self._terminal_partial_credit(rollout_state)), None

        return leaf_value, None

    def _expand_node(
        self,
        node: MCTSNode,
        path_keys: set[str],
        is_root: bool,
        add_dirichlet_noise: bool,
    ) -> tuple[float, MCTSNode, Any | None]:
        """Expand node lazily; return (value, backprop_start_node, immediate_solved_state)."""
        candidates = self._collect_candidates(node.state, path_keys)
        node.is_expanded = True
        if not candidates:
            return 0.0, node, None

        filtered_actions = [act for act, _ in candidates]
        raw_priors, raw_value = self.evaluator(node.state, filtered_actions)
        val, backprop_node, solved_state = self._apply_expansion(
            node=node,
            candidates=candidates,
            raw_priors=raw_priors,
            raw_value=raw_value,
            is_root=is_root,
            add_dirichlet_noise=add_dirichlet_noise,
        )
        if solved_state is None and self.rollout_depth > 0:
            val, rollout_solved = self._rollout_from_node(node, val)
            if rollout_solved is not None:
                solved_state = rollout_solved
        return val, backprop_node, solved_state

    def search(
        self,
        root_state: Any,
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
        solved_state: Any | None = None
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
                value = self._terminal_partial_credit(node.state)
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
            self._backpropagate(backprop_node, value)

            if solved_state is not None and self.config.stop_on_first_solve:
                break

        return self._build_search_result(
            root=root,
            solved_state=solved_state,
            simulations_run=simulations_run,
            nodes_expanded=nodes_expanded,
        )

    def search_batch(
        self,
        root_states: list[Any],
        num_simulations: int | None = None,
        batch_predict_fn: BatchEvaluatorFn | None = None,
        add_dirichlet_noise: bool = False,
    ) -> list[SearchResult]:
        """Run lockstep P-UCB MCTS across a batch of root states with batched leaf inference."""
        if not root_states:
            return []

        sims = (
            self.config.num_simulations
            if num_simulations is None
            else int(num_simulations)
        )
        if sims < 1:
            raise ValueError(f"num_simulations must be >= 1, got {sims}")

        roots: list[MCTSNode] = [MCTSNode(state=st) for st in root_states]
        solved_states: list[Any | None] = [
            st if st.is_solved else None for st in root_states
        ]
        done_flags: list[bool] = [bool(st.is_solved) for st in root_states]
        sims_run: list[int] = [0 for _ in root_states]
        nodes_exp: list[int] = [0 for _ in root_states]

        for _ in range(sims):
            active_indices = [idx for idx, done in enumerate(done_flags) if not done]
            if not active_indices:
                break

            pending: list[tuple[int, MCTSNode, list[tuple[Action, Any]], bool]] = []
            ready_backups: list[tuple[int, MCTSNode, float]] = []

            # 1. Select across active trees in lockstep
            for tree_idx in active_indices:
                sims_run[tree_idx] += 1
                root = roots[tree_idx]
                node = root
                path_keys: set[str] = {node.state.canonical_key}
                while node.is_expanded and node.children and not node.state.is_terminal:
                    node = max(
                        node.children.values(),
                        key=lambda ch: ch.puct_score(self.config.c_puct),
                    )
                    path_keys.add(node.state.canonical_key)

                if node.state.is_solved:
                    if solved_states[tree_idx] is None:
                        solved_states[tree_idx] = node.state
                    ready_backups.append((tree_idx, node, 1.0))
                elif node.state.is_terminal or node.is_expanded:
                    ready_backups.append(
                        (tree_idx, node, self._terminal_partial_credit(node.state))
                    )
                else:
                    nodes_exp[tree_idx] += 1
                    candidates = self._collect_candidates(node.state, path_keys)
                    node.is_expanded = True
                    if not candidates:
                        ready_backups.append((tree_idx, node, 0.0))
                    else:
                        pending.append((tree_idx, node, candidates, node is root))

            # 2. Batched neural leaf evaluation
            if pending:
                if batch_predict_fn is not None:
                    leaf_states = [node.state for _, node, _, _ in pending]
                    eval_outputs = batch_predict_fn(leaf_states)
                    if len(eval_outputs) != len(pending):
                        raise ValueError(
                            f"batch_predict_fn returned {len(eval_outputs)} items for "
                            f"{len(pending)} leaf states"
                        )
                else:
                    eval_outputs = [
                        self.evaluator(node.state, [act for act, _ in candidates])
                        for _, node, candidates, _ in pending
                    ]

                rollout_entries: list[dict[str, Any]] = []
                for (tree_idx, node, candidates, is_root), (raw_priors, raw_value) in zip(
                    pending, eval_outputs
                ):
                    value, backprop_node, immediate_solved = self._apply_expansion(
                        node=node,
                        candidates=candidates,
                        raw_priors=raw_priors,
                        raw_value=raw_value,
                        is_root=is_root,
                        add_dirichlet_noise=add_dirichlet_noise,
                    )
                    if immediate_solved is not None:
                        if solved_states[tree_idx] is None:
                            solved_states[tree_idx] = immediate_solved
                        ready_backups.append((tree_idx, backprop_node, value))
                    elif self.rollout_depth > 0 and node.children:
                        child_acts = list(node.children.keys())
                        first_act = self._select_rollout_action(
                            child_acts,
                            {a: ch.prior for a, ch in node.children.items()},
                        )
                        r_state = node.children[first_act].state
                        r_done = False
                        if r_state.is_solved:
                            if solved_states[tree_idx] is None:
                                solved_states[tree_idx] = r_state
                            value = 1.0
                            r_done = True
                        elif r_state.is_terminal:
                            value = max(value, self._terminal_partial_credit(r_state))
                            r_done = True
                        rollout_entries.append(
                            {
                                "tree_idx": tree_idx,
                                "backprop_node": backprop_node,
                                "value": value,
                                "state": r_state,
                                "done": r_done,
                            }
                        )
                    else:
                        ready_backups.append((tree_idx, backprop_node, value))

                # 2b. Batched policy-guided rollout completion
                for _ in range(1, self.rollout_depth):
                    active_rollouts = [
                        entry for entry in rollout_entries if not entry["done"]
                    ]
                    if not active_rollouts:
                        break

                    step_items: list[tuple[dict[str, Any], list[Action]]] = []
                    for entry in active_rollouts:
                        acts = self._state_legal_actions(entry["state"])
                        if not acts:
                            entry["done"] = True
                        else:
                            step_items.append((entry, acts))

                    if not step_items:
                        break

                    if batch_predict_fn is not None:
                        r_outputs = batch_predict_fn(
                            [entry["state"] for entry, _ in step_items]
                        )
                        if len(r_outputs) != len(step_items):
                            raise ValueError(
                                f"batch_predict_fn returned {len(r_outputs)} items for "
                                f"{len(step_items)} rollout states"
                            )
                    else:
                        r_outputs = [
                            self.evaluator(entry["state"], acts)
                            for entry, acts in step_items
                        ]

                    for (entry, acts), (r_priors, _) in zip(step_items, r_outputs):
                        norm = self._normalize_priors(r_priors, acts)
                        best_act = self._select_rollout_action(acts, norm)
                        nxt = self._state_apply_action(entry["state"], best_act)
                        if nxt is None:
                            entry["done"] = True
                            continue
                        entry["state"] = nxt
                        if nxt.is_solved:
                            t_idx = entry["tree_idx"]
                            if solved_states[t_idx] is None:
                                solved_states[t_idx] = nxt
                            entry["value"] = 1.0
                            entry["done"] = True
                        elif nxt.is_terminal:
                            entry["value"] = max(
                                entry["value"], self._terminal_partial_credit(nxt)
                            )
                            entry["done"] = True

                for entry in rollout_entries:
                    ready_backups.append(
                        (entry["tree_idx"], entry["backprop_node"], entry["value"])
                    )

            # 3. Backpropagate across all stepped trees
            for tree_idx, backprop_node, value in ready_backups:
                self._backpropagate(backprop_node, value)
                if solved_states[tree_idx] is not None and self.config.stop_on_first_solve:
                    done_flags[tree_idx] = True

        return [
            self._build_search_result(
                root=roots[i],
                solved_state=solved_states[i],
                simulations_run=sims_run[i],
                nodes_expanded=nodes_exp[i],
            )
            for i in range(len(root_states))
        ]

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
