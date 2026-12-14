"""Unit tests for search/mcts.py."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import sympy as sp

from env.rules import RuleID, get_legal_actions
from env.state import IntegralState
from env.verifier import verify_state
from model.heads import QuintessaSystemOne
from model.transformer import ModelConfig
from search import mcts as mcts_mod
from search.mcts import Action, MCTS, MCTSNode, SearchConfig, SearchResult

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "v1_integration.yaml"
X = sp.Symbol("x")


def _uniform_evaluator(
    _state: IntegralState, actions: list[Action]
) -> tuple[dict[Action, float], float]:
    if not actions:
        return {}, 0.0
    p = 1.0 / len(actions)
    return {act: p for act in actions}, 0.5


def test_search_config_from_yaml_and_validation() -> None:
    cfg = SearchConfig.from_yaml(CONFIG_PATH)
    assert cfg.num_simulations == 64
    assert cfg.c_puct == pytest.approx(1.5)
    assert cfg.max_steps == 32
    assert cfg.dirichlet_alpha == pytest.approx(0.3)
    assert cfg.dirichlet_epsilon == pytest.approx(0.25)
    assert cfg.value_discount == pytest.approx(0.95)
    assert cfg.stop_on_first_solve is True

    with pytest.raises(ValueError):
        SearchConfig(num_simulations=0)
    with pytest.raises(ValueError):
        SearchConfig(c_puct=-0.1)
    with pytest.raises(ValueError):
        SearchConfig(value_discount=0.0)


def test_mcts_node_q_value_and_puct_score() -> None:
    s = IntegralState.from_integrand(X**2, var=X)
    parent = MCTSNode(state=s, visit_count=9)
    child = MCTSNode(
        state=s,
        parent=parent,
        action_from_parent=((), RuleID.INTEGRATE_POWER),
        prior=0.4,
        visit_count=2,
        value_sum=1.5,
    )
    assert parent.q_value == 0.0
    assert child.q_value == pytest.approx(0.75)
    expected_puct = 0.75 + 1.5 * 0.4 * math.sqrt(9) / (1 + 2)
    assert child.puct_score(1.5) == pytest.approx(expected_puct)


@pytest.mark.parametrize(
    "integrand",
    [
        X**2,
        (X + 1) ** 2,
        2 * X * sp.cos(X**2),
        3 * X**2 + sp.sin(2 * X),
        X * sp.exp(X),
    ],
)
def test_mcts_solves_tier1_and_tier2_with_uniform_evaluator(
    integrand: sp.Basic,
) -> None:
    cfg = SearchConfig(num_simulations=64, c_puct=1.5, max_steps=16, stop_on_first_solve=True)
    searcher = MCTS(evaluator=_uniform_evaluator, config=cfg, seed=42)
    res = searcher.solve(integrand, var=X)

    assert isinstance(res, SearchResult)
    assert res.solved is True
    assert res.final_state is not None
    assert verify_state(res.final_state) is True
    assert res.simulations_run >= 1
    assert res.nodes_expanded >= 1
    assert sum(res.root_action_probs.values()) == pytest.approx(1.0)


def test_mcts_immediate_solved_root_and_stop_on_first_solve_false() -> None:
    cfg = SearchConfig(num_simulations=8, stop_on_first_solve=False)
    searcher = MCTS(evaluator=_uniform_evaluator, config=cfg, seed=1)

    solved_root = IntegralState.from_integrand(X, var=X).next_state(
        X**2 / 2, action=((), RuleID.INTEGRATE_POWER), is_solved=True
    )
    res_immediate = searcher.search(solved_root)
    assert res_immediate.solved is True
    assert res_immediate.final_state == solved_root
    assert res_immediate.simulations_run == 0
    assert res_immediate.nodes_expanded == 0

    res_full = searcher.solve(X**2 + 1, var=X)
    assert res_full.solved is True
    assert res_full.final_state is not None
    assert verify_state(res_full.final_state) is True
    assert res_full.simulations_run == 8
    assert sum(res_full.root_action_probs.values()) == pytest.approx(1.0)


def test_mcts_cycle_prevention_on_expand_factor_toggle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Restrict legal actions strictly to ALG_EXPAND and ALG_FACTOR so no solve exists
    # and the two rules can only toggle between factored/expanded forms.
    def _only_expand_factor(state: IntegralState):
        return [
            (path, rid)
            for path, rid in get_legal_actions(state)
            if rid in (RuleID.ALG_EXPAND, RuleID.ALG_FACTOR)
        ]

    monkeypatch.setattr(mcts_mod, "get_legal_actions", _only_expand_factor)

    cfg = SearchConfig(num_simulations=24, c_puct=1.5, max_steps=10)
    searcher = MCTS(evaluator=_uniform_evaluator, config=cfg, seed=7)
    res = searcher.solve(X**2 - 1, var=X)

    assert res.solved is False
    assert res.final_state is None
    assert res.simulations_run == 24
    # Root -> Factor (1 node) -> Expand would cycle back to root, so only 2 nodes expand!
    assert res.nodes_expanded <= 2
    assert sum(res.root_action_probs.values()) == pytest.approx(1.0)


def test_dirichlet_noise_determinism_and_zero_prior_fallback() -> None:
    def _zero_prior_eval(
        _state: IntegralState, actions: list[Action]
    ) -> tuple[dict[Action, float], float]:
        return {act: 0.0 for act in actions}, float("nan")

    cfg = SearchConfig(
        num_simulations=12,
        c_puct=1.5,
        max_steps=8,
        stop_on_first_solve=False,
    )
    root = IntegralState.from_integrand(X * sp.exp(X) + sp.sin(X), var=X, max_steps=8)

    s1 = MCTS(evaluator=_zero_prior_eval, config=cfg, seed=123)
    s2 = MCTS(evaluator=_zero_prior_eval, config=cfg, seed=123)

    r1 = s1.search(root, add_dirichlet_noise=True)
    r2 = s2.search(root, add_dirichlet_noise=True)

    assert r1.root_action_visits == r2.root_action_visits
    assert r1.root_action_probs == r2.root_action_probs
    assert sum(r1.root_action_probs.values()) == pytest.approx(1.0)
    assert all(math.isfinite(p) and p >= 0.0 for p in r1.root_action_probs.values())


def test_mcts_end_to_end_with_untrained_system_one() -> None:
    model_cfg = ModelConfig.from_yaml(CONFIG_PATH)
    model = QuintessaSystemOne(model_cfg)
    model.eval()

    search_cfg = SearchConfig(num_simulations=16, c_puct=1.5, max_steps=12)
    searcher = MCTS(evaluator=model.predict_state, config=search_cfg, seed=99)

    res1 = searcher.solve(X**2 + sp.sin(2 * X), var=X, add_dirichlet_noise=True)
    assert res1.simulations_run >= 1
    assert res1.nodes_expanded >= 1
    assert len(res1.root_action_probs) > 0
    assert sum(res1.root_action_probs.values()) == pytest.approx(1.0)
    assert all(
        math.isfinite(p) and 0.0 <= p <= 1.0 for p in res1.root_action_probs.values()
    )

    res2 = searcher.solve(X * sp.exp(X), var=X, add_dirichlet_noise=False)
    assert res2.simulations_run >= 1
    assert sum(res2.root_action_probs.values()) == pytest.approx(1.0)
    if res2.solved:
        assert res2.final_state is not None
        assert verify_state(res2.final_state) is True
