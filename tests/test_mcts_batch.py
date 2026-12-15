"""Unit tests for batched MCTS leaf inference (search/mcts.py)."""

from __future__ import annotations

import math
from typing import Any

import pytest
import sympy as sp

from data_code.generator import CodeProblemGenerator
from env.state import IntegralState
from env_code.state import CodeSynthesisState
from search.mcts import Action, MCTS, SearchConfig

X = sp.Symbol("x")


def _uniform_eval(
    state: Any, actions: list[Action]
) -> tuple[dict[Action, float], float]:
    if not actions:
        return {}, 0.0
    p = 1.0 / len(actions)
    return {act: p for act in actions}, 0.5


def test_search_batch_matches_single_tree_search_integral() -> None:
    cfg = SearchConfig(
        num_simulations=32,
        c_puct=1.5,
        max_steps=16,
        stop_on_first_solve=True,
    )
    root = IntegralState.from_integrand(2 * X * sp.cos(X**2), var=X, max_steps=16)

    single_mcts = MCTS(evaluator=_uniform_eval, config=cfg, seed=42)
    single_res = single_mcts.search(root, add_dirichlet_noise=True)

    batch_calls: list[int] = []

    def batch_eval(states: list[Any]) -> list[tuple[dict[Action, float], float]]:
        batch_calls.append(len(states))
        out = []
        for st in states:
            acts = MCTS._state_legal_actions(st)
            out.append(_uniform_eval(st, acts))
        return out

    batch_mcts = MCTS(evaluator=_uniform_eval, config=cfg, seed=42)
    batch_res = batch_mcts.search_batch(
        [root], batch_predict_fn=batch_eval, add_dirichlet_noise=True
    )

    assert len(batch_res) == 1
    br = batch_res[0]
    assert br.solved == single_res.solved
    assert br.final_state == single_res.final_state
    assert br.simulations_run == single_res.simulations_run
    assert br.nodes_expanded == single_res.nodes_expanded
    assert br.root_action_visits == single_res.root_action_visits
    assert br.root_action_probs == pytest.approx(single_res.root_action_probs)
    assert len(batch_calls) >= 1


def test_search_batch_lockstep_wave_batches_multiple_trees() -> None:
    cfg = SearchConfig(
        num_simulations=20,
        c_puct=1.5,
        max_steps=16,
        stop_on_first_solve=True,
    )
    roots = [
        IntegralState.from_integrand(X**2, var=X, max_steps=16),
        IntegralState.from_integrand(sp.sin(X), var=X, max_steps=16),
        IntegralState.from_integrand(X * sp.exp(X), var=X, max_steps=16),
    ]

    wave_sizes: list[int] = []

    def batch_eval(states: list[Any]) -> list[tuple[dict[Action, float], float]]:
        wave_sizes.append(len(states))
        return [
            _uniform_eval(st, MCTS._state_legal_actions(st))
            for st in states
        ]

    mcts = MCTS(evaluator=_uniform_eval, config=cfg, seed=7)
    results = mcts.search_batch(roots, batch_predict_fn=batch_eval)

    assert len(results) == 3
    # First wave expands all 3 roots in one batched call
    assert wave_sizes[0] == 3
    for res in results:
        assert res.solved is True
        assert res.final_state is not None
        assert sum(res.root_action_probs.values()) == pytest.approx(1.0)


def test_search_batch_works_with_code_synthesis_state_and_fallback() -> None:
    gen = CodeProblemGenerator(seed=11)
    prob = gen.generate_problem(task_name="sum_list", num_examples=3)
    partial_state = CodeSynthesisState.from_io(prob.io_examples, max_steps=24)
    # Advance to 2 steps away from solved so uniform evaluator solves easily within 32 sims
    for act in prob.reference_actions[:-2]:
        partial_state = partial_state.apply_action(act)

    solved_state = partial_state
    for act in prob.reference_actions[-2:]:
        solved_state = solved_state.apply_action(act)
    assert solved_state.is_solved is True

    cfg = SearchConfig(num_simulations=32, c_puct=1.5, max_steps=24)
    mcts = MCTS(evaluator=_uniform_eval, config=cfg, seed=5)

    # Empty batch
    assert mcts.search_batch([]) == []

    # Fallback when batch_predict_fn is None + mixed solved/unsolved roots
    results = mcts.search_batch([solved_state, partial_state], num_simulations=32)
    assert len(results) == 2
    assert results[0].solved is True
    assert results[0].simulations_run == 0
    assert results[1].solved is True
    assert results[1].simulations_run >= 1
    assert all(math.isfinite(p) for p in results[1].root_action_probs.values())


def test_mcts_prior_temp_and_root_dirichlet_determinism() -> None:
    cfg = SearchConfig(num_simulations=8, c_puct=1.5, max_steps=16)
    peaked = [0.8, 0.15, 0.05]

    m_soft = MCTS(evaluator=_uniform_eval, config=cfg, seed=123, prior_temp=2.5)
    soft_priors = m_soft._prepare_priors(peaked, is_root=False)
    assert sum(soft_priors) == pytest.approx(1.0)
    assert soft_priors[0] > soft_priors[1] > soft_priors[2]
    assert soft_priors[0] < peaked[0]
    assert soft_priors[2] > peaked[2]

    m_dir_a = MCTS(
        evaluator=_uniform_eval,
        config=cfg,
        seed=99,
        prior_temp=2.5,
        dirichlet_alpha=0.3,
        dirichlet_eps=0.25,
    )
    m_dir_b = MCTS(
        evaluator=_uniform_eval,
        config=cfg,
        seed=99,
        prior_temp=2.5,
        dirichlet_alpha=0.3,
        dirichlet_eps=0.25,
    )
    root_a = m_dir_a._prepare_priors(peaked, is_root=True)
    root_b = m_dir_b._prepare_priors(peaked, is_root=True)
    non_root = m_dir_a._prepare_priors(peaked, is_root=False)

    assert root_a == pytest.approx(root_b)
    assert sum(root_a) == pytest.approx(1.0)
    assert root_a != pytest.approx(soft_priors)
    assert non_root == pytest.approx(soft_priors)


def test_mcts_min_prior_prob_floor_at_non_root_depth() -> None:
    cfg = SearchConfig(num_simulations=8, c_puct=1.5, max_steps=16)
    extreme = [1.0, 1e-9, 1e-9]

    m_floor = MCTS(
        evaluator=_uniform_eval,
        config=cfg,
        seed=42,
        min_prior_prob=0.05,
    )
    floored = m_floor._prepare_priors(extreme, is_root=False)
    assert sum(floored) == pytest.approx(1.0)
    # 0.05 / (1.0 + 0.05 + 0.05) = 0.0454545... (up to renormalization)
    expected_min = 0.05 / 1.10
    assert floored[1] == pytest.approx(expected_min, abs=1e-6)
    assert floored[2] == pytest.approx(expected_min, abs=1e-6)
    assert floored[0] > floored[1]


def test_mcts_rollout_depth_completes_multistep_code_synthesis_in_one_sim() -> None:
    gen = CodeProblemGenerator(seed=21)
    prob = gen.generate_problem(task_name="sum_list", num_examples=3)
    # Start 5 steps before solved (len(reference_actions) == 6 -> start after step 1)
    root_state = CodeSynthesisState.from_problem(prob, max_steps=16).apply_action(
        prob.reference_actions[0]
    )
    assert len(prob.reference_actions) - 1 == 5

    # Build a guided policy mapping each intermediate AST canonical_key -> target action
    policy_by_key: dict[str, Action] = {}
    cur = CodeSynthesisState.from_problem(prob, max_steps=16)
    for act in prob.reference_actions:
        policy_by_key[cur.canonical_key] = act
        cur = cur.apply_action(act)

    def guided_eval(state: Any, actions: list[Action]) -> tuple[dict[Action, float], float]:
        target = policy_by_key.get(state.canonical_key)
        priors = {act: (0.9 if act == target else 0.01) for act in actions}
        return priors, 0.2

    def guided_batch_eval(states: list[Any]) -> list[tuple[dict[Action, float], float]]:
        return [guided_eval(st, MCTS._state_legal_actions(st)) for st in states]

    cfg = SearchConfig(num_simulations=1, c_puct=1.5, max_steps=16, stop_on_first_solve=True)

    # Without rollout completion, 1 simulation cannot reach 5 steps deep
    m_no_rollout = MCTS(evaluator=guided_eval, config=cfg, seed=1, rollout_depth=0)
    res_no_rollout = m_no_rollout.search(root_state)
    assert res_no_rollout.solved is False

    # With rollout_depth=6, both MCTS.search and MCTS.search_batch solve in 1 simulation
    m_single = MCTS(evaluator=guided_eval, config=cfg, seed=1, rollout_depth=6)
    res_single = m_single.search(root_state)
    assert res_single.solved is True
    assert res_single.final_state is not None
    assert res_single.final_state.is_solved is True
    assert res_single.simulations_run == 1

    m_batch = MCTS(evaluator=guided_eval, config=cfg, seed=1, rollout_depth=6)
    res_batch = m_batch.search_batch(
        [root_state, root_state],
        num_simulations=1,
        batch_predict_fn=guided_batch_eval,
    )
    assert len(res_batch) == 2
    for res in res_batch:
        assert res.solved is True
        assert res.final_state is not None
        assert res.final_state.is_solved is True
        assert res.simulations_run == 1


def test_mcts_rollout_temp_escapes_deterministic_wrong_habit() -> None:
    gen = CodeProblemGenerator(seed=31)
    prob = gen.generate_problem(task_name="sum_list", num_examples=3)
    # Start 2 steps before solved (STMT_RETURN_EXPR -> EXPR_VAR_1)
    root_state = CodeSynthesisState.from_problem(prob, max_steps=16)
    for act in prob.reference_actions[:-2]:
        root_state = root_state.apply_action(act)

    policy_by_key: dict[str, Action] = {}
    cur = CodeSynthesisState.from_problem(prob, max_steps=16)
    for act in prob.reference_actions:
        policy_by_key[cur.canonical_key] = act
        cur = cur.apply_action(act)

    def adversarial_eval(state: Any, actions: list[Action]) -> tuple[dict[Action, float], float]:
        target = policy_by_key.get(state.canonical_key)
        # On root, point to STMT_RETURN_EXPR; on rollout ply, give 1.0 to wrong_act
        if state.canonical_key == root_state.canonical_key and target is not None:
            priors = {act: (1.0 if act == target else 0.0) for act in actions}
            return priors, 0.2
        wrong_candidates = [a for a in actions if a != target]
        wrong_act = wrong_candidates[0] if wrong_candidates else actions[0]
        priors = {act: (1.0 if act == wrong_act else 0.0) for act in actions}
        return priors, 0.2

    def adversarial_batch_eval(states: list[Any]) -> list[tuple[dict[Action, float], float]]:
        return [adversarial_eval(st, MCTS._state_legal_actions(st)) for st in states]

    # With rollout_temp=0.0 and 1 sim, greedy rollout always takes wrong_act -> fails
    cfg_1 = SearchConfig(num_simulations=1, c_puct=1.5, max_steps=16, stop_on_first_solve=True)
    m_greedy = MCTS(evaluator=adversarial_eval, config=cfg_1, seed=7, rollout_depth=6, rollout_temp=0.0)
    assert m_greedy.search(root_state).solved is False

    # With rollout_temp=1.5, min_prior_prob=0.1, stochastic rollout escapes the 1.0 wrong habit
    cfg_32 = SearchConfig(num_simulations=32, c_puct=1.5, max_steps=16, stop_on_first_solve=True)
    m_stoch = MCTS(
        evaluator=adversarial_eval,
        config=cfg_32,
        seed=7,
        min_prior_prob=0.1,
        rollout_depth=6,
        rollout_temp=1.5,
    )
    res_single = m_stoch.search(root_state)
    assert res_single.solved is True

    m_stoch_batch = MCTS(
        evaluator=adversarial_eval,
        config=cfg_32,
        seed=7,
        min_prior_prob=0.1,
        rollout_depth=6,
        rollout_temp=1.5,
    )
    res_batch = m_stoch_batch.search_batch(
        [root_state], num_simulations=32, batch_predict_fn=adversarial_batch_eval
    )
    assert res_batch[0].solved is True
