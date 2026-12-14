"""Unit tests for data/generator.py and data/replay_buffer.py."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from data.generator import (
    MAX_TOKEN_LEN,
    MAX_TOKEN_LEN_TIER4,
    ProblemGenerator,
    solve_with_bfs,
)
from data.replay_buffer import ReplayBuffer, TrajectoryRecord
from env.rules import apply_rule
from env.state import IntegralState
from env.tokenizer import DEFAULT_VOCAB, encode_expr
from env.verifier import verify_antiderivative, verify_state

X = sp.Symbol("x")


@pytest.mark.parametrize("rel_path", ["data/generator.py", "data/replay_buffer.py"])
def test_no_torch_imports_in_data_modules(rel_path: str) -> None:
    module_path = Path(__file__).resolve().parent.parent / rel_path
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    assert "torch" not in imported
    assert "sympy" in imported
    assert "numpy" in imported


@pytest.mark.parametrize("tier", [1, 2, 3, 4])
def test_problem_generator_deterministic_and_strictly_filtered(tier: int) -> None:
    gen_a = ProblemGenerator(seed=123)
    gen_b = ProblemGenerator(seed=123)

    batch_a = gen_a.generate_batch(5, tier=tier)
    batch_b = gen_b.generate_batch(5, tier=tier)

    assert len(batch_a) == 5
    assert batch_a == batch_b

    max_len = MAX_TOKEN_LEN_TIER4 if tier == 4 else MAX_TOKEN_LEN
    for prob in batch_a:
        assert prob.tier == tier
        assert prob.canonical_key == sp.srepr(prob.integrand)
        assert sp.simplify(prob.integrand) != 0

        tok = encode_expr(prob.integrand)
        assert len(tok) <= max_len
        assert DEFAULT_VOCAB.unk_id not in tok.token_ids
        assert verify_antiderivative(
            prob.reference_antiderivative, prob.integrand, var=X
        )


def test_problem_generator_validation_errors() -> None:
    gen = ProblemGenerator(seed=0)
    with pytest.raises(ValueError):
        gen.generate_one(0)
    with pytest.raises(ValueError):
        gen.generate_one(5)
    with pytest.raises(ValueError):
        gen.generate_batch(-1, tier=1)


@pytest.mark.parametrize(
    ("integrand", "max_depth", "max_expansions"),
    [
        # Tier 1
        (3 * X**2 - 2 * X + 5, 5, 120),
        (sp.sin(2 * X + 1), 5, 120),
        (1 / (2 * X - 3), 5, 120),
        # Tier 2
        ((X + 1) ** 2, 5, 120),
        (2 * X * sp.cos(X**2), 5, 120),
        (4 * X / (2 * X**2 + 1), 5, 120),
        # Tier 3
        (X * sp.exp(2 * X), 5, 120),
        (sp.log(X), 5, 120),
        (sp.sin(X) ** 2, 5, 120),
        (1 / (X**2 - X), 5, 120),
        (1 / (X**2 - 1), 6, 150),
    ],
)
def test_solve_with_bfs_solves_and_replays_cleanly(
    integrand: sp.Basic, max_depth: int, max_expansions: int
) -> None:
    solved = solve_with_bfs(
        integrand, max_depth=max_depth, max_expansions=max_expansions, var=X
    )
    assert solved is not None
    assert solved.is_solved is True
    assert len(solved.history) >= 1
    assert verify_state(solved) is True

    cur = IntegralState.from_integrand(integrand, var=X, max_steps=max_depth)
    for ast_path, rule_id in solved.history:
        nxt = apply_rule(cur, ast_path, rule_id)
        assert nxt is not None
        cur = nxt

    assert cur.is_solved is True
    assert cur.expr == solved.expr


def test_solve_with_bfs_returns_none_when_unsolvable_or_budget_zero() -> None:
    assert solve_with_bfs(sp.exp(X**2), max_depth=4, max_expansions=40, var=X) is None
    assert solve_with_bfs(X, max_depth=0, max_expansions=10, var=X) is None
    assert solve_with_bfs(X, max_depth=3, max_expansions=0, var=X) is None


def test_replay_buffer_dedup_save_load_and_sample(tmp_path: Path) -> None:
    s_t1 = solve_with_bfs(sp.cos(2 * X), var=X)
    s_t3 = solve_with_bfs(X * sp.exp(X), var=X)
    assert s_t1 is not None and s_t3 is not None

    buf = ReplayBuffer()
    assert buf.add_solved_state(s_t1, tier=1, source="bfs") is True
    # Duplicate trajectory must be rejected
    assert buf.add_solved_state(s_t1, tier=1, source="bfs") is False
    assert buf.add_solved_state(s_t3, tier=3, source="mcts") is True
    # Unsolved state must be rejected
    assert buf.add_solved_state(IntegralState.from_integrand(X), tier=1) is False

    assert len(buf) == 2
    rec_t3 = buf.records[1]
    assert isinstance(rec_t3, TrajectoryRecord)
    assert rec_t3.tier == 3
    assert rec_t3.source == "mcts"
    assert [s["steps_remaining"] for s in rec_t3.steps] == list(
        range(len(rec_t3.steps), 0, -1)
    )
    # Every recorded expr_srepr must parse cleanly back into a SymPy expression
    for step in rec_t3.steps:
        assert isinstance(sp.sympify(step["expr_srepr"]), sp.Basic)

    stats = buf.stats()
    assert stats["num_trajectories"] == 2
    assert stats["total_steps"] == len(s_t1.history) + len(s_t3.history)
    assert stats["by_tier"] == {1: 1, 3: 1}
    assert stats["by_source"] == {"bfs": 1, "mcts": 1}

    out_path = tmp_path / "trajectories.jsonl"
    buf.save_jsonl(out_path)
    assert out_path.exists()
    assert not out_path.with_name(f"{out_path.name}.tmp").exists()

    reloaded = ReplayBuffer.load_jsonl(out_path)
    assert len(reloaded) == 2
    assert reloaded.records == buf.records
    assert reloaded.stats() == stats
    # Deduplication survives reload
    assert reloaded.add_solved_state(s_t1, tier=1, source="bfs") is False

    # Sampling behavior
    rng1 = np.random.default_rng(7)
    rng2 = np.random.default_rng(7)
    assert reloaded.sample(2, rng=rng1) == reloaded.sample(2, rng=rng2)
    assert len(reloaded.sample(5, rng=np.random.default_rng(1))) == 5
    assert reloaded.sample(0) == []

    with pytest.raises(ValueError):
        reloaded.sample(-1)
    with pytest.raises(ValueError):
        ReplayBuffer().sample(1)
