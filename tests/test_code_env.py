"""CPU unit tests for env_code/, data_code/, and configs/v3_synthesis.yaml."""

from __future__ import annotations

import ast
from pathlib import Path
import time

import numpy as np
import pytest
import torch

from data_code.generator import CodeProblemGenerator, CodeSynthesisProblem, _TASK_BY_NAME
from data_code.procedural import ProceduralCodeGenerator
from env_code.rules import (
    BOOL_RULES,
    CodeRuleID,
    EXPR_RULES,
    STMT_RULES,
    apply_code_rule,
    get_legal_code_actions,
)
from env_code.state import CodeSynthesisState
from env_code.tokenizer import (
    CODE_VOCAB,
    HOLE_BOOL_TOKEN,
    HOLE_EXPR_TOKEN,
    HOLE_STMT_TOKEN,
    encode_synthesis_state,
    find_holes,
    has_holes,
    make_initial_program_ast,
)
from env_code.verifier import verify_program
from model.heads import QuintessaSystemOne
from model.transformer import ModelConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
V3_CONFIG_PATH = REPO_ROOT / "configs" / "v3_synthesis.yaml"


def test_zero_pytorch_imports_in_env_code_and_data_code() -> None:
    for folder in ("env_code", "data_code"):
        for py_file in (REPO_ROOT / folder).glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("torch"), f"{py_file} imports torch"
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert not mod.startswith("torch"), f"{py_file} imports from torch"


def test_code_vocab_and_encoding_zero_unk_tokens() -> None:
    assert CODE_VOCAB.pad_id == 0
    assert CODE_VOCAB.cls_id == 1
    assert "append" in CODE_VOCAB
    assert "VAR_7" in CODE_VOCAB
    assert "INT_OTHER" in CODE_VOCAB

    io_examples = [
        (([-5, 0, 2, 17],), [0, 2, 17]),
        (([],), []),
    ]
    init_ast = make_initial_program_ast()
    assert has_holes(init_ast) is True
    holes = find_holes(init_ast)
    assert len(holes) == 1
    assert holes[0][1] == HOLE_STMT_TOKEN

    tids, depths, parents = encode_synthesis_state(io_examples, init_ast)
    assert len(tids) == len(depths) == len(parents)
    assert tids[0] == CODE_VOCAB.cls_id
    assert depths[0] == 0
    assert parents[0] == -1
    assert CODE_VOCAB.unk_id not in tids
    for idx in range(1, len(tids)):
        assert 0 <= parents[idx] < idx
        assert depths[idx] >= 1


def test_leftmost_hole_masking_and_max_depth_limit() -> None:
    tree = make_initial_program_ast()
    actions = get_legal_code_actions(tree, max_depth=12)
    assert all(rid in STMT_RULES for _, rid in actions)
    assert len(actions) == len(STMT_RULES)

    # Expand to if __HOLE_BOOL__: __HOLE_STMT__ / __HOLE_STMT__ (multiple holes)
    p0 = find_holes(tree)[0][0]
    tree_if = apply_code_rule(tree, p0, CodeRuleID.STMT_IF_GUARD)
    # Original tree must remain untouched (pure function)
    assert len(find_holes(tree)) == 1

    holes = find_holes(tree_if)
    assert len(holes) == 3
    assert holes[0][1] == HOLE_BOOL_TOKEN
    bool_actions = get_legal_code_actions(tree_if, max_depth=12)
    assert all(path == holes[0][0] and rid in BOOL_RULES for path, rid in bool_actions)

    # Expand boolean hole -> leftmost becomes left <HOLE_EXPR>
    tree_cmp = apply_code_rule(tree_if, holes[0][0], CodeRuleID.BOOL_CMP_GT)
    expr_holes = find_holes(tree_cmp)
    assert expr_holes[0][1] == HOLE_EXPR_TOKEN
    expr_actions = get_legal_code_actions(tree_cmp, max_depth=12)
    assert all(path == expr_holes[0][0] and rid in EXPR_RULES for path, rid in expr_actions)

    # Depth guard prevents expansion at or beyond max_depth
    assert get_legal_code_actions(tree_cmp, max_depth=len(expr_holes[0][0])) == []


@pytest.mark.parametrize(
    ("task_name", "io_examples"),
    [
        ("sum_list", [(([1, 2, 3],), 6), (([-2, 0, 5],), 3), (([],), 0)]),
        ("filter_positive", [(([-3, 0, 4, -1, 7],), [4, 7]), (([],), [])]),
        ("max_element", [(([3, 9, -2, 5],), 9), (([-10, -3, -7],), -3)]),
    ],
)
def test_multistep_synthesis_and_state_immutability(
    task_name: str,
    io_examples: list[tuple[tuple, object]],
) -> None:
    gen = CodeProblemGenerator(seed=123)
    prob = gen.generate_problem(task_name=task_name, num_examples=3)

    state = CodeSynthesisState.from_io(io_examples, max_steps=24, max_depth=12)
    assert state.is_terminal is False
    assert state.is_solved is False

    seen_hashes = {hash(state)}
    cur = state
    for action in prob.reference_actions:
        legal = cur.get_legal_actions()
        assert action in legal
        nxt = cur.apply_action(action)
        assert nxt.step == cur.step + 1
        assert hash(nxt) not in seen_hashes
        seen_hashes.add(hash(nxt))
        cur = nxt

    assert cur.is_solved is True
    assert cur.is_terminal is True
    assert cur.pass_ratio == pytest.approx(1.0)
    assert cur.get_legal_actions() == []

    tids, depths, parents = cur.to_tensors()
    assert tids.dtype == np.int64
    assert depths.dtype == np.int64
    assert parents.dtype == np.int64
    assert CODE_VOCAB.unk_id not in tids.tolist()


def test_verify_program_partial_credit_safety_and_infinite_loop() -> None:
    # Partial credit: returns VAR_0[0] (passes on [5, 1] -> 5, fails on [1, 2] -> 2)
    partial_ast = ast.parse("def solve(VAR_0):\n    return VAR_0[0]")
    io_examples = [(([5, 1],), 5), (([1, 2],), 3), (([],), 0)]
    res = verify_program(partial_ast, io_examples)
    assert res.is_solved is False
    assert res.passed == 1
    assert res.total == 3
    assert res.pass_ratio == pytest.approx(1.0 / 3.0)

    # Safety: reject imports, dunders, open/eval
    bad_import = ast.parse("import os\ndef solve(VAR_0):\n    return 0")
    assert verify_program(bad_import, [(([1],), 0)]).is_solved is False

    bad_eval = ast.parse("def solve(VAR_0):\n    return eval('1')")
    assert verify_program(bad_eval, [(([1],), 1)]).is_solved is False

    bad_attr = ast.parse("def solve(VAR_0):\n    return VAR_0.pop()")
    assert verify_program(bad_attr, [(([1],), 1)]).is_solved is False

    # Infinite loop protection via sys.settrace step budget
    inf_ast = ast.parse("def solve(VAR_0):\n    while True:\n        VAR_1 = 0\n    return 0")
    t0 = time.perf_counter()
    inf_res = verify_program(inf_ast, [(([1, 2],), 0)], max_exec_steps=500)
    elapsed = time.perf_counter() - t0
    assert inf_res.is_solved is False
    assert inf_res.error is not None
    assert "max_exec_steps" in inf_res.error
    assert elapsed < 0.25


def test_code_problem_generator_all_tiers_and_tasks() -> None:
    gen = CodeProblemGenerator(seed=42)
    all_tasks = gen.list_tasks()
    assert len(all_tasks) >= 12
    for tier in (1, 2, 3):
        assert len(gen.list_tasks(tier=tier)) >= 3

    # Verify every single registered task passes replay verification
    for task_name in all_tasks:
        prob = gen.generate_problem(task_name=task_name, num_examples=4)
        assert isinstance(prob, CodeSynthesisProblem)
        state = CodeSynthesisState.from_io(prob.io_examples, max_steps=24)
        for act in prob.reference_actions:
            state = state.apply_action(act)
        assert state.is_solved is True
        assert state.pass_ratio == pytest.approx(1.0)
        tids, _, _ = state.to_tensors()
        assert CODE_VOCAB.unk_id not in tids.tolist()

    batch = gen.generate_batch(9, tiers=(1, 2, 3))
    assert len(batch) == 9
    assert {p.tier for p in batch} == {1, 2, 3}


def test_quintessa_system_one_v3_config_forward_pass() -> None:
    cfg = ModelConfig.from_yaml(V3_CONFIG_PATH)
    assert cfg.vocab_size == len(CODE_VOCAB)
    assert cfg.num_rules == len(CodeRuleID)

    model = QuintessaSystemOne(cfg)
    model.eval()
    params = model.count_parameters()
    assert 25_000_000 <= params <= 32_000_000

    gen = CodeProblemGenerator(seed=7)
    prob = gen.generate_problem(task_name="filter_positive", num_examples=4)
    st = CodeSynthesisState.from_io(prob.io_examples)
    tids, depths, parents = st.to_tensors()

    with torch.no_grad():
        out = model(
            token_ids=torch.from_numpy(tids).unsqueeze(0),
            depths=torch.from_numpy(depths).unsqueeze(0),
            parent_indices=torch.from_numpy(parents).unsqueeze(0),
            attention_mask=torch.ones((1, len(tids)), dtype=torch.bool),
        )
    assert out.choice_logits.shape == (1, len(tids), cfg.num_rules)
    assert out.choice_probs.shape == (1, len(tids) * cfg.num_rules)
    assert out.score.shape == (1,)
    assert 0.0 <= float(out.score[0].item()) <= 1.0


def test_procedural_code_generator_diversity_and_ood_guard() -> None:
    excluded = {"sum_of_squares", "clamp_nonnegative", "even_index_sum"}
    proc_gen = ProceduralCodeGenerator(seed=42)
    probs = proc_gen.generate(count=25, exclude_tasks=excluded)

    assert len(probs) == 25
    assert len({p.reference_code for p in probs}) == 25
    assert any(
        any(rid == CodeRuleID.STMT_IF_ELSE for _, rid in p.reference_actions)
        for p in probs
    )

    for p in probs:
        assert p.tier in (1, 2, 3)
        assert p.task_name.startswith("proc_")
        # Non-constant check
        outputs = [out for _, out in p.io_examples]
        assert not all(out == outputs[0] for out in outputs[1:])
        # Verified check
        assert verify_program(ast.parse(p.reference_code), p.io_examples).is_solved is True
        # Anti-leakage check: outputs must not match any excluded task on all probes
        for ex_name in excluded:
            spec = _TASK_BY_NAME[ex_name]
            ref_outs = [spec.reference_fn(list(inp[0])) for inp, _ in p.io_examples]
            assert outputs != ref_outs


def test_verify_program_soft_partial_credit_scoring() -> None:
    # 1. Exact match -> solved=True, soft_score=1.0
    exact_ast = ast.parse("def solve(VAR_0):\n    return [x if x > 0 else 0 for x in VAR_0]")
    # Note: list comprehension has no safety error; use plain for-loop matching grammar
    clamp_ast = ast.parse(
        "def solve(VAR_0):\n"
        "    VAR_1 = []\n"
        "    for VAR_2 in VAR_0:\n"
        "        if VAR_2 > 0:\n"
        "            VAR_1.append(VAR_2)\n"
        "        else:\n"
        "            VAR_1.append(0)\n"
        "    return VAR_1"
    )
    clamp_io = [(([-3, 0, 2, -1, 5],), [0, 0, 2, 0, 5])]
    res_exact = verify_program(clamp_ast, clamp_io)
    assert res_exact.is_solved is True
    assert res_exact.soft_score == pytest.approx(1.0)

    # 2. Partial list match (matches 3 of 5 elements -> e.g., copy VAR_0 directly)
    id_ast = ast.parse("def solve(VAR_0):\n    return VAR_0")
    res_list_partial = verify_program(id_ast, clamp_io)
    assert res_list_partial.is_solved is False
    assert res_list_partial.pass_ratio == pytest.approx(0.0)
    assert 0.0 < res_list_partial.soft_score < 0.86

    # 3. Scalar close vs far outputs (smooth monotonic closeness gradient, <= 0.80)
    scalar_io = [(([1, 2, 3],), 10)]
    ast_close = ast.parse("def solve(VAR_0):\n    return 9")
    ast_far = ast.parse("def solve(VAR_0):\n    return 100")
    res_close = verify_program(ast_close, scalar_io)
    res_far = verify_program(ast_far, scalar_io)
    assert res_close.is_solved is False
    assert res_far.is_solved is False
    assert 0.0 < res_far.soft_score < res_close.soft_score <= 0.80

    # 4. Wrong type & crash -> solved=False, soft_score=0.0
    wrong_type_ast = ast.parse("def solve(VAR_0):\n    return 0")
    res_wrong_type = verify_program(wrong_type_ast, clamp_io)
    assert res_wrong_type.is_solved is False
    assert res_wrong_type.soft_score == pytest.approx(0.0)

    crash_ast = ast.parse("def solve(VAR_0):\n    return 1 // 0")
    res_crash = verify_program(crash_ast, scalar_io)
    assert res_crash.is_solved is False
    assert res_crash.soft_score == pytest.approx(0.0)


def test_get_legal_code_actions_blocks_duplicate_consecutive_inits() -> None:
    from env_code.rules import apply_code_rule, get_legal_code_actions

    init_tree = ast.parse("def solve(VAR_0):\n    __HOLE_STMT__")
    for init_rule in (
        CodeRuleID.STMT_ASSIGN_VAR1_ZERO,
        CodeRuleID.STMT_ASSIGN_VAR1_EMPTY_LIST,
        CodeRuleID.STMT_ASSIGN_VAR1_FIRST,
    ):
        actions = get_legal_code_actions(init_tree)
        path = actions[0][0]
        next_tree = apply_code_rule(init_tree, path, init_rule)
        next_rules = {rid for _, rid in get_legal_code_actions(next_tree)}
        assert init_rule not in next_rules
