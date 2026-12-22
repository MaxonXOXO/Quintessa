"""Unit tests for Quintessa v4.2 Pass 1 — cartridges/python_algo/."""

from __future__ import annotations

import ast
import subprocess
import sys

import pytest

from cartridges import (
    CartridgeProtocol,
    CartridgeRegistry,
    get_manifest,
    load_cartridge,
)
from cartridges.naming import apply_heuristic_renames
from cartridges.python_algo import (
    ALGO_VOCAB,
    AlgoProblemGenerator,
    AlgoRuleID,
    AlgoSynthesisState,
    ProceduralAlgoGenerator,
    get_legal_algo_actions,
    make_initial_algo_ast,
    verify_algo_program,
)
from search.mcts import MCTS, SearchConfig


EXPECTED_15_TASKS = (
    "is_sorted",
    "find_index",
    "dot_product",
    "prefix_sums",
    "contains_duplicate",
    "remove_duplicates",
    "count_frequencies",
    "second_largest",
    "merge_alternating",
    "count_greater_than_k",
    "two_sum",
    "list_intersection",
    "max_adjacent_diff",
    "has_pair_with_sum",
    "filter_greater_than_k",
)


def test_python_algo_import_is_strictly_pytorch_free() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import cartridges.python_algo; "
                "assert 'torch' not in sys.modules, 'torch was imported by python_algo!'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


def test_registry_discovers_python_algo_and_manifest_matches() -> None:
    reg = CartridgeRegistry()
    names = reg.list_cartridges()
    assert "python_algo" in names

    m = get_manifest("python_algo")
    assert m.name == "python_algo"
    assert m.vocab_size == len(ALGO_VOCAB)
    assert m.num_rules == len(AlgoRuleID)
    assert m.max_seq_len == 384
    assert m.default_adapter_path == "checkpoints/adapters/python_algo_v42.pt"

    cart = load_cartridge("python_algo")
    assert isinstance(cart, CartridgeProtocol)


def test_all_15_benchmark_tasks_replay_cleanly_zero_unk() -> None:
    gen = AlgoProblemGenerator(seed=42, randomize_io=True)
    cart = load_cartridge("python_algo")
    unk_id = ALGO_VOCAB.unk_id

    tasks = gen.list_tasks()
    assert len(tasks) == 15
    assert set(tasks) == set(EXPECTED_15_TASKS)

    for task_name in EXPECTED_15_TASKS:
        spec = gen.generate_problem(task_name=task_name)
        state = cart.initial_state(spec)
        assert isinstance(state, AlgoSynthesisState)

        for action in spec.reference_actions:
            enc = cart.encode(state)
            assert len(enc.tokens) <= 384, f"{task_name} exceeded 384 tokens: {len(enc.tokens)}"
            assert unk_id not in enc.tokens, f"{task_name} emitted <UNK> token!"
            legal = cart.legal_actions(state)
            assert action in legal, (
                f"{task_name}: gold action {action[1].name} not legal at {action[0]}"
            )
            state = cart.step(state, action)

        assert cart.is_terminal(state), f"{task_name} did not reach terminal state"
        assert state.is_solved is True, (
            f"{task_name} failed solve:\n{state.unparse()}\n{state.verify_result}"
        )
        assert state.pass_ratio == pytest.approx(1.0)
        final_enc = cart.encode(state)
        assert len(final_enc.tokens) <= 384
        assert unk_id not in final_enc.tokens


def test_strict_bool_vs_int_verification() -> None:
    tree_return_1 = ast.parse("def solve(VAR_0):\n    return 1\n")
    io_bool = [(([1, 2, 3],), True), (([3, 2, 1],), False)]
    v = verify_algo_program(tree_return_1, io_bool)
    assert v.solved is False
    assert v.pass_ratio == 0.0
    assert v.soft_score == 0.0


def test_scope_and_arity_legal_action_masking() -> None:
    # 1-arg root state: VAR_1, VAR_2, break, CONST_0/1, dict ops must all be masked
    t1 = make_initial_algo_ast(arity=1)
    rules_stmt = {r for _, r in get_legal_algo_actions(t1, arity=1, has_constants=0)}
    assert AlgoRuleID.STMT_BREAK not in rules_stmt
    assert AlgoRuleID.STMT_FOR_VAR5_RANGE_MIN_LEN not in rules_stmt
    assert AlgoRuleID.STMT_FOR_VAR6_RANGE_V5P1 not in rules_stmt
    assert AlgoRuleID.STMT_FOR_VAR6_RANGE_LEN1 not in rules_stmt
    assert AlgoRuleID.STMT_DICT_SET_VAR3 not in rules_stmt
    assert AlgoRuleID.STMT_DICT_INC_VAR3 not in rules_stmt
    assert AlgoRuleID.STMT_APPEND_VAR3 not in rules_stmt

    # Inside return __HOLE_EXPR__ on 1-arg task: VAR_1, VAR_2, VAR_5, VAR_6, CONST_0/1 masked
    state = AlgoSynthesisState.from_io([(([1, 2],), 1)], arg_types=("list[int]",), return_type="int")
    root_path = state.get_legal_actions()[0][0]
    state = state.apply_action((root_path, AlgoRuleID.STMT_RETURN_EXPR))
    rules_expr = {r for _, r in state.get_legal_actions()}
    assert AlgoRuleID.EXPR_VAR_0 in rules_expr
    assert AlgoRuleID.EXPR_VAR_1 not in rules_expr
    assert AlgoRuleID.EXPR_VAR_2 not in rules_expr
    assert AlgoRuleID.EXPR_VAR_5 not in rules_expr
    assert AlgoRuleID.EXPR_VAR_6 not in rules_expr
    assert AlgoRuleID.EXPR_CONST_0 not in rules_expr
    assert AlgoRuleID.EXPR_CONST_1 not in rules_expr

    # With constants=(10, 20), CONST_0 and CONST_1 become legal
    state_c = AlgoSynthesisState.from_io(
        [(([1, 2],), 1)], arg_types=("list[int]",), return_type="int", constants=(10, 20)
    )
    root_path_c = state_c.get_legal_actions()[0][0]
    state_c = state_c.apply_action((root_path_c, AlgoRuleID.STMT_RETURN_EXPR))
    rules_expr_c = {r for _, r in state_c.get_legal_actions()}
    assert AlgoRuleID.EXPR_CONST_0 in rules_expr_c
    assert AlgoRuleID.EXPR_CONST_1 in rules_expr_c


def test_procedural_algo_generator_unique_and_exclude_tasks() -> None:
    proc = ProceduralAlgoGenerator(seed=1337, randomize_io=True)
    problems = proc.generate(count=8, exclude_tasks={"count_frequencies", "prefix_sums"})
    assert len(problems) >= 4
    codes = [p.reference_code for p in problems]
    assert len(set(codes)) == len(codes), "Expected unique generated programs"
    for p in problems:
        v = verify_algo_program(ast.parse(p.reference_code or ""), p.io_examples)
        assert v.solved is True


def test_mcts_smoke_on_algo_state() -> None:
    state = AlgoSynthesisState.from_io(
        [(([1, 2, 3],), True), (([3, 1],), False)],
        arg_types=("list[int]",),
        return_type="bool",
        max_steps=16,
    )

    def _uniform_eval(st, legal_actions=None):
        actions = st.get_legal_actions() if legal_actions is None else legal_actions
        if not actions:
            return {}, 0.0
        p = 1.0 / len(actions)
        return {a: p for a in actions}, 0.5

    def _uniform_batch(states):
        return [_uniform_eval(s) for s in states]

    mcts = MCTS(
        evaluator=_uniform_eval,
        config=SearchConfig(num_simulations=8, c_puct=1.5, max_steps=16),
        seed=0,
    )
    res_single = mcts.search(state)
    assert res_single.simulations_run >= 1

    res_batch = mcts.search_batch([state], num_simulations=8, batch_predict_fn=_uniform_batch)
    assert len(res_batch) == 1
    assert res_batch[0].simulations_run >= 1


def test_naming_heuristics_for_dict_and_nested_loops() -> None:
    freq_code = (
        "def solve(VAR_0):\n"
        "    VAR_3 = {}\n"
        "    for VAR_5 in VAR_0:\n"
        "        VAR_3[VAR_5] = VAR_3.get(VAR_5, 0) + 1\n"
        "    return VAR_3\n"
    )
    renamed_freq = apply_heuristic_renames(freq_code)
    assert "counts" in renamed_freq
    assert "item" in renamed_freq

    nested_code = (
        "def solve(VAR_0, VAR_1):\n"
        "    for VAR_5 in range(len(VAR_0)):\n"
        "        for VAR_6 in range(VAR_5 + 1, len(VAR_0)):\n"
        "            if VAR_0[VAR_5] + VAR_0[VAR_6] == VAR_1:\n"
        "                return [VAR_5, VAR_6]\n"
        "    return []\n"
    )
    renamed_nested = apply_heuristic_renames(nested_code)
    assert "for i in range" in renamed_nested
    assert "for j in range" in renamed_nested


def test_return_masked_directly_inside_for_but_allowed_in_if_and_top_level() -> None:
    return_rules = {
        AlgoRuleID.STMT_RETURN_EXPR,
        AlgoRuleID.STMT_RETURN_TRUE,
        AlgoRuleID.STMT_RETURN_FALSE,
        AlgoRuleID.STMT_RETURN_EMPTY_LIST,
        AlgoRuleID.STMT_RETURN_EMPTY_DICT,
        AlgoRuleID.STMT_RETURN_NEG1,
    }
    # 1. Top-level FunctionDef: all returns legal
    st = AlgoSynthesisState.from_io([(([1, 2],), 1)], arg_types=("list[int]",), return_type="int")
    top_rules = {r for _, r in st.get_legal_actions()}
    assert return_rules.issubset(top_rules)

    # 2. Directly inside For body: all returns masked out
    root_path = st.get_legal_actions()[0][0]
    st_for = st.apply_action((root_path, AlgoRuleID.STMT_FOR_VAR5_ELEM))
    for_rules = {r for _, r in st_for.get_legal_actions()}
    assert return_rules.isdisjoint(for_rules), f"Found return rules inside For: {return_rules & for_rules}"

    # 3. Inside For -> If guard: all returns legal again (for early returns)
    for_hole = st_for.get_legal_actions()[0][0]
    st_if = st_for.apply_action((for_hole, AlgoRuleID.STMT_IF_GUARD))
    st_if = st_if.apply_action((st_if.get_legal_actions()[0][0], AlgoRuleID.BOOL_CMP_GT))
    st_if = st_if.apply_action((st_if.get_legal_actions()[0][0], AlgoRuleID.EXPR_VAR_5))
    st_if = st_if.apply_action((st_if.get_legal_actions()[0][0], AlgoRuleID.EXPR_INT_0))
    if_body_rules = {r for _, r in st_if.get_legal_actions()}
    assert return_rules.issubset(if_body_rules)


def test_loop_hole_vs_top_level_hole_encoding_distinct() -> None:
    st_top = AlgoSynthesisState.from_io([(([1, 2],), 1)], arg_types=("list[int]",), return_type="int")
    top_hole_path = st_top.get_legal_actions()[0][0]
    _, top_depths, top_parents, top_map = st_top.to_tensors_with_paths()
    top_pos = top_map[top_hole_path]

    st_for = st_top.apply_action((top_hole_path, AlgoRuleID.STMT_FOR_VAR5_ELEM))
    for_hole_path = st_for.get_legal_actions()[0][0]
    _, for_depths, for_parents, for_map = st_for.to_tensors_with_paths()
    for_pos = for_map[for_hole_path]

    assert for_depths[for_pos] > top_depths[top_pos]
    assert for_parents[for_pos] != top_parents[top_pos]


def test_local_solver_honors_python_algo_max_steps() -> None:
    cart = load_cartridge("python_algo")
    assert getattr(cart, "max_steps", 0) >= 36


def test_model_encode_state_uses_algo_path_to_pos() -> None:
    from model.heads import QuintessaSystemOne
    from model.transformer import ModelConfig

    cfg = ModelConfig(
        vocab_size=len(ALGO_VOCAB),
        num_rules=len(AlgoRuleID),
        d_model=32,
        n_heads=2,
        n_layers=1,
        d_ff=64,
        max_seq_len=384,
        max_depth=16,
        dropout=0.0,
    )
    model = QuintessaSystemOne(cfg)
    st = AlgoSynthesisState.from_io(
        [(([1, 2, 3], 2), 1)],
        arg_types=("list[int]", "int"),
        return_type="int",
    )
    _, _, _, expected_map = st.to_tensors_with_paths(max_seq_len=384)
    _, _, _, actual_map, _ = model._encode_state_for_inference(st)
    assert actual_map == expected_map


def test_python_algo_parse_spec_coerces_json_string_dict_keys() -> None:
    cart = load_cartridge("python_algo")
    raw = (
        '{"io_examples": [[[1, 2, -2, 1], {"1": 2, "2": 1, "-2": 1}], [[], {}]], '
        '"arg_types": ["list[int]"], "return_type": "dict[int, int]"}'
    )
    spec = cart.parse_spec(raw)
    assert spec.io_examples[0][1] == {1: 2, 2: 1, -2: 1}
    assert all(type(k) is int for k in spec.io_examples[0][1].keys())

    # Also coerce int-string keys in dict input values
    raw_in = (
        '{"io_examples": [[{"3": 10, "-1": 5}, 15]], '
        '"arg_types": ["dict[int, int]"], "return_type": "int"}'
    )
    spec_in = cart.parse_spec(raw_in)
    assert spec_in.io_examples[0][0][0] == {3: 10, -1: 5}
    assert all(type(k) is int for k in spec_in.io_examples[0][0][0].keys())


def test_python_algo_parse_spec_normalizes_flat_multi_arg_tuples() -> None:
    cart = load_cartridge("python_algo")
    raw = (
        '{"io_examples": [[[2, 7, 11, 15], 9, [0, 1]], [[1, 2, 3], 10, []]], '
        '"arg_types": ["list[int]", "int"], "return_type": "list[int]"}'
    )
    spec = cart.parse_spec(raw)
    assert spec.io_examples[0] == (([2, 7, 11, 15], 9), [0, 1])
    assert spec.io_examples[1] == (([1, 2, 3], 10), [])

    # Explicit {"inputs": [...], "output": ...} object format
    raw_obj = (
        '{"io_examples": [{"inputs": [[2, 7, 11, 15], 9], "output": [0, 1]}], '
        '"arg_types": ["list[int]", "int"], "return_type": "list[int]"}'
    )
    spec_obj = cart.parse_spec(raw_obj)
    assert spec_obj.io_examples[0] == (([2, 7, 11, 15], 9), [0, 1])

    # Missing output (e.g., [[2, 7, 11, 15], 9]) must raise ValueError cleanly
    raw_missing = (
        '{"io_examples": [[[2, 7, 11, 15], 9]], '
        '"arg_types": ["list[int]", "int"], "return_type": "list[int]"}'
    )
    with pytest.raises(ValueError, match="missing its expected output"):
        cart.parse_spec(raw_missing)


def test_python_algo_symbolic_contracts_balanced_and_exact() -> None:
    cart = load_cartridge("python_algo")

    spec_dup = cart.parse_spec('{"spec": {"kind": "contains_duplicate"}}')
    outs_dup = {out for _inp, out in spec_dup.io_examples}
    assert outs_dup == {True, False}
    assert spec_dup.return_type == "bool"

    spec_sorted = cart.parse_spec('{"spec": {"kind": "is_sorted"}}')
    assert {out for _inp, out in spec_sorted.io_examples} == {True, False}

    spec_two = cart.parse_spec('{"spec": {"kind": "two_sum"}}')
    assert spec_two.arg_types == ("list[int]", "int")
    assert spec_two.return_type == "list[int]"
    assert any(out != [] for _inp, out in spec_two.io_examples)
    assert any(out == [] for _inp, out in spec_two.io_examples)
    for (xs, target), ans in spec_two.io_examples:
        if ans:
            assert xs[ans[0]] + xs[ans[1]] == target

    spec_freq = cart.parse_spec('{"spec": {"kind": "count_frequencies"}}')
    assert spec_freq.return_type == "dict[int, int]"
    for (xs,), counts in spec_freq.io_examples:
        assert all(type(k) is int for k in counts.keys())
        assert sum(counts.values()) == len(xs)

    spec_ck = cart.parse_spec('{"spec": {"kind": "count_k", "cmp": ">"}}')
    for (xs, k), out in spec_ck.io_examples:
        assert out == sum(1 for v in xs if v > k)

    # Parity checks for prefix_sums and second_largest (non-negative ints, matching generator)
    spec_ps = cart.parse_spec('{"spec": {"kind": "prefix_sums"}}')
    assert spec_ps.return_type == "list[int]"
    assert spec_ps.io_examples[-1] == (([],), [])

    spec_sl = cart.parse_spec('{"spec": {"kind": "second_largest"}}')
    assert spec_sl.return_type == "int"
    for (xs,), out in spec_sl.io_examples:
        assert all(v >= 0 for v in xs)
        assert out == sorted(set(xs), reverse=True)[1]
