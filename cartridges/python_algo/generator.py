"""Curated 15-task benchmark & procedural multi-arg algorithm generator for python_algo.

Zero PyTorch imports allowed in cartridges/.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass
import random
from typing import Any, Callable, Sequence

from cartridges.base import ProblemSpec
from cartridges.python_algo.rules import (
    AlgoRuleID,
    apply_algo_rule,
    get_legal_algo_actions,
)
from cartridges.python_algo.tokenizer import (
    find_holes,
    has_holes,
    make_initial_algo_ast,
)
from cartridges.python_algo.verifier import (
    evaluate_algo_program,
    strict_results_equal,
    verify_algo_program,
)


@dataclass(frozen=True)
class AlgoProblemSpec(ProblemSpec):
    """ProblemSpec extended with explicit type signatures and constant slots."""

    arg_types: tuple[str, ...] = ("list[int]",)
    return_type: str = "int"
    constants: tuple[int, ...] = ()


@dataclass(frozen=True)
class _AlgoTaskTemplate:
    tier: int
    name: str
    arg_types: tuple[str, ...]
    return_type: str
    rule_sequence: tuple[AlgoRuleID, ...]
    reference_fn: Callable[..., Any]
    allow_empty: bool = True
    sample_io_fn: Callable[[random.Random], tuple[tuple[Any, ...], Any]] | None = None


def _is_sorted_ref(xs: list[int]) -> bool:
    return all(xs[i] <= xs[i + 1] for i in range(len(xs) - 1))


def _find_index_ref(xs: list[int], target: int) -> int:
    for i, x in enumerate(xs):
        if x == target:
            return i
    return -1


def _dot_product_ref(a: list[int], b: list[int]) -> int:
    return sum(a[i] * b[i] for i in range(min(len(a), len(b))))


def _prefix_sums_ref(xs: list[int]) -> list[int]:
    out: list[int] = []
    acc = 0
    for x in xs:
        acc += x
        out.append(acc)
    return out


def _contains_duplicate_ref(xs: list[int]) -> bool:
    seen: list[int] = []
    for x in xs:
        if x in seen:
            return True
        seen.append(x)
    return False


def _remove_duplicates_ref(xs: list[int]) -> list[int]:
    out: list[int] = []
    for x in xs:
        if x not in out:
            out.append(x)
    return out


def _count_frequencies_ref(xs: list[int]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for x in xs:
        counts[x] = counts.get(x, 0) + 1
    return counts


def _second_largest_ref(xs: list[int]) -> int:
    first = xs[0]
    second = -1
    for x in xs:
        if x > first:
            second = first
            first = x
        elif x > second and x != first:
            second = x
    return second


def _merge_alternating_ref(a: list[int], b: list[int]) -> list[int]:
    out: list[int] = []
    for i in range(min(len(a), len(b))):
        out.append(a[i])
        out.append(b[i])
    return out


def _count_gt_k_ref(xs: list[int], k: int) -> int:
    return sum(1 for x in xs if x > k)


def _two_sum_ref(xs: list[int], target: int) -> list[int]:
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            if xs[i] + xs[j] == target:
                return [i, j]
    return []


def _list_intersection_ref(a: list[int], b: list[int]) -> list[int]:
    out: list[int] = []
    for x in a:
        for j in range(len(b)):
            if x == b[j] and x not in out:
                out.append(x)
    return out


def _max_adjacent_diff_ref(xs: list[int]) -> int:
    best = 0
    for i in range(len(xs) - 1):
        d = abs(xs[i] - xs[i + 1])
        if d > best:
            best = d
    return best


def _has_pair_with_sum_ref(xs: list[int], target: int) -> bool:
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            if xs[i] + xs[j] == target:
                return True
    return False


def _filter_gt_k_ref(xs: list[int], k: int) -> list[int]:
    return [x for x in xs if x > k]


_R = AlgoRuleID

_ALGO_TASKS: tuple[_AlgoTaskTemplate, ...] = (
    # ---------------- Tier 1 ----------------
    _AlgoTaskTemplate(
        tier=1,
        name="is_sorted",
        arg_types=("list[int]",),
        return_type="bool",
        rule_sequence=(
            _R.STMT_FOR_VAR5_RANGE_LEN0_M1,
            _R.STMT_IF_GUARD,
            _R.BOOL_CMP_GT,
            _R.EXPR_SUBSCRIPT_VAR0_VAR5,
            _R.EXPR_SUBSCRIPT_VAR0_VAR5P1,
            _R.STMT_RETURN_FALSE,
            _R.STMT_CLOSE,
            _R.STMT_RETURN_TRUE,
        ),
        reference_fn=_is_sorted_ref,
        allow_empty=True,
    ),
    _AlgoTaskTemplate(
        tier=1,
        name="find_index",
        arg_types=("list[int]", "int"),
        return_type="int",
        rule_sequence=(
            _R.STMT_FOR_VAR5_RANGE_LEN0,
            _R.STMT_IF_GUARD,
            _R.BOOL_CMP_EQ,
            _R.EXPR_SUBSCRIPT_VAR0_VAR5,
            _R.EXPR_VAR_1,
            _R.STMT_RETURN_EXPR,
            _R.EXPR_VAR_5,
            _R.STMT_CLOSE,
            _R.STMT_RETURN_NEG1,
        ),
        reference_fn=_find_index_ref,
        allow_empty=True,
    ),
    _AlgoTaskTemplate(
        tier=1,
        name="dot_product",
        arg_types=("list[int]", "list[int]"),
        return_type="int",
        rule_sequence=(
            _R.STMT_INIT_VAR3_ZERO,
            _R.STMT_FOR_VAR5_RANGE_MIN_LEN,
            _R.STMT_AUG_ADD_VAR3,
            _R.EXPR_BINOP_MULT,
            _R.EXPR_SUBSCRIPT_VAR0_VAR5,
            _R.EXPR_SUBSCRIPT_VAR1_VAR5,
            _R.STMT_CLOSE,
            _R.STMT_RETURN_EXPR,
            _R.EXPR_VAR_3,
        ),
        reference_fn=_dot_product_ref,
        allow_empty=True,
    ),
    _AlgoTaskTemplate(
        tier=1,
        name="prefix_sums",
        arg_types=("list[int]",),
        return_type="list[int]",
        rule_sequence=(
            _R.STMT_INIT_VAR3_EMPTY_LIST,
            _R.STMT_INIT_VAR4_ZERO,
            _R.STMT_FOR_VAR5_ELEM,
            _R.STMT_AUG_ADD_VAR4,
            _R.EXPR_VAR_5,
            _R.STMT_APPEND_VAR3,
            _R.EXPR_VAR_4,
            _R.STMT_CLOSE,
            _R.STMT_RETURN_EXPR,
            _R.EXPR_VAR_3,
        ),
        reference_fn=_prefix_sums_ref,
        allow_empty=True,
    ),
    _AlgoTaskTemplate(
        tier=1,
        name="contains_duplicate",
        arg_types=("list[int]",),
        return_type="bool",
        rule_sequence=(
            _R.STMT_INIT_VAR3_EMPTY_LIST,
            _R.STMT_FOR_VAR5_ELEM,
            _R.STMT_IF_GUARD,
            _R.BOOL_IN_VAR3,
            _R.EXPR_VAR_5,
            _R.STMT_RETURN_TRUE,
            _R.STMT_APPEND_VAR3,
            _R.EXPR_VAR_5,
            _R.STMT_CLOSE,
            _R.STMT_RETURN_FALSE,
        ),
        reference_fn=_contains_duplicate_ref,
        allow_empty=True,
    ),
    # ---------------- Tier 2 ----------------
    _AlgoTaskTemplate(
        tier=2,
        name="remove_duplicates",
        arg_types=("list[int]",),
        return_type="list[int]",
        rule_sequence=(
            _R.STMT_INIT_VAR3_EMPTY_LIST,
            _R.STMT_FOR_VAR5_ELEM,
            _R.STMT_IF_GUARD,
            _R.BOOL_NOT_IN_VAR3,
            _R.EXPR_VAR_5,
            _R.STMT_APPEND_VAR3,
            _R.EXPR_VAR_5,
            _R.STMT_CLOSE,
            _R.STMT_CLOSE,
            _R.STMT_RETURN_EXPR,
            _R.EXPR_VAR_3,
        ),
        reference_fn=_remove_duplicates_ref,
        allow_empty=True,
    ),
    _AlgoTaskTemplate(
        tier=2,
        name="count_frequencies",
        arg_types=("list[int]",),
        return_type="dict[int, int]",
        rule_sequence=(
            _R.STMT_INIT_VAR3_EMPTY_DICT,
            _R.STMT_FOR_VAR5_ELEM,
            _R.STMT_DICT_INC_VAR3,
            _R.STMT_CLOSE,
            _R.STMT_RETURN_EXPR,
            _R.EXPR_VAR_3,
        ),
        reference_fn=_count_frequencies_ref,
        allow_empty=True,
    ),
    _AlgoTaskTemplate(
        tier=2,
        name="second_largest",
        arg_types=("list[int]",),
        return_type="int",
        rule_sequence=(
            _R.STMT_INIT_VAR3_FIRST,
            _R.STMT_INIT_VAR4_NEG1,
            _R.STMT_FOR_VAR5_ELEM,
            _R.STMT_IF_ELSE,
            _R.BOOL_CMP_GT,
            _R.EXPR_VAR_5,
            _R.EXPR_VAR_3,
            _R.STMT_ASSIGN_VAR4_EXPR,
            _R.EXPR_VAR_3,
            _R.STMT_ASSIGN_VAR3_EXPR,
            _R.EXPR_VAR_5,
            _R.STMT_CLOSE,
            _R.STMT_IF_GUARD,
            _R.BOOL_AND,
            _R.BOOL_CMP_GT,
            _R.EXPR_VAR_5,
            _R.EXPR_VAR_4,
            _R.BOOL_CMP_NEQ,
            _R.EXPR_VAR_5,
            _R.EXPR_VAR_3,
            _R.STMT_ASSIGN_VAR4_EXPR,
            _R.EXPR_VAR_5,
            _R.STMT_CLOSE,
            _R.STMT_CLOSE,
            _R.STMT_CLOSE,
            _R.STMT_RETURN_EXPR,
            _R.EXPR_VAR_4,
        ),
        reference_fn=_second_largest_ref,
        allow_empty=False,
    ),
    _AlgoTaskTemplate(
        tier=2,
        name="merge_alternating",
        arg_types=("list[int]", "list[int]"),
        return_type="list[int]",
        rule_sequence=(
            _R.STMT_INIT_VAR3_EMPTY_LIST,
            _R.STMT_FOR_VAR5_RANGE_MIN_LEN,
            _R.STMT_APPEND_VAR3,
            _R.EXPR_SUBSCRIPT_VAR0_VAR5,
            _R.STMT_APPEND_VAR3,
            _R.EXPR_SUBSCRIPT_VAR1_VAR5,
            _R.STMT_CLOSE,
            _R.STMT_RETURN_EXPR,
            _R.EXPR_VAR_3,
        ),
        reference_fn=_merge_alternating_ref,
        allow_empty=True,
    ),
    _AlgoTaskTemplate(
        tier=2,
        name="count_greater_than_k",
        arg_types=("list[int]", "int"),
        return_type="int",
        rule_sequence=(
            _R.STMT_INIT_VAR3_ZERO,
            _R.STMT_FOR_VAR5_ELEM,
            _R.STMT_IF_GUARD,
            _R.BOOL_CMP_GT,
            _R.EXPR_VAR_5,
            _R.EXPR_VAR_1,
            _R.STMT_AUG_ADD_VAR3,
            _R.EXPR_INT_1,
            _R.STMT_CLOSE,
            _R.STMT_CLOSE,
            _R.STMT_RETURN_EXPR,
            _R.EXPR_VAR_3,
        ),
        reference_fn=_count_gt_k_ref,
        allow_empty=True,
    ),
    # ---------------- Tier 3 ----------------
    _AlgoTaskTemplate(
        tier=3,
        name="two_sum",
        arg_types=("list[int]", "int"),
        return_type="list[int]",
        rule_sequence=(
            _R.STMT_FOR_VAR5_RANGE_LEN0,
            _R.STMT_FOR_VAR6_RANGE_V5P1,
            _R.STMT_IF_GUARD,
            _R.BOOL_CMP_EQ,
            _R.EXPR_BINOP_ADD,
            _R.EXPR_SUBSCRIPT_VAR0_VAR5,
            _R.EXPR_SUBSCRIPT_VAR0_VAR6,
            _R.EXPR_VAR_1,
            _R.STMT_RETURN_EXPR,
            _R.EXPR_LIST_PAIR_V5_V6,
            _R.STMT_CLOSE,
            _R.STMT_CLOSE,
            _R.STMT_RETURN_EMPTY_LIST,
        ),
        reference_fn=_two_sum_ref,
        allow_empty=True,
    ),
    _AlgoTaskTemplate(
        tier=3,
        name="list_intersection",
        arg_types=("list[int]", "list[int]"),
        return_type="list[int]",
        rule_sequence=(
            _R.STMT_INIT_VAR3_EMPTY_LIST,
            _R.STMT_FOR_VAR5_ELEM,
            _R.STMT_FOR_VAR6_RANGE_LEN1,
            _R.STMT_IF_GUARD,
            _R.BOOL_AND,
            _R.BOOL_CMP_EQ,
            _R.EXPR_VAR_5,
            _R.EXPR_SUBSCRIPT_VAR1_VAR6,
            _R.BOOL_NOT_IN_VAR3,
            _R.EXPR_VAR_5,
            _R.STMT_APPEND_VAR3,
            _R.EXPR_VAR_5,
            _R.STMT_CLOSE,
            _R.STMT_CLOSE,
            _R.STMT_CLOSE,
            _R.STMT_RETURN_EXPR,
            _R.EXPR_VAR_3,
        ),
        reference_fn=_list_intersection_ref,
        allow_empty=True,
    ),
    _AlgoTaskTemplate(
        tier=3,
        name="max_adjacent_diff",
        arg_types=("list[int]",),
        return_type="int",
        rule_sequence=(
            _R.STMT_INIT_VAR3_ZERO,
            _R.STMT_FOR_VAR5_RANGE_LEN0_M1,
            _R.STMT_IF_GUARD,
            _R.BOOL_CMP_GT,
            _R.EXPR_ABS,
            _R.EXPR_BINOP_SUB,
            _R.EXPR_SUBSCRIPT_VAR0_VAR5,
            _R.EXPR_SUBSCRIPT_VAR0_VAR5P1,
            _R.EXPR_VAR_3,
            _R.STMT_ASSIGN_VAR3_EXPR,
            _R.EXPR_ABS,
            _R.EXPR_BINOP_SUB,
            _R.EXPR_SUBSCRIPT_VAR0_VAR5,
            _R.EXPR_SUBSCRIPT_VAR0_VAR5P1,
            _R.STMT_CLOSE,
            _R.STMT_CLOSE,
            _R.STMT_RETURN_EXPR,
            _R.EXPR_VAR_3,
        ),
        reference_fn=_max_adjacent_diff_ref,
        allow_empty=True,
    ),
    _AlgoTaskTemplate(
        tier=3,
        name="has_pair_with_sum",
        arg_types=("list[int]", "int"),
        return_type="bool",
        rule_sequence=(
            _R.STMT_FOR_VAR5_RANGE_LEN0,
            _R.STMT_FOR_VAR6_RANGE_V5P1,
            _R.STMT_IF_GUARD,
            _R.BOOL_CMP_EQ,
            _R.EXPR_BINOP_ADD,
            _R.EXPR_SUBSCRIPT_VAR0_VAR5,
            _R.EXPR_SUBSCRIPT_VAR0_VAR6,
            _R.EXPR_VAR_1,
            _R.STMT_RETURN_TRUE,
            _R.STMT_CLOSE,
            _R.STMT_CLOSE,
            _R.STMT_RETURN_FALSE,
        ),
        reference_fn=_has_pair_with_sum_ref,
        allow_empty=True,
    ),
    _AlgoTaskTemplate(
        tier=3,
        name="filter_greater_than_k",
        arg_types=("list[int]", "int"),
        return_type="list[int]",
        rule_sequence=(
            _R.STMT_INIT_VAR3_EMPTY_LIST,
            _R.STMT_FOR_VAR5_ELEM,
            _R.STMT_IF_GUARD,
            _R.BOOL_CMP_GT,
            _R.EXPR_VAR_5,
            _R.EXPR_VAR_1,
            _R.STMT_APPEND_VAR3,
            _R.EXPR_VAR_5,
            _R.STMT_CLOSE,
            _R.STMT_CLOSE,
            _R.STMT_RETURN_EXPR,
            _R.EXPR_VAR_3,
        ),
        reference_fn=_filter_gt_k_ref,
        allow_empty=True,
    ),
)

_TASK_BY_NAME: dict[str, _AlgoTaskTemplate] = {t.name: t for t in _ALGO_TASKS}


def _replay_algo_trace(
    arity: int,
    rule_sequence: Sequence[AlgoRuleID],
) -> tuple[ast.AST, list[tuple[tuple[int, ...], AlgoRuleID]]]:
    tree: ast.AST = make_initial_algo_ast(arity=arity)
    actions: list[tuple[tuple[int, ...], AlgoRuleID]] = []
    for rid in rule_sequence:
        holes = find_holes(tree)
        if not holes:
            raise RuntimeError(f"No holes left before applying {rid.name}")
        hole_path = holes[0][0]
        actions.append((hole_path, rid))
        tree = apply_algo_rule(tree, hole_path, rid)
    if has_holes(tree):
        raise RuntimeError(f"Unfilled holes remain after replay: {find_holes(tree)}")
    return tree, actions


def _sample_list(rng: random.Random, min_len: int = 0, max_len: int = 6, low: int = -5, high: int = 9) -> list[int]:
    length = rng.randint(min_len, max_len)
    return [rng.randint(low, high) for _ in range(length)]


def _sample_inputs_for_task(
    rng: random.Random,
    spec: _AlgoTaskTemplate,
    randomize_io: bool = True,
) -> list[tuple[Any, ...]]:
    num_examples = rng.randint(3, 5) if randomize_io else 4
    inputs: list[tuple[Any, ...]] = []
    seen: set[Any] = set()

    def _add_if_new(args: tuple[Any, ...]) -> None:
        key = tuple(tuple(a) if isinstance(a, list) else a for a in args)
        if key not in seen:
            seen.add(key)
            inputs.append(args)

    # Seed balanced domain-specific edge cases
    if spec.name == "is_sorted":
        _add_if_new(([1, 2, 3, 5],))
        _add_if_new(([3, 1, 4],))
        if spec.allow_empty and randomize_io and rng.random() < 0.7:
            _add_if_new(([],))
    elif spec.name in ("contains_duplicate", "remove_duplicates", "count_frequencies"):
        xs = _sample_list(rng, min_len=4, max_len=6, low=0, high=4)
        if len(set(xs)) == len(xs):
            xs[-1] = xs[0]
        _add_if_new((xs,))
        _add_if_new(([1, 2, 3, 4],))
        if spec.allow_empty and rng.random() < 0.6:
            _add_if_new(([],))
    elif spec.name in ("two_sum", "has_pair_with_sum"):
        xs = _sample_list(rng, min_len=4, max_len=6, low=0, high=8)
        i, j = rng.sample(range(len(xs)), 2)
        _add_if_new((xs, xs[i] + xs[j]))
        _add_if_new(([1, 2, 3], 10))
    elif spec.name == "find_index":
        xs = _sample_list(rng, min_len=3, max_len=6, low=0, high=8)
        _add_if_new((xs, xs[rng.randrange(len(xs))]))
        _add_if_new(([1, 2, 3], 9))
    elif spec.name == "second_largest":
        _add_if_new(([2, 7, 4, 9, 1],))
        _add_if_new(([5, 5, 3],))
        _add_if_new(([1, 4, 8],))
    elif spec.name == "list_intersection":
        a = _sample_list(rng, min_len=3, max_len=5, low=0, high=5)
        b = _sample_list(rng, min_len=3, max_len=5, low=0, high=5)
        _add_if_new((a, b))
        _add_if_new(([1, 2], [3, 4]))

    attempts = 0
    while len(inputs) < num_examples and attempts < 60:
        attempts += 1
        args_list: list[Any] = []
        for at in spec.arg_types:
            if at == "list[int]":
                min_l = 0 if (spec.allow_empty and rng.random() < 0.25) else (2 if spec.name == "second_largest" else 1)
                low = 0 if spec.name == "second_largest" else -5
                args_list.append(_sample_list(rng, min_len=min_l, max_len=6, low=low, high=9))
            else:
                args_list.append(rng.randint(-3, 9))
        _add_if_new(tuple(args_list))

    if randomize_io:
        rng.shuffle(inputs)
    return inputs[:num_examples]


class AlgoProblemGenerator:
    """Randomized generator for the 15 curated Tiers 1-3 algorithmic benchmark tasks."""

    def __init__(self, seed: int = 42, randomize_io: bool = True) -> None:
        self._rng = random.Random(seed)
        self.randomize_io = bool(randomize_io)
        self._counter = 0

    def list_tasks(self, tier: int | None = None) -> list[str]:
        if tier is None:
            return [t.name for t in _ALGO_TASKS]
        return [t.name for t in _ALGO_TASKS if t.tier == tier]

    def generate_problem(
        self,
        tier: int | None = None,
        task_name: str | None = None,
        rng: random.Random | None = None,
    ) -> AlgoProblemSpec:
        active_rng = rng if rng is not None else self._rng
        if task_name is not None:
            if task_name not in _TASK_BY_NAME:
                raise ValueError(f"Unknown python_algo task: {task_name!r}")
            spec = _TASK_BY_NAME[task_name]
        else:
            candidates = (
                [t for t in _ALGO_TASKS if t.tier == int(tier)]
                if tier is not None
                else list(_ALGO_TASKS)
            )
            if not candidates:
                raise ValueError(f"No python_algo tasks for tier={tier!r}")
            spec = active_rng.choice(candidates)

        self._counter += 1
        sampled_inputs = _sample_inputs_for_task(
            active_rng, spec, randomize_io=self.randomize_io
        )
        io_examples: list[tuple[tuple[Any, ...], Any]] = [
            (args, spec.reference_fn(*(copy.deepcopy(a) for a in args)))
            for args in sampled_inputs
        ]

        tree, actions = _replay_algo_trace(len(spec.arg_types), spec.rule_sequence)
        v_res = verify_algo_program(tree, io_examples)
        if not v_res.solved:
            raise RuntimeError(
                f"Reference trace for {spec.name!r} failed verification: {v_res.error}\n{v_res.output}"
            )

        return AlgoProblemSpec(
            problem_id=f"algo_t{spec.tier}_{spec.name}_{self._counter:06d}",
            tier=spec.tier,
            task_name=spec.name,
            io_examples=tuple(io_examples),
            reference_code=v_res.output,
            reference_actions=tuple(actions),
            arg_types=spec.arg_types,
            return_type=spec.return_type,
            constants=(),
        )


def _is_valid_algo_output(val: Any) -> bool:
    if isinstance(val, bool):
        return True
    if isinstance(val, int):
        return -1000 <= val <= 1000
    if isinstance(val, list):
        return len(val) <= 12 and all(
            isinstance(x, int) and not isinstance(x, bool) and -1000 <= x <= 1000
            for x in val
        )
    if isinstance(val, dict):
        return len(val) <= 10 and all(
            isinstance(k, int)
            and not isinstance(k, bool)
            and isinstance(v, int)
            and not isinstance(v, bool)
            and -1000 <= v <= 1000
            for k, v in val.items()
        )
    return False


class ProceduralAlgoGenerator:
    """Top-down procedural sampler for diverse multi-arg / dict / nested-loop tasks."""

    def __init__(self, seed: int = 1337, randomize_io: bool = True) -> None:
        self._rng = random.Random(seed)
        self.randomize_io = bool(randomize_io)

    def _sample_signature(self) -> tuple[str, ...]:
        return self._rng.choice(
            [
                ("list[int]",),
                ("list[int]", "int"),
                ("list[int]", "list[int]"),
            ]
        )

    def _sample_probes(self, arg_types: tuple[str, ...]) -> list[tuple[Any, ...]]:
        num = self._rng.randint(3, 5) if self.randomize_io else 4
        probes: list[tuple[Any, ...]] = []
        for idx in range(num):
            args: list[Any] = []
            for at in arg_types:
                if at == "list[int]":
                    length = self._rng.randint(3, 5) if idx == 0 else self._rng.randint(2, 5)
                    args.append([self._rng.randint(-4, 6) for _ in range(length)])
                else:
                    args.append(self._rng.randint(-2, 6))
            probes.append(tuple(args))
        if self.randomize_io:
            self._rng.shuffle(probes)
        return probes

    def _sample_program(
        self,
        arg_types: tuple[str, ...],
        max_steps: int = 14,
    ) -> tuple[ast.AST, list[tuple[tuple[int, ...], AlgoRuleID]]] | None:
        tree: ast.AST = make_initial_algo_ast(len(arg_types))
        actions: list[tuple[tuple[int, ...], AlgoRuleID]] = []

        for step_idx in range(max_steps):
            holes = find_holes(tree)
            if not holes:
                return tree, actions
            legal = get_legal_algo_actions(
                tree,
                arity=len(arg_types),
                arg_types=arg_types,
                has_constants=0,
                max_depth=12,
            )
            if not legal:
                return None

            hole_path, hole_tok = holes[0]
            rules = [rid for _, rid in legal]
            remaining = max_steps - step_idx

            if remaining <= len(holes) + 1:
                if _R.STMT_CLOSE in rules:
                    chosen = _R.STMT_CLOSE
                elif _R.STMT_RETURN_EXPR in rules:
                    chosen = _R.STMT_RETURN_EXPR
                elif _R.EXPR_VAR_3 in rules:
                    chosen = _R.EXPR_VAR_3
                elif _R.EXPR_VAR_5 in rules:
                    chosen = _R.EXPR_VAR_5
                elif _R.EXPR_INT_0 in rules:
                    chosen = _R.EXPR_INT_0
                else:
                    chosen = self._rng.choice(rules)
            elif hole_tok == "<HOLE_STMT>":
                preferred = [
                    r
                    for r in (
                        _R.STMT_INIT_VAR3_ZERO,
                        _R.STMT_INIT_VAR3_EMPTY_LIST,
                        _R.STMT_INIT_VAR3_EMPTY_DICT,
                        _R.STMT_FOR_VAR5_ELEM,
                        _R.STMT_FOR_VAR5_RANGE_LEN0,
                        _R.STMT_IF_GUARD,
                        _R.STMT_AUG_ADD_VAR3,
                        _R.STMT_APPEND_VAR3,
                        _R.STMT_DICT_INC_VAR3,
                        _R.STMT_RETURN_EXPR,
                        _R.STMT_RETURN_TRUE,
                        _R.STMT_RETURN_FALSE,
                        _R.STMT_CLOSE,
                    )
                    if r in rules
                ]
                chosen = self._rng.choice(preferred if preferred else rules)
            elif hole_tok == "<HOLE_BOOL>":
                preferred = [
                    r
                    for r in (
                        _R.BOOL_CMP_GT,
                        _R.BOOL_CMP_LT,
                        _R.BOOL_CMP_EQ,
                        _R.BOOL_CMP_NEQ,
                        _R.BOOL_IN_VAR3,
                        _R.BOOL_NOT_IN_VAR3,
                    )
                    if r in rules
                ]
                chosen = self._rng.choice(preferred if preferred else rules)
            else:
                preferred = [
                    r
                    for r in (
                        _R.EXPR_VAR_3,
                        _R.EXPR_VAR_5,
                        _R.EXPR_VAR_1,
                        _R.EXPR_SUBSCRIPT_VAR0_VAR5,
                        _R.EXPR_SUBSCRIPT_VAR1_VAR5,
                        _R.EXPR_INT_0,
                        _R.EXPR_INT_1,
                        _R.EXPR_INT_2,
                        _R.EXPR_BINOP_ADD,
                        _R.EXPR_BINOP_MULT,
                        _R.EXPR_BINOP_SUB,
                        _R.EXPR_ABS,
                    )
                    if r in rules
                ]
                chosen = self._rng.choice(preferred if preferred else rules)

            actions.append((hole_path, chosen))
            tree = apply_algo_rule(tree, hole_path, chosen)

        return (tree, actions) if not has_holes(tree) else None

    def _infer_return_type(self, outputs: Sequence[Any]) -> str:
        first = outputs[0]
        if isinstance(first, bool):
            return "bool"
        if isinstance(first, dict):
            return "dict[int, int]"
        if isinstance(first, list):
            return "list[int]"
        return "int"

    def generate(
        self,
        count: int,
        exclude_tasks: set[str] | None = None,
        max_attempts: int | None = None,
    ) -> list[AlgoProblemSpec]:
        """Generate `count` unique, verified, non-excluded procedural AlgoProblemSpecs."""
        if count <= 0:
            return []

        excluded = [
            _TASK_BY_NAME[name.strip()]
            for name in (exclude_tasks or set())
            if name.strip() in _TASK_BY_NAME
        ]
        budget = max_attempts if max_attempts is not None else max(count * 80, 400)
        results: list[AlgoProblemSpec] = []
        seen_code: set[str] = set()

        for _ in range(budget):
            if len(results) >= count:
                break

            arg_types = self._sample_signature()
            sampled = self._sample_program(arg_types, max_steps=14)
            if sampled is None:
                continue
            tree, actions = sampled
            probes = self._sample_probes(arg_types)

            outputs, code_str, err = evaluate_algo_program(tree, probes)
            if err is not None or outputs is None:
                continue
            if not all(_is_valid_algo_output(o) for o in outputs):
                continue
            # Reject constant outputs
            if all(strict_results_equal(o, outputs[0]) for o in outputs[1:]):
                continue
            # Reject identity to VAR_0
            if all(strict_results_equal(o, inp[0]) for o, inp in zip(outputs, probes)):
                continue
            if code_str in seen_code:
                continue

            # OOD anti-leakage guard against excluded benchmark tasks
            leaked = False
            for spec in excluded:
                if spec.arg_types != arg_types:
                    continue
                try:
                    ref_outs = [
                        spec.reference_fn(*(copy.deepcopy(a) for a in inp))
                        for inp in probes
                    ]
                except Exception:
                    continue
                if all(strict_results_equal(o, ro) for o, ro in zip(outputs, ref_outs)):
                    leaked = True
                    break
            if leaked:
                continue

            io_examples = tuple((inp, out) for inp, out in zip(probes, outputs))
            v_res = verify_algo_program(tree, io_examples)
            if not v_res.solved:
                continue

            n_steps = len(actions)
            tier = 1 if n_steps <= 8 else (2 if n_steps <= 11 else 3)
            seen_code.add(code_str)
            idx = len(results)
            results.append(
                AlgoProblemSpec(
                    problem_id=f"algo_proc_t{tier}_{idx:06d}",
                    tier=tier,
                    task_name=f"algo_proc_{idx}",
                    io_examples=io_examples,
                    reference_code=code_str,
                    reference_actions=tuple(actions),
                    arg_types=arg_types,
                    return_type=self._infer_return_type(outputs),
                    constants=(),
                )
            )

        return results
