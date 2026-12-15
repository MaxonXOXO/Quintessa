"""Curriculum generator for Tiers 1-3 List & Integer AST synthesis tasks.

Zero PyTorch imports allowed in data_code/.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import random
from typing import Any, Callable, Sequence

from env_code.rules import CodeRuleID, apply_code_rule
from env_code.tokenizer import find_holes, make_initial_program_ast
from env_code.verifier import verify_program


@dataclass(frozen=True)
class CodeSynthesisProblem:
    """Single verifiable Python synthesis problem with ground-truth AST trajectory."""

    problem_id: str
    tier: int
    task_name: str
    io_examples: list[tuple[tuple, object]]
    reference_code: str
    reference_actions: list[tuple[tuple[int, ...], CodeRuleID]]


@dataclass(frozen=True)
class _TaskSpec:
    tier: int
    name: str
    allow_empty: bool
    rule_sequence: tuple[CodeRuleID, ...]
    reference_fn: Callable[[list[int]], Any]


_TASK_SPECS: tuple[_TaskSpec, ...] = (
    # Tier 1: Simple accumulations & elementwise maps
    _TaskSpec(
        tier=1,
        name="sum_list",
        allow_empty=True,
        rule_sequence=(
            CodeRuleID.STMT_ASSIGN_VAR1_ZERO,
            CodeRuleID.STMT_FOR_ELEM,
            CodeRuleID.STMT_AUG_ADD,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.STMT_RETURN_EXPR,
            CodeRuleID.EXPR_VAR_1,
        ),
        reference_fn=lambda xs: sum(xs),
    ),
    _TaskSpec(
        tier=1,
        name="sum_of_squares",
        allow_empty=True,
        rule_sequence=(
            CodeRuleID.STMT_ASSIGN_VAR1_ZERO,
            CodeRuleID.STMT_FOR_ELEM,
            CodeRuleID.STMT_AUG_ADD,
            CodeRuleID.EXPR_BINOP_MULT,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.STMT_RETURN_EXPR,
            CodeRuleID.EXPR_VAR_1,
        ),
        reference_fn=lambda xs: sum(x * x for x in xs),
    ),
    _TaskSpec(
        tier=1,
        name="double_elements",
        allow_empty=True,
        rule_sequence=(
            CodeRuleID.STMT_ASSIGN_VAR1_EMPTY_LIST,
            CodeRuleID.STMT_FOR_ELEM,
            CodeRuleID.STMT_APPEND_VAR1,
            CodeRuleID.EXPR_BINOP_MULT,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.EXPR_INT_2,
            CodeRuleID.STMT_RETURN_EXPR,
            CodeRuleID.EXPR_VAR_1,
        ),
        reference_fn=lambda xs: [x * 2 for x in xs],
    ),
    _TaskSpec(
        tier=1,
        name="increment_elements",
        allow_empty=True,
        rule_sequence=(
            CodeRuleID.STMT_ASSIGN_VAR1_EMPTY_LIST,
            CodeRuleID.STMT_FOR_ELEM,
            CodeRuleID.STMT_APPEND_VAR1,
            CodeRuleID.EXPR_BINOP_ADD,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.EXPR_INT_1,
            CodeRuleID.STMT_RETURN_EXPR,
            CodeRuleID.EXPR_VAR_1,
        ),
        reference_fn=lambda xs: [x + 1 for x in xs],
    ),
    _TaskSpec(
        tier=1,
        name="square_elements",
        allow_empty=True,
        rule_sequence=(
            CodeRuleID.STMT_ASSIGN_VAR1_EMPTY_LIST,
            CodeRuleID.STMT_FOR_ELEM,
            CodeRuleID.STMT_APPEND_VAR1,
            CodeRuleID.EXPR_BINOP_MULT,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.STMT_RETURN_EXPR,
            CodeRuleID.EXPR_VAR_1,
        ),
        reference_fn=lambda xs: [x * x for x in xs],
    ),
    # Tier 2: Filtering & conditional counting
    _TaskSpec(
        tier=2,
        name="filter_positive",
        allow_empty=True,
        rule_sequence=(
            CodeRuleID.STMT_ASSIGN_VAR1_EMPTY_LIST,
            CodeRuleID.STMT_FOR_ELEM,
            CodeRuleID.STMT_IF_GUARD,
            CodeRuleID.BOOL_CMP_GT,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.EXPR_INT_0,
            CodeRuleID.STMT_APPEND_VAR1,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.STMT_CLOSE,
            CodeRuleID.STMT_RETURN_EXPR,
            CodeRuleID.EXPR_VAR_1,
        ),
        reference_fn=lambda xs: [x for x in xs if x > 0],
    ),
    _TaskSpec(
        tier=2,
        name="filter_even",
        allow_empty=True,
        rule_sequence=(
            CodeRuleID.STMT_ASSIGN_VAR1_EMPTY_LIST,
            CodeRuleID.STMT_FOR_ELEM,
            CodeRuleID.STMT_IF_GUARD,
            CodeRuleID.BOOL_CMP_EQ,
            CodeRuleID.EXPR_BINOP_MOD,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.EXPR_INT_2,
            CodeRuleID.EXPR_INT_0,
            CodeRuleID.STMT_APPEND_VAR1,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.STMT_CLOSE,
            CodeRuleID.STMT_RETURN_EXPR,
            CodeRuleID.EXPR_VAR_1,
        ),
        reference_fn=lambda xs: [x for x in xs if x % 2 == 0],
    ),
    _TaskSpec(
        tier=2,
        name="filter_nonzero",
        allow_empty=True,
        rule_sequence=(
            CodeRuleID.STMT_ASSIGN_VAR1_EMPTY_LIST,
            CodeRuleID.STMT_FOR_ELEM,
            CodeRuleID.STMT_IF_GUARD,
            CodeRuleID.BOOL_CMP_NEQ,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.EXPR_INT_0,
            CodeRuleID.STMT_APPEND_VAR1,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.STMT_CLOSE,
            CodeRuleID.STMT_RETURN_EXPR,
            CodeRuleID.EXPR_VAR_1,
        ),
        reference_fn=lambda xs: [x for x in xs if x != 0],
    ),
    _TaskSpec(
        tier=2,
        name="count_positive",
        allow_empty=True,
        rule_sequence=(
            CodeRuleID.STMT_ASSIGN_VAR1_ZERO,
            CodeRuleID.STMT_FOR_ELEM,
            CodeRuleID.STMT_IF_GUARD,
            CodeRuleID.BOOL_CMP_GT,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.EXPR_INT_0,
            CodeRuleID.STMT_AUG_ADD,
            CodeRuleID.EXPR_INT_1,
            CodeRuleID.STMT_CLOSE,
            CodeRuleID.STMT_RETURN_EXPR,
            CodeRuleID.EXPR_VAR_1,
        ),
        reference_fn=lambda xs: sum(1 for x in xs if x > 0),
    ),
    _TaskSpec(
        tier=2,
        name="count_even",
        allow_empty=True,
        rule_sequence=(
            CodeRuleID.STMT_ASSIGN_VAR1_ZERO,
            CodeRuleID.STMT_FOR_ELEM,
            CodeRuleID.STMT_IF_GUARD,
            CodeRuleID.BOOL_CMP_EQ,
            CodeRuleID.EXPR_BINOP_MOD,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.EXPR_INT_2,
            CodeRuleID.EXPR_INT_0,
            CodeRuleID.STMT_AUG_ADD,
            CodeRuleID.EXPR_INT_1,
            CodeRuleID.STMT_CLOSE,
            CodeRuleID.STMT_RETURN_EXPR,
            CodeRuleID.EXPR_VAR_1,
        ),
        reference_fn=lambda xs: sum(1 for x in xs if x % 2 == 0),
    ),
    _TaskSpec(
        tier=2,
        name="sum_positive",
        allow_empty=True,
        rule_sequence=(
            CodeRuleID.STMT_ASSIGN_VAR1_ZERO,
            CodeRuleID.STMT_FOR_ELEM,
            CodeRuleID.STMT_IF_GUARD,
            CodeRuleID.BOOL_CMP_GT,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.EXPR_INT_0,
            CodeRuleID.STMT_AUG_ADD,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.STMT_CLOSE,
            CodeRuleID.STMT_RETURN_EXPR,
            CodeRuleID.EXPR_VAR_1,
        ),
        reference_fn=lambda xs: sum(x for x in xs if x > 0),
    ),
    # Tier 3: Extrema, if/else, and index-aware loops
    _TaskSpec(
        tier=3,
        name="max_element",
        allow_empty=False,
        rule_sequence=(
            CodeRuleID.STMT_ASSIGN_VAR1_FIRST,
            CodeRuleID.STMT_FOR_ELEM,
            CodeRuleID.STMT_IF_GUARD,
            CodeRuleID.BOOL_CMP_GT,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.EXPR_VAR_1,
            CodeRuleID.STMT_ASSIGN_VAR1_EXPR,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.STMT_CLOSE,
            CodeRuleID.STMT_RETURN_EXPR,
            CodeRuleID.EXPR_VAR_1,
        ),
        reference_fn=lambda xs: max(xs),
    ),
    _TaskSpec(
        tier=3,
        name="min_element",
        allow_empty=False,
        rule_sequence=(
            CodeRuleID.STMT_ASSIGN_VAR1_FIRST,
            CodeRuleID.STMT_FOR_ELEM,
            CodeRuleID.STMT_IF_GUARD,
            CodeRuleID.BOOL_CMP_LT,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.EXPR_VAR_1,
            CodeRuleID.STMT_ASSIGN_VAR1_EXPR,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.STMT_CLOSE,
            CodeRuleID.STMT_RETURN_EXPR,
            CodeRuleID.EXPR_VAR_1,
        ),
        reference_fn=lambda xs: min(xs),
    ),
    _TaskSpec(
        tier=3,
        name="index_weighted_sum",
        allow_empty=True,
        rule_sequence=(
            CodeRuleID.STMT_ASSIGN_VAR1_ZERO,
            CodeRuleID.STMT_FOR_RANGE_LEN,
            CodeRuleID.STMT_AUG_ADD,
            CodeRuleID.EXPR_BINOP_MULT,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.EXPR_SUBSCRIPT_VAR0_VAR2,
            CodeRuleID.STMT_RETURN_EXPR,
            CodeRuleID.EXPR_VAR_1,
        ),
        reference_fn=lambda xs: sum(i * xs[i] for i in range(len(xs))),
    ),
    _TaskSpec(
        tier=3,
        name="clamp_nonnegative",
        allow_empty=True,
        rule_sequence=(
            CodeRuleID.STMT_ASSIGN_VAR1_EMPTY_LIST,
            CodeRuleID.STMT_FOR_ELEM,
            CodeRuleID.STMT_IF_ELSE,
            CodeRuleID.BOOL_CMP_GT,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.EXPR_INT_0,
            CodeRuleID.STMT_APPEND_VAR1,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.STMT_APPEND_VAR1,
            CodeRuleID.EXPR_INT_0,
            CodeRuleID.STMT_RETURN_EXPR,
            CodeRuleID.EXPR_VAR_1,
        ),
        reference_fn=lambda xs: [x if x > 0 else 0 for x in xs],
    ),
    _TaskSpec(
        tier=3,
        name="even_index_sum",
        allow_empty=True,
        rule_sequence=(
            CodeRuleID.STMT_ASSIGN_VAR1_ZERO,
            CodeRuleID.STMT_FOR_RANGE_LEN,
            CodeRuleID.STMT_IF_GUARD,
            CodeRuleID.BOOL_CMP_EQ,
            CodeRuleID.EXPR_BINOP_MOD,
            CodeRuleID.EXPR_VAR_2,
            CodeRuleID.EXPR_INT_2,
            CodeRuleID.EXPR_INT_0,
            CodeRuleID.STMT_AUG_ADD,
            CodeRuleID.EXPR_SUBSCRIPT_VAR0_VAR2,
            CodeRuleID.STMT_CLOSE,
            CodeRuleID.STMT_RETURN_EXPR,
            CodeRuleID.EXPR_VAR_1,
        ),
        reference_fn=lambda xs: sum(xs[i] for i in range(len(xs)) if i % 2 == 0),
    ),
)

_TASK_BY_NAME: dict[str, _TaskSpec] = {spec.name: spec for spec in _TASK_SPECS}


def _replay_rule_sequence(
    rule_sequence: Sequence[CodeRuleID],
) -> tuple[ast.AST, list[tuple[tuple[int, ...], CodeRuleID]]]:
    tree: ast.AST = make_initial_program_ast()
    actions: list[tuple[tuple[int, ...], CodeRuleID]] = []
    for rid in rule_sequence:
        holes = find_holes(tree)
        if not holes:
            raise RuntimeError(f"No remaining holes before applying {rid.name}")
        hole_path = holes[0][0]
        actions.append((hole_path, rid))
        tree = apply_code_rule(tree, hole_path, rid)
    if find_holes(tree):
        raise RuntimeError(f"Unfilled holes remain after replay: {find_holes(tree)}")
    return tree, actions


class CodeProblemGenerator:
    """Randomized generator of verifiable Tiers 1-3 Python synthesis problems."""

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)
        self._counter = 0

    def list_tasks(self, tier: int | None = None) -> list[str]:
        if tier is None:
            return [spec.name for spec in _TASK_SPECS]
        return [spec.name for spec in _TASK_SPECS if spec.tier == tier]

    def _sample_io_examples(
        self, spec: _TaskSpec, num_examples: int
    ) -> list[tuple[tuple, object]]:
        examples: list[tuple[tuple, object]] = []
        seen_inputs: set[tuple[int, ...]] = set()

        # Include an empty-list edge case for a fraction of valid tasks
        if spec.allow_empty and num_examples >= 3 and self._rng.random() < 0.5:
            seen_inputs.add(())
            examples.append((([],), spec.reference_fn([])))

        # Ensure mixed-sign / zero edge cases appear regularly
        while len(examples) < num_examples:
            min_len = 1 if not spec.allow_empty else 1
            length = self._rng.randint(min_len, 7)
            vals = [self._rng.randint(-8, 10) for _ in range(length)]
            if len(examples) == 0 and length >= 3:
                # Guarantee at least one negative, zero, and positive value across examples
                vals[0] = self._rng.randint(-8, -1)
                vals[1] = 0
                vals[2] = self._rng.randint(1, 10)
            key = tuple(vals)
            if key in seen_inputs:
                continue
            seen_inputs.add(key)
            examples.append(((vals,), spec.reference_fn(vals)))

        return examples

    def generate_problem(
        self,
        tier: int | None = None,
        task_name: str | None = None,
        num_examples: int = 4,
    ) -> CodeSynthesisProblem:
        """Generate a single verified CodeSynthesisProblem."""
        if num_examples < 1:
            raise ValueError(f"num_examples must be >= 1, got {num_examples}")

        if task_name is not None:
            if task_name not in _TASK_BY_NAME:
                raise ValueError(f"Unknown task_name: {task_name!r}")
            spec = _TASK_BY_NAME[task_name]
        else:
            candidates = (
                [s for s in _TASK_SPECS if s.tier == tier]
                if tier is not None
                else list(_TASK_SPECS)
            )
            if not candidates:
                raise ValueError(f"No tasks available for tier={tier!r}")
            spec = self._rng.choice(candidates)

        self._counter += 1
        io_examples = self._sample_io_examples(spec, num_examples=num_examples)
        tree, actions = _replay_rule_sequence(spec.rule_sequence)
        v_res = verify_program(tree, io_examples)
        if not v_res.is_solved:
            raise RuntimeError(
                f"Reference trajectory for {spec.name} failed verification: {v_res.error}"
            )

        return CodeSynthesisProblem(
            problem_id=f"code_t{spec.tier}_{spec.name}_{self._counter:06d}",
            tier=spec.tier,
            task_name=spec.name,
            io_examples=io_examples,
            reference_code=v_res.code,
            reference_actions=actions,
        )

    def generate_batch(
        self,
        n: int,
        tiers: Sequence[int] = (1, 2, 3),
        num_examples: int = 4,
    ) -> list[CodeSynthesisProblem]:
        """Generate n verified synthesis problems sampled across the specified tiers."""
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        valid_tiers = [int(t) for t in tiers]
        if not valid_tiers:
            raise ValueError("tiers must be non-empty")

        problems: list[CodeSynthesisProblem] = []
        for idx in range(n):
            tier = valid_tiers[idx % len(valid_tiers)]
            problems.append(self.generate_problem(tier=tier, num_examples=num_examples))
        return problems
