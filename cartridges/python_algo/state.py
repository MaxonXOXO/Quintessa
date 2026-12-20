"""Immutable, hashable MCTS search state for multi-arg algorithmic Python synthesis.

Zero PyTorch imports allowed in cartridges/.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from cartridges.base import VerificationResult
from cartridges.python_algo.rules import (
    AlgoRuleID,
    apply_algo_rule,
    get_legal_algo_actions,
)
from cartridges.python_algo.tokenizer import (
    encode_algo_state_with_paths,
    has_holes,
    make_initial_algo_ast,
)
from cartridges.python_algo.verifier import verify_algo_program

AstPath = tuple[int, ...]
AlgoAction = tuple[AstPath, AlgoRuleID]


def _freeze_for_hash(value: Any) -> Any:
    if isinstance(value, list):
        return ("__list__", tuple(_freeze_for_hash(x) for x in value))
    if isinstance(value, tuple):
        return ("__tuple__", tuple(_freeze_for_hash(x) for x in value))
    if isinstance(value, dict):
        return (
            "__dict__",
            tuple(sorted((_freeze_for_hash(k), _freeze_for_hash(v)) for k, v in value.items())),
        )
    if isinstance(value, bool):
        return ("__bool__", value)
    return value


@dataclass(frozen=True)
class AlgoSynthesisState:
    """Immutable search state for top-down multi-arg algorithmic Python synthesis."""

    io_examples: tuple[tuple[tuple[Any, ...], Any], ...]
    arg_types: tuple[str, ...] = ("list[int]",)
    return_type: str = "int"
    constants: tuple[int, ...] = ()
    tree: ast.AST = field(default_factory=lambda: make_initial_algo_ast(1))
    step: int = 0
    max_steps: int = 32
    max_depth: int = 16
    max_exec_steps: int = 10000
    max_seq_len: int = 384
    history: tuple[tuple[AstPath, int], ...] = ()
    is_solved: bool = False
    pass_ratio: float = 0.0
    soft_score: float = 0.0
    verify_result: VerificationResult | None = None

    def __post_init__(self) -> None:
        frozen_io = tuple(
            (tuple(copy.deepcopy(x) for x in inputs), copy.deepcopy(output))
            for inputs, output in self.io_examples
        )
        object.__setattr__(self, "io_examples", frozen_io)
        object.__setattr__(self, "arg_types", tuple(str(t) for t in self.arg_types))
        object.__setattr__(self, "constants", tuple(int(c) for c in self.constants))
        object.__setattr__(self, "tree", copy.deepcopy(self.tree))
        object.__setattr__(
            self,
            "history",
            tuple((tuple(int(i) for i in p), int(r)) for p, r in self.history),
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.canonical_key,
                _freeze_for_hash(self.io_examples),
                self.arg_types,
                self.return_type,
                self.constants,
                self.step,
                self.max_steps,
                self.history,
                self.is_solved,
                self.pass_ratio,
            )
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AlgoSynthesisState):
            return NotImplemented
        return (
            self.canonical_key == other.canonical_key
            and _freeze_for_hash(self.io_examples) == _freeze_for_hash(other.io_examples)
            and self.arg_types == other.arg_types
            and self.return_type == other.return_type
            and self.constants == other.constants
            and self.step == other.step
            and self.max_steps == other.max_steps
            and self.history == other.history
            and self.is_solved == other.is_solved
            and self.pass_ratio == other.pass_ratio
        )

    @property
    def arity(self) -> int:
        return len(self.arg_types)

    @classmethod
    def from_io(
        cls,
        io_examples: Sequence[tuple[Sequence[Any], Any]],
        arg_types: Sequence[str] = ("list[int]",),
        return_type: str = "int",
        constants: Sequence[int] = (),
        max_steps: int = 32,
        max_depth: int = 16,
        max_exec_steps: int = 10000,
        max_seq_len: int = 384,
    ) -> AlgoSynthesisState:
        """Create an initial AlgoSynthesisState from typed multi-arg I/O examples."""
        at = tuple(arg_types)
        return cls(
            io_examples=tuple((tuple(inp), out) for inp, out in io_examples),
            arg_types=at,
            return_type=return_type,
            constants=tuple(constants),
            tree=make_initial_algo_ast(len(at)),
            step=0,
            max_steps=max_steps,
            max_depth=max_depth,
            max_exec_steps=max_exec_steps,
            max_seq_len=max_seq_len,
        )

    @property
    def step_count(self) -> int:
        return self.step

    @property
    def has_holes(self) -> bool:
        return has_holes(self.tree)

    @property
    def is_terminal(self) -> bool:
        return self.is_solved or self.step >= self.max_steps or (not self.has_holes)

    @property
    def canonical_key(self) -> str:
        return ast.dump(self.tree, include_attributes=False)

    def unparse(self) -> str:
        return ast.unparse(self.tree)

    def get_legal_actions(self) -> list[AlgoAction]:
        if self.is_terminal:
            return []
        return get_legal_algo_actions(
            self.tree,
            arity=self.arity,
            arg_types=self.arg_types,
            has_constants=len(self.constants),
            max_depth=self.max_depth,
        )

    def apply_action(self, action: tuple[AstPath, int | AlgoRuleID]) -> AlgoSynthesisState:
        node_path, raw_rule = action
        rule_id = AlgoRuleID(int(raw_rule))
        new_tree = apply_algo_rule(self.tree, node_path, rule_id)

        solved = False
        ratio = 0.0
        soft = 0.0
        v_res: VerificationResult | None = None
        if not has_holes(new_tree):
            v_res = verify_algo_program(
                new_tree,
                self.io_examples,
                constants=self.constants,
                max_exec_steps=self.max_exec_steps,
            )
            solved = v_res.solved
            ratio = v_res.pass_ratio
            soft = v_res.soft_score

        return AlgoSynthesisState(
            io_examples=self.io_examples,
            arg_types=self.arg_types,
            return_type=self.return_type,
            constants=self.constants,
            tree=new_tree,
            step=self.step + 1,
            max_steps=self.max_steps,
            max_depth=self.max_depth,
            max_exec_steps=self.max_exec_steps,
            max_seq_len=self.max_seq_len,
            history=self.history + ((tuple(int(i) for i in node_path), int(rule_id)),),
            is_solved=solved,
            pass_ratio=ratio,
            soft_score=soft,
            verify_result=v_res,
        )

    def to_tensors_with_paths(
        self,
        max_seq_len: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[tuple[int, ...], int]]:
        limit = self.max_seq_len if max_seq_len is None else int(max_seq_len)
        tids, depths, parents, path_to_pos = encode_algo_state_with_paths(
            io_examples=self.io_examples,
            partial_ast=self.tree,
            arg_types=self.arg_types,
            return_type=self.return_type,
            constants=self.constants,
            max_seq_len=limit,
        )
        return (
            np.asarray(tids, dtype=np.int64),
            np.asarray(depths, dtype=np.int64),
            np.asarray(parents, dtype=np.int64),
            path_to_pos,
        )

    def to_tensors(
        self,
        max_seq_len: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tids, depths, parents, _ = self.to_tensors_with_paths(max_seq_len=max_seq_len)
        return tids, depths, parents
