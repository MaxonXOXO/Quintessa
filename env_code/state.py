"""Immutable, hashable MCTS search state for Python AST program synthesis.

Zero PyTorch imports allowed in env_code/.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from env_code.rules import CodeRuleID, apply_code_rule, get_legal_code_actions
from env_code.tokenizer import (
    encode_synthesis_state_with_paths,
    has_holes,
    make_initial_program_ast,
)
from env_code.verifier import CodeVerifyResult, verify_program

AstPath = tuple[int, ...]
CodeAction = tuple[AstPath, CodeRuleID]


def _freeze_for_hash(value: Any) -> Any:
    if isinstance(value, list):
        return ("__list__", tuple(_freeze_for_hash(x) for x in value))
    if isinstance(value, tuple):
        return ("__tuple__", tuple(_freeze_for_hash(x) for x in value))
    if isinstance(value, dict):
        return (
            "__dict__",
            tuple(sorted((k, _freeze_for_hash(v)) for k, v in value.items())),
        )
    return value


@dataclass(frozen=True)
class CodeSynthesisState:
    """Immutable search state for top-down Python AST synthesis."""

    io_examples: tuple[tuple[tuple[Any, ...], Any], ...]
    tree: ast.AST = field(default_factory=make_initial_program_ast)
    step: int = 0
    max_steps: int = 24
    max_depth: int = 12
    max_exec_steps: int = 5000
    history: tuple[tuple[AstPath, int], ...] = ()
    is_solved: bool = False
    pass_ratio: float = 0.0
    soft_score: float = 0.0
    verify_result: CodeVerifyResult | None = None

    def __post_init__(self) -> None:
        if self.step < 0:
            raise ValueError(f"step must be >= 0, got {self.step}")
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}")
        if self.max_depth < 1:
            raise ValueError(f"max_depth must be >= 1, got {self.max_depth}")

        frozen_io = tuple(
            (tuple(copy.deepcopy(x) for x in inputs), copy.deepcopy(output))
            for inputs, output in self.io_examples
        )
        object.__setattr__(self, "io_examples", frozen_io)
        object.__setattr__(self, "tree", copy.deepcopy(self.tree))

        normalized_history = tuple(
            (tuple(int(i) for i in path), int(rid))
            for path, rid in self.history
        )
        object.__setattr__(self, "history", normalized_history)

    def __hash__(self) -> int:
        return hash(
            (
                self.canonical_key,
                _freeze_for_hash(self.io_examples),
                self.step,
                self.max_steps,
                self.history,
                self.is_solved,
                self.pass_ratio,
            )
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CodeSynthesisState):
            return NotImplemented
        return (
            self.canonical_key == other.canonical_key
            and _freeze_for_hash(self.io_examples) == _freeze_for_hash(other.io_examples)
            and self.step == other.step
            and self.max_steps == other.max_steps
            and self.history == other.history
            and self.is_solved == other.is_solved
            and self.pass_ratio == other.pass_ratio
        )

    @classmethod
    def from_io(
        cls,
        io_examples: Sequence[tuple[Sequence[Any], Any]],
        max_steps: int = 24,
        max_depth: int = 12,
        max_exec_steps: int = 5000,
    ) -> CodeSynthesisState:
        """Create an initial CodeSynthesisState from I/O specification pairs."""
        normalized_io = tuple(
            (tuple(inputs), output) for inputs, output in io_examples
        )
        return cls(
            io_examples=normalized_io,
            tree=make_initial_program_ast(),
            step=0,
            max_steps=max_steps,
            max_depth=max_depth,
            max_exec_steps=max_exec_steps,
            history=(),
            is_solved=False,
            pass_ratio=0.0,
            verify_result=None,
        )

    @classmethod
    def from_problem(
        cls,
        problem_or_io: Any,
        max_steps: int = 24,
        max_depth: int = 12,
        max_exec_steps: int = 5000,
    ) -> CodeSynthesisState:
        """Create an initial CodeSynthesisState from a CodeSynthesisProblem or I/O list."""
        io_examples = (
            problem_or_io.io_examples
            if hasattr(problem_or_io, "io_examples")
            else problem_or_io
        )
        return cls.from_io(
            io_examples=io_examples,
            max_steps=max_steps,
            max_depth=max_depth,
            max_exec_steps=max_exec_steps,
        )

    @property
    def step_count(self) -> int:
        """Alias for step matching IntegralState."""
        return self.step

    @property
    def has_holes(self) -> bool:
        """Return True if the AST still contains unfilled typed holes."""
        return has_holes(self.tree)

    @property
    def is_terminal(self) -> bool:
        """Return True if solved, out of steps, or AST has no remaining holes."""
        return self.is_solved or self.step >= self.max_steps or (not self.has_holes)

    @property
    def canonical_key(self) -> str:
        """Deterministic AST dump string for MCTS transposition cycle detection."""
        return ast.dump(self.tree, include_attributes=False)

    def get_legal_actions(self) -> list[CodeAction]:
        """Return legal (node_path, CodeRuleID) actions for the leftmost hole."""
        if self.is_terminal:
            return []
        return get_legal_code_actions(self.tree, max_depth=self.max_depth)

    def apply_action(self, action: tuple[AstPath, int | CodeRuleID]) -> CodeSynthesisState:
        """Purely apply (node_path, rule_id) and verify if all AST holes are filled."""
        node_path, raw_rule = action
        rule_id = CodeRuleID(int(raw_rule))
        new_tree = apply_code_rule(self.tree, node_path, rule_id)

        solved = False
        ratio = 0.0
        soft = 0.0
        v_res: CodeVerifyResult | None = None
        if not has_holes(new_tree):
            v_res = verify_program(
                new_tree,
                self.io_examples,
                max_exec_steps=self.max_exec_steps,
            )
            solved = v_res.is_solved
            ratio = v_res.pass_ratio
            soft = v_res.soft_score

        return CodeSynthesisState(
            io_examples=self.io_examples,
            tree=new_tree,
            step=self.step + 1,
            max_steps=self.max_steps,
            max_depth=self.max_depth,
            max_exec_steps=self.max_exec_steps,
            history=self.history + ((tuple(int(i) for i in node_path), int(rule_id)),),
            is_solved=solved,
            pass_ratio=ratio,
            soft_score=soft,
            verify_result=v_res,
        )

    def to_tensors_with_paths(
        self,
        max_io_examples: int = 4,
        max_list_items: int = 8,
        max_seq_len: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[tuple[int, ...], int]]:
        """Serialize state into numpy arrays and return AST node_path -> position map."""
        tids, depths, parents, path_to_pos = encode_synthesis_state_with_paths(
            io_examples=self.io_examples,
            partial_ast=self.tree,
            max_io_examples=max_io_examples,
            max_list_items=max_list_items,
        )
        if max_seq_len is not None and len(tids) > max_seq_len:
            raise ValueError(
                f"Encoded state length {len(tids)} exceeds max_seq_len {max_seq_len}"
            )
        return (
            np.asarray(tids, dtype=np.int64),
            np.asarray(depths, dtype=np.int64),
            np.asarray(parents, dtype=np.int64),
            path_to_pos,
        )

    def to_tensors(
        self,
        max_io_examples: int = 4,
        max_list_items: int = 8,
        max_seq_len: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Serialize state into int64 numpy arrays (token_ids, depths, parent_indices)."""
        tids, depths, parents, _ = self.to_tensors_with_paths(
            max_io_examples=max_io_examples,
            max_list_items=max_list_items,
            max_seq_len=max_seq_len,
        )
        return tids, depths, parents
