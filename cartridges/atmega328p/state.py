"""Immutable, hashable MCTS search state for ATmega328P register synthesis.

Zero PyTorch imports allowed in cartridges/.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from cartridges.base import VerificationResult
from cartridges.atmega328p.rules import (
    AvrRuleID,
    get_legal_avr_actions,
    render_avr_c,
)
from cartridges.atmega328p.tokenizer import encode_avr_state_with_paths
from cartridges.atmega328p.verifier import normalize_constraints, verify_avr_program

AstPath = tuple[int, ...]
AvrAction = tuple[AstPath, AvrRuleID]


@dataclass(frozen=True)
class AvrSynthesisState:
    """Immutable search state for bare-metal ATmega328P peripheral initialization."""

    constraints: tuple[tuple[str, int, int], ...]
    features: tuple[str, ...] = ()
    emitted_rules: tuple[AvrRuleID, ...] = ()
    max_steps: int = 16
    max_seq_len: int = 384
    is_solved: bool = False
    pass_ratio: float = 0.0
    soft_score: float = 0.0
    verify_result: VerificationResult | None = None

    @classmethod
    def from_constraints(
        cls,
        spec_constraints: Mapping[str, Any] | Sequence[tuple[str, int, int]],
        features: Sequence[str] = (),
        max_steps: int = 16,
        max_seq_len: int = 384,
    ) -> AvrSynthesisState:
        return cls(
            constraints=normalize_constraints(spec_constraints),
            features=tuple(str(f) for f in features),
            emitted_rules=(),
            max_steps=int(max_steps),
            max_seq_len=int(max_seq_len),
        )

    @property
    def step(self) -> int:
        return len(self.emitted_rules)

    @property
    def step_count(self) -> int:
        return len(self.emitted_rules)

    @property
    def history(self) -> tuple[tuple[AstPath, int], ...]:
        return tuple(((i,), int(r)) for i, r in enumerate(self.emitted_rules))

    @property
    def is_terminal(self) -> bool:
        return (
            self.is_solved
            or (AvrRuleID.END_INIT in self.emitted_rules)
            or len(self.emitted_rules) >= self.max_steps
        )

    @property
    def canonical_key(self) -> str:
        # Order-independent canonical key for MCTS transposition caching
        return ",".join(str(int(r)) for r in sorted(self.emitted_rules))

    def render_c(self) -> str:
        return render_avr_c(self.emitted_rules)

    def get_legal_actions(self) -> list[AvrAction]:
        if self.is_terminal:
            return []
        return get_legal_avr_actions(self.emitted_rules, max_steps=self.max_steps)

    def apply_action(self, action: tuple[Any, int | AvrRuleID]) -> AvrSynthesisState:
        _node_path, raw_rule = action
        rid = AvrRuleID(int(raw_rule))
        new_rules = self.emitted_rules + (rid,)

        solved = False
        ratio = 0.0
        soft = 0.0
        v_res: VerificationResult | None = None
        if rid == AvrRuleID.END_INIT or len(new_rules) >= self.max_steps:
            v_res = verify_avr_program(new_rules, self.constraints)
            solved = v_res.solved
            ratio = v_res.pass_ratio
            soft = v_res.soft_score

        return AvrSynthesisState(
            constraints=self.constraints,
            features=self.features,
            emitted_rules=new_rules,
            max_steps=self.max_steps,
            max_seq_len=self.max_seq_len,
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
        tids, depths, parents, path_to_pos = encode_avr_state_with_paths(
            spec_constraints=self.constraints,
            emitted_rules=self.emitted_rules,
            features=self.features,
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
