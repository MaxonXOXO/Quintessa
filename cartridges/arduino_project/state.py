"""Immutable stateful representation for multi-turn Arduino project synthesis.

Zero PyTorch imports allowed in cartridges/.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

import numpy as np

from cartridges.arduino_project.boards import get_board, normalize_pin
from cartridges.base import VerificationResult


def _dedupe_tuple(items: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(items))


def freeze_requirements(reqs: Mapping[str, Any] | Iterable[tuple[str, Any]] | None) -> tuple[tuple[str, Any], ...]:
    """Convert a requirements mapping into a canonical immutable, hashable tuple."""
    if not reqs:
        return ()
    items = reqs.items() if isinstance(reqs, Mapping) else reqs
    frozen: list[tuple[str, Any]] = []
    for k, v in sorted(items, key=lambda kv: str(kv[0])):
        key = str(k)
        if isinstance(v, Mapping):
            fv: Any = tuple(sorted((str(mk), str(mv)) for mk, mv in v.items()))
        elif isinstance(v, (list, tuple)):
            if v and isinstance(v[0], (list, tuple)):
                fv = tuple((str(a), str(b)) for a, b in v)
            else:
                fv = tuple(str(x) for x in v)
        else:
            fv = v
        frozen.append((key, fv))
    return tuple(frozen)


def _thaw_requirements(frozen: tuple[tuple[str, Any], ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in frozen:
        if k == "pin_assignments" and isinstance(v, tuple):
            out[k] = dict(v)
        else:
            out[k] = v
    return out


@dataclass(frozen=True)
class ProjectState:
    """Immutable evolving Arduino sketch state ("Semantic KV-Cache" across turns)."""

    board: str = "arduino:avr:uno"
    includes: tuple[str, ...] = ()
    occupied_pins: tuple[tuple[str, str], ...] = ()
    globals_ast: tuple[str, ...] = ()
    setup_stmts: tuple[str, ...] = ()
    loop_stmts: tuple[str, ...] = ()
    turn: int = 1
    history: tuple[tuple[int, int], ...] = ()
    spec_features: tuple[str, ...] = field(default_factory=tuple)
    is_terminal: bool = False
    max_steps: int = 12
    max_seq_len: int = 384
    is_solved: bool = False
    pass_ratio: float = 0.0
    soft_score: float = 0.0
    verify_result: VerificationResult | None = None
    turn_requirements: tuple[tuple[str, Any], ...] = ()
    pin_overrides: tuple[tuple[str, str], ...] = ()
    dht_type: str = "DHT22"

    def __post_init__(self) -> None:
        get_board(self.board)
        if self.turn < 1:
            raise ValueError(f"turn must be >= 1, got {self.turn}")
        seen: dict[str, str] = {}
        normalized_pins: list[tuple[str, str]] = []
        for raw_pin, role in self.occupied_pins:
            canon = normalize_pin(raw_pin, self.board)
            if canon in seen and seen[canon] != role:
                raise ValueError(
                    f"Pin conflict in ProjectState: {canon} assigned to both "
                    f"{seen[canon]!r} and {role!r}"
                )
            if canon not in seen:
                seen[canon] = role
                normalized_pins.append((canon, role))
        object.__setattr__(self, "occupied_pins", tuple(normalized_pins))
        object.__setattr__(self, "includes", _dedupe_tuple(self.includes))
        object.__setattr__(self, "spec_features", _dedupe_tuple(self.spec_features))

    @property
    def occupied_map(self) -> dict[str, str]:
        """Return a mutable copy of the pin -> role mapping."""
        return dict(self.occupied_pins)

    @property
    def requirements_dict(self) -> dict[str, Any]:
        return _thaw_requirements(self.turn_requirements)

    @property
    def step_count(self) -> int:
        return len(self.history)

    @property
    def canonical_key(self) -> tuple:
        """Hashable semantic key for MCTS deduplication across turns."""
        return (
            self.board,
            tuple(sorted(self.includes)),
            tuple(sorted(self.occupied_pins)),
            self.globals_ast,
            self.setup_stmts,
            self.loop_stmts,
            self.turn,
            self.is_terminal,
        )

    def has_include(self, header: str) -> bool:
        return header in self.includes

    def has_role(self, role_prefix: str) -> bool:
        return any(role == role_prefix or role.startswith(role_prefix) for _, role in self.occupied_pins)

    def pin_for_role(self, role_prefix: str) -> str | None:
        for pin, role in self.occupied_pins:
            if role == role_prefix or role.startswith(role_prefix):
                return pin
        return None

    def has_setup(self, needle: str) -> bool:
        return any(needle in stmt for stmt in self.setup_stmts)

    def has_loop(self, needle: str) -> bool:
        return any(needle in stmt for stmt in self.loop_stmts)

    def has_global(self, needle: str) -> bool:
        return any(needle in stmt for stmt in self.globals_ast)

    def next_state(
        self,
        *,
        includes: Iterable[str] | None = None,
        add_pins: Iterable[tuple[str, str]] = (),
        add_globals: Iterable[str] = (),
        add_setup: Iterable[str] = (),
        add_loop: Iterable[str] = (),
        action: tuple[int, int] | None = None,
        turn: int | None = None,
        spec_features: Iterable[str] | None = None,
        is_terminal: bool | None = None,
        is_solved: bool | None = None,
        pass_ratio: float | None = None,
        soft_score: float | None = None,
        verify_result: VerificationResult | None = None,
        turn_requirements: tuple[tuple[str, Any], ...] | None = None,
        pin_overrides: tuple[tuple[str, str], ...] | None = None,
        dht_type: str | None = None,
    ) -> ProjectState:
        """Return a new immutable ProjectState with incremental deltas applied."""
        merged_includes = (
            self.includes if includes is None else _dedupe_tuple((*self.includes, *includes))
        )
        merged_pins = list(self.occupied_pins)
        seen = dict(self.occupied_pins)
        for raw_pin, role in add_pins:
            canon = normalize_pin(raw_pin, self.board)
            if canon in seen and seen[canon] != role:
                raise ValueError(
                    f"Pin conflict on {self.board}: {canon} is already occupied by "
                    f"{seen[canon]!r} and cannot be reassigned to {role!r}"
                )
            if canon not in seen:
                seen[canon] = role
                merged_pins.append((canon, role))

        merged_globals = _dedupe_tuple((*self.globals_ast, *add_globals))
        merged_setup = _dedupe_tuple((*self.setup_stmts, *add_setup))
        merged_loop = _dedupe_tuple((*self.loop_stmts, *add_loop))
        merged_history = (*self.history, action) if action is not None else self.history
        merged_features = (
            self.spec_features
            if spec_features is None
            else _dedupe_tuple(spec_features)
        )

        return ProjectState(
            board=self.board,
            includes=merged_includes,
            occupied_pins=tuple(merged_pins),
            globals_ast=merged_globals,
            setup_stmts=merged_setup,
            loop_stmts=merged_loop,
            turn=self.turn if turn is None else turn,
            history=merged_history,
            spec_features=merged_features,
            is_terminal=self.is_terminal if is_terminal is None else is_terminal,
            max_steps=self.max_steps,
            max_seq_len=self.max_seq_len,
            is_solved=self.is_solved if is_solved is None else is_solved,
            pass_ratio=self.pass_ratio if pass_ratio is None else pass_ratio,
            soft_score=self.soft_score if soft_score is None else soft_score,
            verify_result=self.verify_result if verify_result is None else verify_result,
            turn_requirements=(
                self.turn_requirements if turn_requirements is None else turn_requirements
            ),
            pin_overrides=self.pin_overrides if pin_overrides is None else pin_overrides,
            dht_type=self.dht_type if dht_type is None else dht_type,
        )

    def advance_turn(
        self,
        spec_features: Iterable[str] = (),
        *,
        turn_requirements: Mapping[str, Any] | Iterable[tuple[str, Any]] | None = None,
        pin_overrides: tuple[tuple[str, str], ...] = (),
        dht_type: str | None = None,
    ) -> ProjectState:
        """Carry the accumulated sketch forward to turn + 1 with a new edit request."""
        return ProjectState(
            board=self.board,
            includes=self.includes,
            occupied_pins=self.occupied_pins,
            globals_ast=self.globals_ast,
            setup_stmts=self.setup_stmts,
            loop_stmts=self.loop_stmts,
            turn=self.turn + 1,
            history=self.history,
            spec_features=_dedupe_tuple(spec_features),
            is_terminal=False,
            max_steps=self.max_steps,
            max_seq_len=self.max_seq_len,
            is_solved=False,
            pass_ratio=0.0,
            soft_score=0.0,
            verify_result=None,
            turn_requirements=freeze_requirements(turn_requirements),
            pin_overrides=pin_overrides,
            dht_type=self.dht_type if dht_type is None else dht_type,
        )

    def _spec_view(self) -> dict[str, Any]:
        return {
            "pin_overrides": self.pin_overrides,
            "dht_type": self.dht_type,
            "requirements": self.requirements_dict,
        }

    def get_legal_actions(self) -> list[tuple[tuple[int, ...], Any]]:
        """MCTS-compatible legal actions hook."""
        if self.is_terminal:
            return []
        from cartridges.arduino_project.rules import get_legal_actions as _get_legal

        return _get_legal(self, spec=self._spec_view())

    def apply_action(self, action: tuple[Any, int]) -> ProjectState:
        """MCTS-compatible pure transition hook with terminal verification."""
        from cartridges.arduino_project.rules import ArduinoRuleID, apply_rule
        from cartridges.arduino_project.verifier import verify_project_state

        _node_ref, raw_rule = action
        rid = ArduinoRuleID(int(raw_rule))
        nxt = apply_rule(self, rid, spec=self._spec_view())
        if rid == ArduinoRuleID.FINISH_TURN or len(nxt.history) >= nxt.max_steps:
            v_res = verify_project_state(nxt, spec=self._spec_view())
            return nxt.next_state(
                is_terminal=True,
                is_solved=v_res.solved,
                pass_ratio=v_res.pass_ratio,
                soft_score=v_res.soft_score,
                verify_result=v_res,
            )
        return nxt

    def to_tensors_with_paths(
        self,
        max_seq_len: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[tuple[int, ...], int]]:
        """MCTS / System-1 tensor encoding hook matching train_adapter.py parity."""
        from cartridges.arduino_project.tokenizer import encode_project_state_with_paths

        limit = self.max_seq_len if max_seq_len is None else int(max_seq_len)
        tids, deps, parents, path_to_pos = encode_project_state_with_paths(
            self, max_seq_len=limit
        )
        return (
            np.asarray(tids, dtype=np.int64),
            np.asarray(deps, dtype=np.int64),
            np.asarray(parents, dtype=np.int64),
            path_to_pos,
        )

    def to_tensors(
        self,
        max_seq_len: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tids, deps, parents, _ = self.to_tensors_with_paths(max_seq_len=max_seq_len)
        return tids, deps, parents

    def render_ino(self) -> str:
        """Render the immutable project state as a formatted Arduino .ino sketch."""
        lines: list[str] = []
        lines.append(f"// Board: {self.board} | Turn: {self.turn}")
        if self.includes:
            for hdr in self.includes:
                lines.append(f"#include <{hdr}>")
            lines.append("")

        if self.globals_ast:
            for stmt in self.globals_ast:
                lines.append(stmt)
            lines.append("")

        lines.append("void setup() {")
        if self.setup_stmts:
            for stmt in self.setup_stmts:
                for sub in stmt.splitlines():
                    lines.append(f"    {sub}")
        else:
            lines.append("    // empty setup")
        lines.append("}")
        lines.append("")

        lines.append("void loop() {")
        if self.loop_stmts:
            for stmt in self.loop_stmts:
                for sub in stmt.splitlines():
                    lines.append(f"    {sub}")
        else:
            lines.append("    // empty loop")
        lines.append("}")
        return "\n".join(lines) + "\n"
