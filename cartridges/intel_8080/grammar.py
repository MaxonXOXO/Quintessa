"""Prefix AST grammar, compact vocabulary, and immutable state for Intel 8080 synthesis.

Zero PyTorch imports allowed in cartridges/.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from cartridges.intel_8080.emulator import (
    FLAG_NAMES,
    OPCODE_TSTATES,
    OPCODES,
    REG_NAMES,
)

SPECIAL_TOKENS: tuple[str, ...] = (
    "<PAD>",
    "<CLS>",
    "<SEP>",
    "<UNK>",
    "<IO_PAIR>",
    "<IN>",
    "<OUT>",
    "<PROG>",
    "<HOLE_INSN>",
)

REG_FLAG_TOKENS: tuple[str, ...] = tuple(f"REG_{r}" for r in REG_NAMES) + tuple(
    f"FLAG_{f}" for f in FLAG_NAMES
)

NIBBLE_TOKENS: tuple[str, ...] = tuple(f"HEX_{i:X}" for i in range(16))

OPCODE_TOKENS: tuple[str, ...] = OPCODES

INTEL_8080_VOCAB_TOKENS: tuple[str, ...] = (
    SPECIAL_TOKENS + REG_FLAG_TOKENS + NIBBLE_TOKENS + OPCODE_TOKENS
)

HLT_RULE_ID: int = OPCODES.index("HLT")
NUM_RULES: int = len(OPCODES)


class Intel8080Vocab:
    """Deterministic vocabulary for Intel 8080 register I/O + instruction sequences."""

    def __init__(self, tokens: tuple[str, ...] = INTEL_8080_VOCAB_TOKENS) -> None:
        self.tokens = tokens
        self._tok_to_id = {tok: idx for idx, tok in enumerate(tokens)}

    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def pad_id(self) -> int:
        return self._tok_to_id["<PAD>"]

    @property
    def cls_id(self) -> int:
        return self._tok_to_id["<CLS>"]

    @property
    def sep_id(self) -> int:
        return self._tok_to_id["<SEP>"]

    @property
    def unk_id(self) -> int:
        return self._tok_to_id["<UNK>"]

    def token_to_id(self, tok: str) -> int:
        return self._tok_to_id.get(tok, self.unk_id)

    def id_to_token(self, token_id: int) -> str:
        return self.tokens[int(token_id)]


INTEL_8080_VOCAB = Intel8080Vocab()


def _freeze_io_map(d: Mapping[str, int]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted((str(k).upper(), int(v)) for k, v in d.items()))


def _freeze_io_examples(
    io_examples: Sequence[tuple[Any, Any]],
) -> tuple[tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]], ...]:
    frozen = []
    for raw_in, raw_out in io_examples:
        if isinstance(raw_in, (tuple, list)) and len(raw_in) == 1 and isinstance(raw_in[0], Mapping):
            in_map = raw_in[0]
        elif isinstance(raw_in, Mapping):
            in_map = raw_in
        else:
            raise ValueError(f"Expected register dict for Intel 8080 input, got {raw_in!r}")
        if not isinstance(raw_out, Mapping):
            raise ValueError(f"Expected register dict for Intel 8080 output, got {raw_out!r}")
        frozen.append((_freeze_io_map(in_map), _freeze_io_map(raw_out)))
    return tuple(frozen)


def encode_8080_state_with_paths(
    io_examples: Sequence[tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]]],
    instructions: Sequence[str],
    has_hole: bool = True,
    max_io_examples: int = 5,
    vocab: Intel8080Vocab = INTEL_8080_VOCAB,
) -> tuple[list[int], list[int], list[int], dict[tuple[int, ...], int]]:
    """Encode [<CLS>] + I/O register specs + [<SEP>] + [<PROG>] + opcodes + [<HOLE_INSN>].

    The trailing `<HOLE_INSN>` node has path `(len(instructions),)` in `path_to_pos`.
    """
    token_ids: list[int] = [vocab.cls_id]
    depths: list[int] = [0]
    parent_indices: list[int] = [-1]
    path_to_pos: dict[tuple[int, ...], int] = {}

    def _emit(tok: str, depth: int, parent: int) -> int:
        pos = len(token_ids)
        token_ids.append(vocab.token_to_id(tok))
        depths.append(depth)
        parent_indices.append(parent)
        return pos

    def _emit_reg_map(pairs: Sequence[tuple[str, int]], depth: int, parent: int) -> None:
        for name, val in pairs:
            key = name.upper()
            if key in FLAG_NAMES:
                r_pos = _emit(f"FLAG_{key}", depth, parent)
                _emit(f"HEX_{1 if val else 0}", depth + 1, r_pos)
            else:
                byte = int(val) & 0xFF
                r_pos = _emit(f"REG_{key}", depth, parent)
                _emit(f"HEX_{(byte >> 4) & 0xF:X}", depth + 1, r_pos)
                _emit(f"HEX_{byte & 0xF:X}", depth + 1, r_pos)

    for in_pairs, out_pairs in list(io_examples)[:max_io_examples]:
        io_pos = _emit("<IO_PAIR>", 1, 0)
        in_pos = _emit("<IN>", 2, io_pos)
        _emit_reg_map(in_pairs, 3, in_pos)
        out_pos = _emit("<OUT>", 2, io_pos)
        _emit_reg_map(out_pairs, 3, out_pos)

    _emit("<SEP>", 1, 0)
    prog_pos = _emit("<PROG>", 1, 0)
    path_to_pos[()] = prog_pos

    for idx, op in enumerate(instructions):
        op_pos = _emit(op, 2, prog_pos)
        path_to_pos[(idx,)] = op_pos

    if has_hole:
        hole_pos = _emit("<HOLE_INSN>", 2, prog_pos)
        path_to_pos[(len(instructions),)] = hole_pos

    return token_ids, depths, parent_indices, path_to_pos


@dataclass(frozen=True)
class Intel8080State:
    """Immutable, hashable search state for top-down Intel 8080 synthesis."""

    io_examples: tuple[tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]], ...]
    instructions: tuple[str, ...] = ()
    max_steps: int = 10
    is_solved: bool = False
    pass_ratio: float = 0.0
    soft_score: float = 0.0
    t_states: int = 0
    verify_result: Any = None

    @classmethod
    def from_io(
        cls,
        io_examples: Sequence[tuple[Any, Any]],
        max_steps: int = 10,
    ) -> Intel8080State:
        return cls(
            io_examples=_freeze_io_examples(io_examples),
            instructions=(),
            max_steps=int(max_steps),
        )

    @property
    def has_hole(self) -> bool:
        return not (self.instructions and self.instructions[-1] == "HLT")

    @property
    def step(self) -> int:
        return len(self.instructions)

    @property
    def step_count(self) -> int:
        return len(self.instructions)

    @property
    def is_terminal(self) -> bool:
        return self.is_solved or (not self.has_hole) or len(self.instructions) >= self.max_steps

    @property
    def canonical_key(self) -> str:
        return ";".join(self.instructions)

    def get_legal_actions(self) -> list[tuple[tuple[int, ...], int]]:
        if self.is_terminal:
            return []
        hole_path = (len(self.instructions),)
        if len(self.instructions) == self.max_steps - 1:
            return [(hole_path, HLT_RULE_ID)]
        return [(hole_path, rid) for rid in range(NUM_RULES)]

    def apply_action(self, action: tuple[Any, int]) -> Intel8080State:
        _node_path, raw_rule = action
        rid = int(raw_rule)
        if rid < 0 or rid >= NUM_RULES:
            raise ValueError(f"Invalid Intel 8080 rule ID: {rid}")
        opcode = OPCODES[rid]
        new_insns = self.instructions + (opcode,)
        new_t = self.t_states + OPCODE_TSTATES[opcode]

        solved = False
        ratio = 0.0
        soft = 0.0
        v_res = None
        if opcode == "HLT" or len(new_insns) >= self.max_steps:
            from cartridges.intel_8080.verifier import verify_8080_program

            v_res = verify_8080_program(new_insns, self.io_examples)
            solved = v_res.solved
            ratio = v_res.pass_ratio
            soft = v_res.soft_score

        return Intel8080State(
            io_examples=self.io_examples,
            instructions=new_insns,
            max_steps=self.max_steps,
            is_solved=solved,
            pass_ratio=ratio,
            soft_score=soft,
            t_states=new_t,
            verify_result=v_res,
        )

    def to_tensors_with_paths(
        self,
        max_seq_len: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[tuple[int, ...], int]]:
        tids, depths, parents, path_to_pos = encode_8080_state_with_paths(
            io_examples=self.io_examples,
            instructions=self.instructions,
            has_hole=self.has_hole,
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
        max_seq_len: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tids, depths, parents, _ = self.to_tensors_with_paths(max_seq_len=max_seq_len)
        return tids, depths, parents


def render_assembly(instructions: Sequence[str], include_tstates: bool = True) -> str:
    """Format Intel 8080 instructions as idiomatic assembly with optional T-state comment."""
    if not instructions:
        return "; <empty program>"
    total_t = sum(OPCODE_TSTATES.get(op, 0) for op in instructions)
    body = "\n".join(instructions)
    if include_tstates:
        return f"{body}\n; {total_t} T-states"
    return body
