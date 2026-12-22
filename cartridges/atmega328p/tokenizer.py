"""Compact prefix tokenizer for ATmega328P bare-metal register synthesis.

Zero PyTorch imports allowed in cartridges/.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from cartridges.base import EncodedTree
from cartridges.atmega328p.rules import AvrRuleID, REGISTER_NAMES

SPECIAL_TOKENS: tuple[str, ...] = (
    "<PAD>",
    "<CLS>",
    "<SEP>",
    "<UNK>",
    "<SPEC_START>",
    "<SPEC_END>",
    "<PROG_START>",
    "<HOLE_INIT>",
    "<MASK>",
)

FEATURE_TOKENS: tuple[str, ...] = (
    "GPIO_OUT",
    "GPIO_IN_PULLUP",
    "GPIO_HIGH",
    "GPIO_LOW",
    "PWM_FAST_OC0A",
    "PWM_FAST_OC0B",
    "DUTY_25",
    "DUTY_50",
    "DUTY_75",
    "PRESCALE_64",
    "PRESCALE_8",
    "ADC_EN",
    "ADC_AVCC",
    "ADC_CH0",
    "ADC_CH1",
    "ADC_CH2",
    "ADC_CH3",
    "ADC_CH4",
    "ADC_CH5",
    "ADC_PRESCALE_128",
    "I2C_EN",
    "I2C_100KHZ",
    "I2C_400KHZ",
)

PIN_TOKENS: tuple[str, ...] = (
    tuple(f"PB{i}" for i in range(6))
    + tuple(f"PC{i}" for i in range(6))
    + tuple(f"PD{i}" for i in range(8))
)

# Lossless nibble tokens encode ANY 8-bit register value/mask (0x00..0xFF) with zero <UNK>!
NIBBLE_TOKENS: tuple[str, ...] = tuple(f"HEX_{i:X}" for i in range(16))

RULE_TOKENS: tuple[str, ...] = tuple(f"RULE_{r.name}" for r in AvrRuleID)

AVR_VOCAB_TOKENS: tuple[str, ...] = (
    SPECIAL_TOKENS
    + REGISTER_NAMES
    + FEATURE_TOKENS
    + PIN_TOKENS
    + NIBBLE_TOKENS
    + RULE_TOKENS
)


class AvrVocab:
    """Deterministic vocabulary for ATmega328P register specs and init rule traces."""

    def __init__(self, tokens: tuple[str, ...] = AVR_VOCAB_TOKENS) -> None:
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


AVR_VOCAB = AvrVocab()


def encode_avr_state_with_paths(
    spec_constraints: Mapping[str, Any] | Sequence[tuple[str, int, int]],
    emitted_rules: Sequence[AvrRuleID | int],
    features: Sequence[str] = (),
    max_seq_len: int = 384,
    vocab: AvrVocab = AVR_VOCAB,
) -> tuple[list[int], list[int], list[int], dict[tuple[int, ...], int]]:
    """Encode [<CLS>] + <SPEC_START> constraints <SPEC_END> + <SEP> + <PROG_START> rules [<HOLE_INIT>]."""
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

    def _emit_byte(val: int, depth: int, parent: int) -> None:
        b = int(val) & 0xFF
        _emit(f"HEX_{(b >> 4) & 0xF:X}", depth, parent)
        _emit(f"HEX_{b & 0xF:X}", depth, parent)

    spec_pos = _emit("<SPEC_START>", 1, 0)

    for feat in features:
        if feat in vocab._tok_to_id:
            _emit(feat, 2, spec_pos)

    if isinstance(spec_constraints, Mapping):
        items = sorted(spec_constraints.items(), key=lambda kv: kv[0])
        for reg_name, val in items:
            reg_pos = _emit(reg_name.upper(), 2, spec_pos)
            if isinstance(val, Mapping):
                mask = int(val.get("mask", 0xFF)) & 0xFF
                expected = int(val.get("value", 0)) & 0xFF
                m_pos = _emit("<MASK>", 3, reg_pos)
                _emit_byte(mask, 4, m_pos)
                _emit_byte(expected, 3, reg_pos)
            else:
                _emit_byte(int(val), 3, reg_pos)
    else:
        for reg_name, mask, expected in spec_constraints:
            reg_pos = _emit(reg_name.upper(), 2, spec_pos)
            if (int(mask) & 0xFF) != 0xFF:
                m_pos = _emit("<MASK>", 3, reg_pos)
                _emit_byte(int(mask), 4, m_pos)
            _emit_byte(int(expected), 3, reg_pos)

    _emit("<SPEC_END>", 1, 0)
    _emit("<SEP>", 1, 0)

    prog_pos = _emit("<PROG_START>", 1, 0)
    path_to_pos[()] = prog_pos

    has_end = any(AvrRuleID(int(r)) == AvrRuleID.END_INIT for r in emitted_rules)
    for idx, r in enumerate(emitted_rules):
        rid = AvrRuleID(int(r))
        r_pos = _emit(f"RULE_{rid.name}", 2, prog_pos)
        path_to_pos[(idx,)] = r_pos

    if not has_end:
        hole_pos = _emit("<HOLE_INIT>", 2, prog_pos)
        path_to_pos[(len(emitted_rules),)] = hole_pos

    if len(token_ids) > max_seq_len:
        raise ValueError(
            f"Encoded ATmega328P state length {len(token_ids)} exceeds max_seq_len {max_seq_len}"
        )

    return token_ids, depths, parent_indices, path_to_pos


def encode_avr_state(
    spec_constraints: Mapping[str, Any] | Sequence[tuple[str, int, int]],
    emitted_rules: Sequence[AvrRuleID | int],
    features: Sequence[str] = (),
    max_seq_len: int = 384,
) -> EncodedTree:
    """Encode an ATmega328P synthesis state into an immutable EncodedTree."""
    tids, deps, parents, _ = encode_avr_state_with_paths(
        spec_constraints=spec_constraints,
        emitted_rules=emitted_rules,
        features=features,
        max_seq_len=max_seq_len,
    )
    return EncodedTree(
        tokens=tuple(tids),
        depths=tuple(deps),
        parent_indices=tuple(parents),
    )
