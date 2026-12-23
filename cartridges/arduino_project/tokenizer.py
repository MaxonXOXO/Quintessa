"""Compact prefix tokenizer for stateful multi-turn Arduino project states.

Zero PyTorch imports allowed in cartridges/.
"""

from __future__ import annotations

from cartridges.arduino_project.boards import ARDUINO_UNO, LIBRARIES
from cartridges.arduino_project.rules import ArduinoRuleID
from cartridges.arduino_project.state import ProjectState
from cartridges.base import EncodedTree

SPECIAL_TOKENS: tuple[str, ...] = (
    "<PAD>",
    "<CLS>",
    "<SEP>",
    "<UNK>",
    "<SPEC_START>",
    "<SPEC_END>",
    "<STATE_START>",
    "<HIST_START>",
)

BOARD_TOKENS: tuple[str, ...] = (ARDUINO_UNO.board_id,)
INCLUDE_TOKENS: tuple[str, ...] = tuple(LIBRARIES.keys())
PIN_TOKENS: tuple[str, ...] = ARDUINO_UNO.digital_pins + ARDUINO_UNO.analog_pins
ROLE_TOKENS: tuple[str, ...] = (
    "LED_OUT",
    "LED_PWM",
    "BUTTON_IN",
    "DHT_DATA",
    "US_TRIG",
    "US_ECHO",
    "POT_ADC",
    "SERVO_PWM",
    "BUZZER_OUT",
)
FEATURE_TOKENS: tuple[str, ...] = (
    "LED",
    "BLINK_NONBLOCKING",
    "PWM_LED",
    "BUTTON",
    "SERIAL",
    "DHT",
    "ULTRASONIC",
    "POT",
    "SERVO",
    "BUZZER",
    "LINK_THRESHOLD",
    "LINK_MAP",
)
TURN_TOKENS: tuple[str, ...] = tuple(f"TURN_{i}" for i in range(1, 9))
RULE_TOKENS: tuple[str, ...] = tuple(f"RULE_{r.name}" for r in ArduinoRuleID)

ARDUINO_VOCAB_TOKENS: tuple[str, ...] = (
    SPECIAL_TOKENS
    + BOARD_TOKENS
    + INCLUDE_TOKENS
    + PIN_TOKENS
    + ROLE_TOKENS
    + FEATURE_TOKENS
    + TURN_TOKENS
    + RULE_TOKENS
)


class ArduinoVocab:
    """Deterministic vocabulary for multi-turn Arduino ProjectState encoding."""

    def __init__(self, tokens: tuple[str, ...] = ARDUINO_VOCAB_TOKENS) -> None:
        self.tokens = tokens
        self._tok_to_id = {tok: idx for idx, tok in enumerate(tokens)}

    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def unk_id(self) -> int:
        return self._tok_to_id["<UNK>"]

    def token_to_id(self, tok: str) -> int:
        return self._tok_to_id.get(tok, self.unk_id)


ARDUINO_VOCAB = ArduinoVocab()


def encode_project_state_with_paths(
    state: ProjectState,
    max_seq_len: int = 384,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], dict[tuple[int, ...], int]]:
    """Encode a ProjectState and return the exact action-node path -> token position map."""
    tokens: list[int] = []
    depths: list[int] = []
    parents: list[int] = []

    def _emit(tok: str, depth: int, parent: int) -> int:
        if len(tokens) >= max_seq_len:
            return len(tokens) - 1
        idx = len(tokens)
        tokens.append(ARDUINO_VOCAB.token_to_id(tok))
        depths.append(depth)
        parents.append(parent)
        return idx

    cls_idx = _emit("<CLS>", 0, -1)
    _emit(state.board, 1, cls_idx)
    _emit(f"TURN_{min(state.turn, 8)}", 1, cls_idx)

    state_idx = _emit("<STATE_START>", 1, cls_idx)
    for hdr in state.includes:
        _emit(hdr, 2, state_idx)
    for pin, role in state.occupied_pins:
        p_idx = _emit(pin, 2, state_idx)
        _emit(role, 3, p_idx)

    spec_idx = _emit("<SPEC_START>", 1, cls_idx)
    for feat in state.spec_features:
        _emit(feat, 2, spec_idx)
    _emit("<SPEC_END>", 1, cls_idx)

    hist_idx = _emit("<HIST_START>", 1, cls_idx)
    for _turn, rule_id in state.history:
        if len(tokens) >= max_seq_len:
            break
        try:
            r_name = f"RULE_{ArduinoRuleID(rule_id).name}"
        except ValueError:
            r_name = "<UNK>"
        _emit(r_name, 2, hist_idx)

    # Action node path emitted by get_legal_actions maps deterministically to <STATE_START>.
    path_to_pos: dict[tuple[int, ...], int] = {
        (0,): state_idx,
    }
    return tuple(tokens), tuple(depths), tuple(parents), path_to_pos


def encode_project_state(
    state: ProjectState,
    max_seq_len: int = 384,
) -> EncodedTree:
    """Encode a ProjectState into an aligned EncodedTree for System 1."""
    tokens, depths, parents, _ = encode_project_state_with_paths(
        state, max_seq_len=max_seq_len
    )
    return EncodedTree(
        tokens=tokens,
        depths=depths,
        parent_indices=parents,
    )
