"""Pure-Python stateful multi-turn Arduino project synthesis cartridge."""

from cartridges.arduino_project.boards import (
    ARDUINO_UNO,
    BOARDS,
    LIBRARIES,
    BoardSpec,
    LibrarySpec,
    check_pin_allocation,
    get_board,
    is_analog_pin,
    is_digital_pin,
    is_pwm_pin,
    normalize_pin,
)
from cartridges.arduino_project.cartridge import ArduinoProjectCartridge, load_cartridge
from cartridges.arduino_project.generator import ArduinoProblemGenerator, ArduinoProblemSpec
from cartridges.arduino_project.rules import ArduinoRuleID, apply_rule, get_legal_actions
from cartridges.arduino_project.state import ProjectState
from cartridges.arduino_project.tokenizer import (
    ARDUINO_VOCAB,
    ArduinoVocab,
    encode_project_state,
    encode_project_state_with_paths,
)
from cartridges.arduino_project.verifier import (
    ArduinoVerificationResult,
    check_project_invariants,
    verify_project_state,
)

__all__ = [
    "ARDUINO_UNO",
    "ARDUINO_VOCAB",
    "ArduinoProblemGenerator",
    "ArduinoProblemSpec",
    "ArduinoProjectCartridge",
    "ArduinoRuleID",
    "ArduinoVerificationResult",
    "ArduinoVocab",
    "BOARDS",
    "BoardSpec",
    "LIBRARIES",
    "LibrarySpec",
    "ProjectState",
    "apply_rule",
    "check_pin_allocation",
    "check_project_invariants",
    "encode_project_state",
    "encode_project_state_with_paths",
    "get_board",
    "get_legal_actions",
    "is_analog_pin",
    "is_digital_pin",
    "is_pwm_pin",
    "load_cartridge",
    "normalize_pin",
    "verify_project_state",
]
