"""Pure-Python bare-metal ATmega328P register synthesis cartridge (v4.3)."""

from cartridges.atmega328p.cartridge import Atmega328pCartridge, load_cartridge
from cartridges.atmega328p.generator import (
    AvrProblemGenerator,
    AvrProblemSpec,
    ProceduralAvrGenerator,
)
from cartridges.atmega328p.rules import (
    AvrRuleID,
    REGISTER_NAMES,
    RULE_TO_C,
    apply_rule_to_registers,
    get_legal_avr_actions,
    render_avr_c,
)
from cartridges.atmega328p.state import AvrSynthesisState
from cartridges.atmega328p.tokenizer import (
    AVR_VOCAB,
    AvrVocab,
    encode_avr_state,
    encode_avr_state_with_paths,
)
from cartridges.atmega328p.verifier import (
    check_hardware_invariants,
    normalize_constraints,
    simulate_registers,
    verify_avr_program,
)

__all__ = [
    "AVR_VOCAB",
    "Atmega328pCartridge",
    "AvrProblemGenerator",
    "AvrProblemSpec",
    "AvrRuleID",
    "AvrSynthesisState",
    "AvrVocab",
    "ProceduralAvrGenerator",
    "REGISTER_NAMES",
    "RULE_TO_C",
    "apply_rule_to_registers",
    "check_hardware_invariants",
    "encode_avr_state",
    "encode_avr_state_with_paths",
    "get_legal_avr_actions",
    "load_cartridge",
    "normalize_constraints",
    "render_avr_c",
    "simulate_registers",
    "verify_avr_program",
]
