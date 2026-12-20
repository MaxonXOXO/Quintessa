"""Pure-Python cycle-accurate Intel 8080 assembly synthesis cartridge."""

from cartridges.intel_8080.cartridge import Intel8080Cartridge, load_cartridge
from cartridges.intel_8080.emulator import (
    CPUState,
    OPCODE_TSTATES,
    OPCODES,
    run_program,
    step_opcode,
)
from cartridges.intel_8080.generator import Intel8080ProblemGenerator
from cartridges.intel_8080.grammar import (
    INTEL_8080_VOCAB,
    Intel8080State,
    encode_8080_state_with_paths,
    render_assembly,
)
from cartridges.intel_8080.verifier import verify_8080_program

__all__ = [
    "CPUState",
    "INTEL_8080_VOCAB",
    "Intel8080Cartridge",
    "Intel8080ProblemGenerator",
    "Intel8080State",
    "OPCODE_TSTATES",
    "OPCODES",
    "encode_8080_state_with_paths",
    "load_cartridge",
    "render_assembly",
    "run_program",
    "step_opcode",
    "verify_8080_program",
]
