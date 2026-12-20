"""Cycle-accurate pure-Python Intel 8080 8-bit CPU core (zero Z80 bleed, zero PyTorch).

Supports 8-bit unsigned registers A, B, C, D, E and authentic 8080 flags Z, S, P, CY.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

REG_NAMES: tuple[str, ...] = ("A", "B", "C", "D", "E")
FLAG_NAMES: tuple[str, ...] = ("Z", "S", "P", "CY")

# Canonical ordered opcode table with exact Intel 8080 T-state cycle counts.
OPCODES: tuple[str, ...] = (
    # Data transfer (10)
    "MOV A,B",
    "MOV A,C",
    "MOV B,A",
    "MOV C,A",
    "MOV D,A",
    "MOV A,D",
    "MVI A,0",
    "MVI A,1",
    "MVI A,0xFF",
    "MVI B,1",
    # Arithmetic (11)
    "ADD B",
    "ADD C",
    "ADD A",
    "ADC B",
    "SUB B",
    "SUB C",
    "SBB B",
    "INR A",
    "DCR A",
    "INR B",
    "DCR B",
    # Logical & Bitwise (5)
    "ANA B",
    "ORA B",
    "XRA A",
    "XRA B",
    "CMA",
    # Rotates & Carry (6)
    "RLC",
    "RRC",
    "RAL",
    "RAR",
    "STC",
    "CMC",
    # Terminator (1)
    "HLT",
)

OPCODE_TSTATES: dict[str, int] = {
    "MOV A,B": 5,
    "MOV A,C": 5,
    "MOV B,A": 5,
    "MOV C,A": 5,
    "MOV D,A": 5,
    "MOV A,D": 5,
    "MVI A,0": 7,
    "MVI A,1": 7,
    "MVI A,0xFF": 7,
    "MVI B,1": 7,
    "ADD B": 4,
    "ADD C": 4,
    "ADD A": 4,
    "ADC B": 4,
    "SUB B": 4,
    "SUB C": 4,
    "SBB B": 4,
    "INR A": 5,
    "DCR A": 5,
    "INR B": 5,
    "DCR B": 5,
    "ANA B": 4,
    "ORA B": 4,
    "XRA A": 4,
    "XRA B": 4,
    "CMA": 4,
    "RLC": 4,
    "RRC": 4,
    "RAL": 4,
    "RAR": 4,
    "STC": 4,
    "CMC": 4,
    "HLT": 7,
}

OPCODE_SET: frozenset[str] = frozenset(OPCODES)


def _even_parity(val: int) -> int:
    """Intel 8080 Parity flag: 1 if number of set bits in low 8 bits is even."""
    return 1 if ((val & 0xFF).bit_count() % 2 == 0) else 0


@dataclass(frozen=True)
class CPUState:
    """Immutable Intel 8080 register + flag + T-state snapshot."""

    A: int = 0
    B: int = 0
    C: int = 0
    D: int = 0
    E: int = 0
    Z: int = 0
    S: int = 0
    P: int = 0
    CY: int = 0
    t_states: int = 0
    halted: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "A", int(self.A) & 0xFF)
        object.__setattr__(self, "B", int(self.B) & 0xFF)
        object.__setattr__(self, "C", int(self.C) & 0xFF)
        object.__setattr__(self, "D", int(self.D) & 0xFF)
        object.__setattr__(self, "E", int(self.E) & 0xFF)
        object.__setattr__(self, "Z", 1 if self.Z else 0)
        object.__setattr__(self, "S", 1 if self.S else 0)
        object.__setattr__(self, "P", 1 if self.P else 0)
        object.__setattr__(self, "CY", 1 if self.CY else 0)
        object.__setattr__(self, "t_states", int(self.t_states))
        object.__setattr__(self, "halted", bool(self.halted))

    def get(self, name: str) -> int:
        key = name.upper()
        if key in REG_NAMES or key in FLAG_NAMES:
            return int(getattr(self, key))
        raise KeyError(f"Unknown Intel 8080 register/flag: {name!r}")

    def to_dict(self) -> dict[str, int]:
        return {
            "A": self.A,
            "B": self.B,
            "C": self.C,
            "D": self.D,
            "E": self.E,
            "Z": self.Z,
            "S": self.S,
            "P": self.P,
            "CY": self.CY,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, int]) -> CPUState:
        kwargs: dict[str, int] = {}
        for k, v in data.items():
            key = k.upper()
            if key in REG_NAMES or key in FLAG_NAMES:
                kwargs[key] = int(v)
        return cls(**kwargs)


def _zsp(val: int) -> tuple[int, int, int]:
    v = val & 0xFF
    return (1 if v == 0 else 0, 1 if (v & 0x80) else 0, _even_parity(v))


def step_opcode(state: CPUState, opcode: str) -> CPUState:
    """Execute one authentic Intel 8080 opcode and return the updated CPUState."""
    if state.halted:
        return state
    if opcode not in OPCODE_TSTATES:
        raise ValueError(f"Unsupported Intel 8080 opcode: {opcode!r}")

    t = state.t_states + OPCODE_TSTATES[opcode]
    A, B, C, D, E = state.A, state.B, state.C, state.D, state.E
    Z, S, P, CY = state.Z, state.S, state.P, state.CY
    halted = False

    # Data transfer (no flags affected)
    if opcode == "MOV A,B":
        A = B
    elif opcode == "MOV A,C":
        A = C
    elif opcode == "MOV B,A":
        B = A
    elif opcode == "MOV C,A":
        C = A
    elif opcode == "MOV D,A":
        D = A
    elif opcode == "MOV A,D":
        A = D
    elif opcode == "MVI A,0":
        A = 0
    elif opcode == "MVI A,1":
        A = 1
    elif opcode == "MVI A,0xFF":
        A = 0xFF
    elif opcode == "MVI B,1":
        B = 1

    # Arithmetic
    elif opcode == "ADD B":
        res = A + B
        CY = 1 if res > 0xFF else 0
        A = res & 0xFF
        Z, S, P = _zsp(A)
    elif opcode == "ADD C":
        res = A + C
        CY = 1 if res > 0xFF else 0
        A = res & 0xFF
        Z, S, P = _zsp(A)
    elif opcode == "ADD A":
        res = A + A
        CY = 1 if res > 0xFF else 0
        A = res & 0xFF
        Z, S, P = _zsp(A)
    elif opcode == "ADC B":
        res = A + B + CY
        CY = 1 if res > 0xFF else 0
        A = res & 0xFF
        Z, S, P = _zsp(A)
    elif opcode == "SUB B":
        res = A - B
        CY = 1 if res < 0 else 0
        A = res & 0xFF
        Z, S, P = _zsp(A)
    elif opcode == "SUB C":
        res = A - C
        CY = 1 if res < 0 else 0
        A = res & 0xFF
        Z, S, P = _zsp(A)
    elif opcode == "SBB B":
        res = A - B - CY
        CY = 1 if res < 0 else 0
        A = res & 0xFF
        Z, S, P = _zsp(A)
    elif opcode == "INR A":
        # Authentic 8080 quirk: INR updates Z, S, P and PRESERVES CY.
        A = (A + 1) & 0xFF
        Z, S, P = _zsp(A)
    elif opcode == "DCR A":
        # Authentic 8080 quirk: DCR updates Z, S, P and PRESERVES CY.
        A = (A - 1) & 0xFF
        Z, S, P = _zsp(A)
    elif opcode == "INR B":
        B = (B + 1) & 0xFF
        Z, S, P = _zsp(B)
    elif opcode == "DCR B":
        B = (B - 1) & 0xFF
        Z, S, P = _zsp(B)

    # Logical & Bitwise
    elif opcode == "ANA B":
        A = A & B
        CY = 0
        Z, S, P = _zsp(A)
    elif opcode == "ORA B":
        A = A | B
        CY = 0
        Z, S, P = _zsp(A)
    elif opcode == "XRA A":
        # Authentic 8080 idiom: 4 T-states, zeros A, clears CY, Z=1, S=0, P=1.
        A = 0
        CY = 0
        Z, S, P = 1, 0, 1
    elif opcode == "XRA B":
        A = A ^ B
        CY = 0
        Z, S, P = _zsp(A)
    elif opcode == "CMA":
        # Authentic 8080 quirk: CMA inverts A and touches NO flags.
        A = (~A) & 0xFF

    # Rotates & Carry (affect ONLY CY)
    elif opcode == "RLC":
        bit7 = (A >> 7) & 1
        A = ((A << 1) | bit7) & 0xFF
        CY = bit7
    elif opcode == "RRC":
        bit0 = A & 1
        A = ((A >> 1) | (bit0 << 7)) & 0xFF
        CY = bit0
    elif opcode == "RAL":
        old_cy = CY
        bit7 = (A >> 7) & 1
        A = ((A << 1) | old_cy) & 0xFF
        CY = bit7
    elif opcode == "RAR":
        old_cy = CY
        bit0 = A & 1
        A = ((A >> 1) | (old_cy << 7)) & 0xFF
        CY = bit0
    elif opcode == "STC":
        CY = 1
    elif opcode == "CMC":
        CY = 1 - CY

    elif opcode == "HLT":
        halted = True

    return CPUState(A=A, B=B, C=C, D=D, E=E, Z=Z, S=S, P=P, CY=CY, t_states=t, halted=halted)


def run_program(opcodes: Sequence[str], initial: CPUState) -> CPUState:
    """Execute a sequence of Intel 8080 opcodes from an initial CPUState."""
    state = initial
    for op in opcodes:
        state = step_opcode(state, op)
        if state.halted:
            break
    return state
