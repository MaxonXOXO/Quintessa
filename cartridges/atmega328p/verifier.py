"""Pure-Python ATmega328P register-bank simulator and strict hardware verifier.

Zero PyTorch imports allowed in cartridges/.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from cartridges.base import VerificationResult
from cartridges.atmega328p.rules import (
    AvrRuleID,
    COM0A1,
    COM0B1,
    REGISTER_NAMES,
    TWEN,
    apply_rule_to_registers,
    render_avr_c,
)


def simulate_registers(emitted_rules: Sequence[AvrRuleID | int]) -> dict[str, int]:
    """Simulate ATmega328P register bank starting from 0x00 reset state."""
    regs: dict[str, int] = {name: 0 for name in REGISTER_NAMES}
    for r in emitted_rules:
        rid = AvrRuleID(int(r))
        if rid == AvrRuleID.END_INIT:
            break
        apply_rule_to_registers(regs, rid)
    return regs


def normalize_constraints(
    spec_constraints: Mapping[str, Any] | Sequence[tuple[str, int, int]],
) -> tuple[tuple[str, int, int], ...]:
    """Normalize register contract into tuple of (reg_name, mask, expected_value)."""
    out: list[tuple[str, int, int]] = []
    if isinstance(spec_constraints, Mapping):
        for reg_name, val in sorted(spec_constraints.items()):
            r = reg_name.upper()
            if r not in REGISTER_NAMES:
                raise ValueError(f"Unknown ATmega328P register: {reg_name!r}")
            if isinstance(val, Mapping):
                mask = int(val.get("mask", 0xFF)) & 0xFF
                exp = int(val.get("value", 0)) & 0xFF
            else:
                mask = 0xFF
                exp = int(val) & 0xFF
            out.append((r, mask, exp))
    else:
        for reg_name, mask, exp in spec_constraints:
            r = str(reg_name).upper()
            if r not in REGISTER_NAMES:
                raise ValueError(f"Unknown ATmega328P register: {reg_name!r}")
            out.append((r, int(mask) & 0xFF, int(exp) & 0xFF))
    return tuple(out)


def check_hardware_invariants(
    regs: Mapping[str, int],
    emitted_rules: Sequence[AvrRuleID | int] = (),
) -> list[str]:
    """Check ATmega328P pin-multiplexing & peripheral direction invariants."""
    errors: list[str] = []
    emitted = {AvrRuleID(int(r)) for r in emitted_rules}

    i2c_active = bool((regs["TWCR"] & (1 << TWEN)) or regs["TWBR"] != 0)
    if i2c_active:
        if regs["DDRC"] & 0x30:
            errors.append("Hardware conflict: I2C active while DDRC PC4/PC5 configured")
        if regs["PORTC"] & 0x30:
            errors.append("Hardware conflict: I2C active while PORTC PC4/PC5 driven")
        if (regs["ADMUX"] & 0x0F) in (4, 5):
            errors.append("Hardware conflict: I2C active while ADC4/ADC5 selected")
        if AvrRuleID.ADMUX_CH4 in emitted or AvrRuleID.ADMUX_CH5 in emitted:
            errors.append("Hardware conflict: I2C active alongside ADMUX_CH4/CH5")

    if regs["TCCR0A"] & (1 << COM0A1):
        if not (regs["DDRD"] & (1 << 6)):
            errors.append("Hardware invariant: COM0A1 requires DDRD bit 6 (PD6) set as output")
        if regs["PORTD"] & (1 << 6):
            errors.append("Hardware conflict: COM0A1 conflicts with PORTD bit 6 digital output")

    if regs["TCCR0A"] & (1 << COM0B1):
        if not (regs["DDRD"] & (1 << 5)):
            errors.append("Hardware invariant: COM0B1 requires DDRD bit 5 (PD5) set as output")
        if regs["PORTD"] & (1 << 5):
            errors.append("Hardware conflict: COM0B1 conflicts with PORTD bit 5 digital output")

    return errors


def verify_avr_program(
    emitted_rules: Sequence[AvrRuleID | int],
    spec_constraints: Mapping[str, Any] | Sequence[tuple[str, int, int]],
) -> VerificationResult:
    """Verify an ATmega328P register-init trace against hardware invariants and contract."""
    code = render_avr_c(emitted_rules)
    constraints = normalize_constraints(spec_constraints)
    total = len(constraints)
    if total == 0:
        return VerificationResult(
            solved=False,
            pass_ratio=0.0,
            soft_score=0.0,
            passed=0,
            total=0,
            output=code,
            error="No target register constraints provided",
        )

    regs = simulate_registers(emitted_rules)
    hw_errors = check_hardware_invariants(regs, emitted_rules)

    matched = 0
    for reg_name, mask, expected in constraints:
        if (regs[reg_name] & mask) == (expected & mask):
            matched += 1

    raw_ratio = matched / total
    if hw_errors:
        pass_ratio = raw_ratio * 0.5
        soft_score = min(0.5, pass_ratio)
        solved = False
        err_msg: str | None = "; ".join(hw_errors)
    else:
        pass_ratio = raw_ratio
        solved = matched == total
        soft_score = 1.0 if solved else min(0.85, raw_ratio)
        err_msg = (
            None
            if solved
            else f"Matched {matched}/{total} register constraints"
        )

    return VerificationResult(
        solved=solved,
        pass_ratio=pass_ratio,
        soft_score=soft_score,
        passed=matched,
        total=total,
        output=code,
        error=err_msg,
    )
