"""Strict binary + smooth bitwise/modular verifier for Intel 8080 synthesis.

Zero PyTorch imports allowed in cartridges/.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from cartridges.base import VerificationResult
from cartridges.intel_8080.emulator import (
    CPUState,
    FLAG_NAMES,
    OPCODE_TSTATES,
    run_program,
)
from cartridges.intel_8080.grammar import render_assembly


def _to_reg_dict(raw: Any) -> dict[str, int]:
    if isinstance(raw, Mapping):
        return {str(k).upper(): int(v) for k, v in raw.items()}
    if isinstance(raw, (tuple, list)):
        if raw and isinstance(raw[0], tuple) and len(raw[0]) == 2:
            return {str(k).upper(): int(v) for k, v in raw}
        if len(raw) == 1 and isinstance(raw[0], Mapping):
            return {str(k).upper(): int(v) for k, v in raw[0].items()}
    raise ValueError(f"Cannot interpret {raw!r} as register/flag mapping")


def _byte_closeness(actual: int, expected: int) -> float:
    """Combine bitwise Hamming similarity and modular 8-bit numeric closeness in [0, 1]."""
    a = int(actual) & 0xFF
    e = int(expected) & 0xFF
    if a == e:
        return 1.0
    hamming = 1.0 - ((a ^ e).bit_count() / 8.0)
    diff = abs(a - e)
    mod_dist = min(diff, 256 - diff)
    numeric = 1.0 - (mod_dist / 128.0)
    return 0.5 * hamming + 0.5 * numeric


def verify_8080_program(
    instructions: Sequence[str],
    io_examples: Sequence[tuple[Any, Any]],
) -> VerificationResult:
    """Verify an Intel 8080 instruction sequence against register/flag I/O examples.

    Returns strictly binary `solved: bool` and smooth `soft_score` in [0.0, 0.85]
    for partial matches (1.0 when solved).
    """
    code = render_assembly(instructions, include_tstates=True)
    total = len(io_examples)
    if total == 0:
        return VerificationResult(
            solved=False,
            pass_ratio=0.0,
            soft_score=0.0,
            passed=0,
            total=0,
            output=code,
            error="No I/O examples provided",
        )

    total_tstates = sum(OPCODE_TSTATES.get(op, 0) for op in instructions)
    passed = 0
    soft_sum = 0.0

    for raw_in, raw_out in io_examples:
        in_map = _to_reg_dict(raw_in)
        expected_map = _to_reg_dict(raw_out)
        if not expected_map:
            return VerificationResult(
                solved=False,
                pass_ratio=0.0,
                soft_score=0.0,
                passed=0,
                total=total,
                output=code,
                error="Empty expected register map",
            )

        final_cpu = run_program(instructions, CPUState.from_dict(in_map))
        exact_all = True
        field_scores: list[float] = []

        for key, exp_val in expected_map.items():
            act_val = final_cpu.get(key)
            if key in FLAG_NAMES:
                exp_norm = 1 if exp_val else 0
                match = act_val == exp_norm
                field_scores.append(1.0 if match else 0.0)
            else:
                exp_norm = int(exp_val) & 0xFF
                match = act_val == exp_norm
                field_scores.append(_byte_closeness(act_val, exp_norm))
            if not match:
                exact_all = False

        if exact_all:
            passed += 1
            soft_sum += 1.0
        else:
            soft_sum += min(0.85, 0.85 * (sum(field_scores) / len(field_scores)))

    pass_ratio = passed / total
    solved = passed == total
    soft_score = 1.0 if solved else min(0.85, soft_sum / total)
    return VerificationResult(
        solved=solved,
        pass_ratio=pass_ratio,
        soft_score=soft_score,
        passed=passed,
        total=total,
        output=code,
        error=None if solved else f"Matched {passed}/{total} specs ({total_tstates} T-states)",
    )
