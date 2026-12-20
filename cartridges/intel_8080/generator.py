"""Procedural Tiers 1-3 curriculum generator for Intel 8080 assembly synthesis.

Zero PyTorch imports allowed in cartridges/.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

from cartridges.base import ProblemSpec
from cartridges.intel_8080.emulator import CPUState, OPCODES, run_program
from cartridges.intel_8080.grammar import render_assembly
from cartridges.intel_8080.verifier import verify_8080_program


@dataclass(frozen=True)
class _AsmTaskTemplate:
    tier: int
    name: str
    opcodes: tuple[str, ...]
    input_regs: tuple[str, ...]
    output_regs: tuple[str, ...]


_TASK_TEMPLATES: tuple[_AsmTaskTemplate, ...] = (
    # Tier 1: 1-2 ops
    _AsmTaskTemplate(1, "zero_a", ("XRA A", "HLT"), ("A",), ("A", "CY")),
    _AsmTaskTemplate(1, "add_ab", ("ADD B", "HLT"), ("A", "B"), ("A",)),
    _AsmTaskTemplate(1, "sub_ab", ("SUB B", "HLT"), ("A", "B"), ("A",)),
    _AsmTaskTemplate(1, "double_a", ("ADD A", "HLT"), ("A",), ("A",)),
    _AsmTaskTemplate(1, "complement_a", ("CMA", "HLT"), ("A",), ("A",)),
    _AsmTaskTemplate(1, "xor_ab", ("XRA B", "HLT"), ("A", "B"), ("A",)),
    _AsmTaskTemplate(1, "and_ab", ("ANA B", "HLT"), ("A", "B"), ("A",)),
    _AsmTaskTemplate(1, "or_ab", ("ORA B", "HLT"), ("A", "B"), ("A",)),
    _AsmTaskTemplate(1, "rotate_left_cy", ("RLC", "HLT"), ("A",), ("A", "CY")),
    _AsmTaskTemplate(1, "rotate_right_cy", ("RRC", "HLT"), ("A",), ("A", "CY")),
    # Tier 2: 3-4 ops
    _AsmTaskTemplate(
        2, "twos_complement", ("CMA", "INR A", "HLT"), ("A",), ("A",)
    ),
    _AsmTaskTemplate(
        2, "double_b_plus_1", ("MOV A,B", "ADD A", "INR A", "HLT"), ("B",), ("A",)
    ),
    _AsmTaskTemplate(
        2, "xor_ab_plus_1", ("XRA B", "INR A", "HLT"), ("A", "B"), ("A",)
    ),
    _AsmTaskTemplate(
        2, "swap_ab_via_c", ("MOV C,A", "MOV A,B", "MOV B,C" if "MOV B,C" in OPCODES else "MOV B,A", "HLT"), ("A", "B"), ("A", "B")
    ),
    _AsmTaskTemplate(
        2, "add_with_carry", ("STC", "ADC B", "HLT"), ("A", "B"), ("A", "CY")
    ),
    _AsmTaskTemplate(
        2, "triple_b", ("MOV A,B", "ADD B", "ADD B", "HLT"), ("B",), ("A",)
    ),
    _AsmTaskTemplate(
        2, "a_plus_b_plus_c", ("ADD B", "ADD C", "HLT"), ("A", "B", "C"), ("A",)
    ),
    _AsmTaskTemplate(
        2, "decrement_preserve_cy", ("STC", "DCR A", "HLT"), ("A",), ("A", "CY")
    ),
    # Tier 3: 5-6 ops
    _AsmTaskTemplate(
        3, "quad_a_plus_b", ("ADD A", "ADD A", "ADD B", "HLT"), ("A", "B"), ("A",)
    ),
    _AsmTaskTemplate(
        3, "rotate_twice_left", ("RLC", "RLC", "HLT"), ("A",), ("A", "CY")
    ),
    _AsmTaskTemplate(
        3, "neg_b_plus_a", ("MOV C,A", "MOV A,B", "CMA", "INR A", "ADD C", "HLT"), ("A", "B"), ("A",)
    ),
    _AsmTaskTemplate(
        3, "triple_b_plus_1", ("MOV A,B", "ADD B", "ADD B", "INR A", "HLT"), ("B",), ("A",)
    ),
    _AsmTaskTemplate(
        3, "carry_preserving_inc_pair", ("STC", "INR A", "INR B", "HLT"), ("A", "B"), ("A", "B", "CY")
    ),
    _AsmTaskTemplate(
        3, "mask_and_complement", ("ANA B", "CMA", "INR A", "HLT"), ("A", "B"), ("A",)
    ),
    _AsmTaskTemplate(
        3, "diff_double_a_b", ("ADD A", "SUB B", "DCR A", "HLT"), ("A", "B"), ("A",)
    ),
)

# Clean out swap_ab_via_c fallback if MOV B,C isn't in opcode set — replace with
# genuine register-move idiom using only OPCODES (D = A, A = B, B = D, A = D? Wait: MOV B,D isn't in OPCODES;
# use save-and-restore or valid 4-op sequence).
_VALID_TEMPLATES: tuple[_AsmTaskTemplate, ...] = tuple(
    t for t in _TASK_TEMPLATES if all(op in OPCODES for op in t.opcodes) and t.name != "swap_ab_via_c"
) + (
    _AsmTaskTemplate(
        2, "save_a_load_b", ("MOV C,A", "MOV A,B", "ADD C", "HLT"), ("A", "B"), ("A", "C")
    ),
)

_OPCODE_TO_RULE_ID: dict[str, int] = {op: idx for idx, op in enumerate(OPCODES)}


class Intel8080ProblemGenerator:
    """Generates verified procedural Intel 8080 tasks across Tiers 1-3."""

    def generate_problem(self, rng: random.Random, tier: int = 1) -> ProblemSpec:
        candidates = [t for t in _VALID_TEMPLATES if t.tier == int(tier)]
        if not candidates:
            candidates = list(_VALID_TEMPLATES)
        template = rng.choice(candidates)

        num_examples = rng.randint(2, 5)
        io_examples: list[tuple[tuple[Any, ...], dict[str, int]]] = []
        seen_inputs: set[tuple[tuple[str, int], ...]] = set()

        while len(io_examples) < num_examples:
            in_map: dict[str, int] = {}
            for reg in template.input_regs:
                if reg == "CY":
                    in_map[reg] = rng.randint(0, 1)
                else:
                    in_map[reg] = rng.randint(0, 255)
            key = tuple(sorted(in_map.items()))
            if key in seen_inputs:
                continue
            seen_inputs.add(key)

            final_cpu = run_program(template.opcodes, CPUState.from_dict(in_map))
            out_map = {reg: final_cpu.get(reg) for reg in template.output_regs}
            io_examples.append(((in_map,), out_map))

        rng.shuffle(io_examples)
        v_res = verify_8080_program(template.opcodes, io_examples)
        if not v_res.solved:
            raise RuntimeError(
                f"Template {template.name!r} failed self-verification: {v_res.error}"
            )

        actions = tuple(
            ((idx,), _OPCODE_TO_RULE_ID[op])
            for idx, op in enumerate(template.opcodes)
        )
        return ProblemSpec(
            problem_id=f"i8080_t{template.tier}_{template.name}_{rng.randint(0, 999999):06d}",
            tier=template.tier,
            task_name=template.name,
            io_examples=tuple(io_examples),
            reference_code=render_assembly(template.opcodes, include_tstates=True),
            reference_actions=actions,
        )
