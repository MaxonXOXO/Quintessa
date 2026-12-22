"""Atmega328pCartridge implementing Quintessa's Cartridge SDK (strictly PyTorch-free)."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any, Mapping

from cartridges.base import (
    Cartridge,
    CartridgeManifest,
    EncodedTree,
    ProblemSpec,
    VerificationResult,
)
from cartridges.atmega328p.generator import (
    AvrProblemGenerator,
    AvrProblemSpec,
    ProceduralAvrGenerator,
)
from cartridges.atmega328p.rules import AvrRuleID
from cartridges.atmega328p.state import AvrSynthesisState
from cartridges.atmega328p.tokenizer import encode_avr_state
from cartridges.atmega328p.verifier import normalize_constraints, verify_avr_program

_MANIFEST_PATH = Path(__file__).resolve().parent / "manifest.json"


def _extract_constraints_and_features(
    spec: Any,
) -> tuple[tuple[tuple[str, int, int], ...], tuple[str, ...]]:
    if hasattr(spec, "constraints") and spec.constraints:
        return tuple(spec.constraints), tuple(getattr(spec, "features", ()))
    if isinstance(spec, Mapping):
        if "registers" in spec and isinstance(spec["registers"], Mapping):
            feats = tuple(str(f) for f in spec.get("features", ()))
            return normalize_constraints(spec["registers"]), feats
        return normalize_constraints(spec), ()
    if hasattr(spec, "io_examples") and spec.io_examples:
        pairs = []
        for raw_in, raw_out in spec.io_examples:
            reg = raw_in[0] if isinstance(raw_in, (tuple, list)) else raw_in
            if isinstance(raw_out, Mapping):
                pairs.append(
                    (str(reg).upper(), int(raw_out.get("mask", 0xFF)), int(raw_out.get("value", 0)))
                )
            else:
                pairs.append((str(reg).upper(), 0xFF, int(raw_out)))
        return tuple(pairs), tuple(getattr(spec, "features", ()))
    raise ValueError(f"Cannot extract ATmega328P register constraints from {spec!r}")


class Atmega328pCartridge(Cartridge):
    """Cartridge adapter for bare-metal ATmega328P register-init synthesis."""

    def __init__(
        self,
        manifest: CartridgeManifest | None = None,
        max_steps: int = 16,
    ) -> None:
        self._manifest = (
            manifest if manifest is not None else CartridgeManifest.from_json(_MANIFEST_PATH)
        )
        self.max_steps = int(max_steps)

    @property
    def manifest(self) -> CartridgeManifest:
        return self._manifest

    def initial_state(self, spec: Any) -> AvrSynthesisState:
        constraints, features = _extract_constraints_and_features(spec)
        return AvrSynthesisState.from_constraints(
            spec_constraints=constraints,
            features=features,
            max_steps=self.max_steps,
            max_seq_len=self._manifest.max_seq_len,
        )

    def legal_actions(
        self, state: AvrSynthesisState
    ) -> list[tuple[tuple[int, ...], AvrRuleID]]:
        return state.get_legal_actions()

    def step(
        self, state: AvrSynthesisState, action: tuple[Any, int]
    ) -> AvrSynthesisState:
        return state.apply_action(action)

    def is_terminal(self, state: AvrSynthesisState) -> bool:
        return state.is_terminal

    def verify(self, state: AvrSynthesisState, spec: Any) -> VerificationResult:
        constraints, _ = _extract_constraints_and_features(spec)
        return verify_avr_program(state.emitted_rules, constraints)

    def encode(self, state: AvrSynthesisState) -> EncodedTree:
        return encode_avr_state(
            spec_constraints=state.constraints,
            emitted_rules=state.emitted_rules,
            features=state.features,
            max_seq_len=self._manifest.max_seq_len,
        )

    def render(self, state: AvrSynthesisState) -> str:
        return state.render_c()

    def generate_problem(self, rng: random.Random, tier: int = 1) -> AvrProblemSpec:
        seed = rng.getrandbits(32)
        if rng.random() < 0.6:
            return AvrProblemGenerator(seed=seed).generate_problem(tier=tier, rng=rng)
        cands = ProceduralAvrGenerator(seed=seed).generate(count=1, max_attempts=100)
        if cands:
            return cands[0]
        return AvrProblemGenerator(seed=seed).generate_problem(tier=tier, rng=rng)

    def parse_spec(self, raw_text: str) -> ProblemSpec:
        """Parse JSON register constraints into an AvrProblemSpec.

        Examples:
            '{"registers": {"DDRB": 32, "PORTB": 32}}'
            '{"DDRB": {"mask": 32, "value": 32}, "PORTB": 32}'
        """
        text = raw_text.strip()
        if not text:
            raise ValueError("No ATmega328P register specification provided")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid ATmega328P JSON spec: {exc}") from exc
        if not isinstance(parsed, Mapping):
            raise ValueError("ATmega328P spec must be a JSON object")

        if "registers" in parsed and isinstance(parsed["registers"], Mapping):
            constraints = normalize_constraints(parsed["registers"])
            features = tuple(str(f) for f in parsed.get("features", ()))
        else:
            constraints = normalize_constraints(parsed)
            features = ()

        if not constraints:
            raise ValueError("ATmega328P spec must specify at least one register constraint")

        return AvrProblemSpec(
            problem_id="avr_cli_spec",
            tier=0,
            task_name="cli_spec",
            io_examples=tuple(((c[0],), c[2]) for c in constraints),
            constraints=constraints,
            features=features,
        )


def load_cartridge() -> Atmega328pCartridge:
    """Factory entry point used by CartridgeRegistry."""
    return Atmega328pCartridge()
