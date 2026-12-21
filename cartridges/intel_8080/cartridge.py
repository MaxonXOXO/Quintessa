"""Intel8080Cartridge implementing Quintessa's Cartridge SDK (strictly PyTorch-free)."""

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
from cartridges.intel_8080.generator import Intel8080ProblemGenerator
from cartridges.intel_8080.grammar import (
    Intel8080State,
    encode_8080_state_with_paths,
    render_assembly,
)
from cartridges.intel_8080.verifier import verify_8080_program

_MANIFEST_PATH = Path(__file__).resolve().parent / "manifest.json"


def _extract_io_examples(spec: Any) -> tuple[tuple[Any, Any], ...]:
    raw = spec.io_examples if hasattr(spec, "io_examples") else spec
    return tuple(raw)


def _normalize_reg_pair(pair: Any) -> tuple[tuple[dict[str, int], ...], dict[str, int]]:
    if isinstance(pair, Mapping):
        if "input" not in pair or "output" not in pair:
            raise ValueError("JSON object pairs require 'input' and 'output' keys")
        in_map, out_map = pair["input"], pair["output"]
    elif isinstance(pair, (list, tuple)) and len(pair) == 2:
        in_map, out_map = pair
    else:
        raise ValueError(f"Expected [{{in_regs}}, {{out_regs}}] pair, got {pair!r}")

    if not isinstance(in_map, Mapping) or not isinstance(out_map, Mapping):
        raise ValueError(
            f"Intel 8080 register specs must be dicts, got input={type(in_map).__name__}, "
            f"output={type(out_map).__name__}"
        )
    norm_in = {str(k).upper(): int(v) for k, v in in_map.items()}
    norm_out = {str(k).upper(): int(v) for k, v in out_map.items()}
    return ((norm_in,), norm_out)


class Intel8080Cartridge(Cartridge):
    """Cartridge adapter for cycle-accurate Intel 8080 8-bit assembly synthesis."""

    def __init__(
        self,
        manifest: CartridgeManifest | None = None,
        max_steps: int = 10,
    ) -> None:
        self._manifest = (
            manifest if manifest is not None else CartridgeManifest.from_json(_MANIFEST_PATH)
        )
        self._max_steps = int(max_steps)
        self._generator = Intel8080ProblemGenerator()

    @property
    def manifest(self) -> CartridgeManifest:
        return self._manifest

    def initial_state(self, spec: Any) -> Intel8080State:
        return Intel8080State.from_io(
            io_examples=_extract_io_examples(spec),
            max_steps=self._max_steps,
        )

    def legal_actions(self, state: Intel8080State) -> list[tuple[tuple[int, ...], int]]:
        return state.get_legal_actions()

    def step(self, state: Intel8080State, action: tuple[Any, int]) -> Intel8080State:
        return state.apply_action(action)

    def is_terminal(self, state: Intel8080State) -> bool:
        return state.is_terminal

    def verify(self, state: Intel8080State, spec: Any) -> VerificationResult:
        return verify_8080_program(state.instructions, _extract_io_examples(spec))

    def encode(self, state: Intel8080State) -> EncodedTree:
        tids, depths, parents, _ = encode_8080_state_with_paths(
            io_examples=state.io_examples,
            instructions=state.instructions,
            has_hole=state.has_hole,
        )
        return EncodedTree(
            tokens=tuple(tids),
            depths=tuple(depths),
            parent_indices=tuple(parents),
        )

    def render(self, state: Intel8080State) -> str:
        return render_assembly(state.instructions, include_tstates=True)

    def generate_problem(self, rng: random.Random, tier: int = 1) -> ProblemSpec:
        return self._generator.generate_problem(rng=rng, tier=tier)

    def parse_spec(self, raw_text: str) -> ProblemSpec:
        """Parse semicolon-separated register dict pairs or a JSON array of pairs.

        Example:
            '[{"A": 5, "B": 3}, {"A": 8}]; [{"A": 10, "B": 2}, {"A": 12}]'
        """
        text = raw_text.strip()
        if not text:
            raise ValueError("No Intel 8080 register specification provided")

        pairs: list[tuple[tuple[dict[str, int], ...], dict[str, int]]] = []
        if ";" in text:
            for seg in (s.strip() for s in text.split(";") if s.strip()):
                try:
                    raw = json.loads(seg)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON register pair {seg!r}: {exc}") from exc
                pairs.append(_normalize_reg_pair(raw))
        else:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON register spec {text!r}: {exc}") from exc
            if (
                isinstance(parsed, list)
                and parsed
                and len(parsed) % 2 == 0
                and all(
                    isinstance(item, Mapping)
                    and not ("input" in item and "output" in item)
                    for item in parsed
                )
            ):
                paired = [[parsed[i], parsed[i + 1]] for i in range(0, len(parsed), 2)]
                pairs = [_normalize_reg_pair(item) for item in paired]
            elif (
                isinstance(parsed, list)
                and parsed
                and all(
                    (isinstance(item, list) and len(item) == 2 and isinstance(item[0], Mapping))
                    or (isinstance(item, Mapping) and "input" in item and "output" in item)
                    for item in parsed
                )
            ):
                pairs = [_normalize_reg_pair(item) for item in parsed]
            else:
                pairs = [_normalize_reg_pair(parsed)]

        return ProblemSpec(
            problem_id="i8080_cli_spec",
            tier=0,
            task_name="cli_spec",
            io_examples=tuple(pairs),
        )


def load_cartridge() -> Intel8080Cartridge:
    """Factory entry point used by CartridgeRegistry."""
    return Intel8080Cartridge()
