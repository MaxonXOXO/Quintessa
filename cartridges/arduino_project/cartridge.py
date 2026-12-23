"""ArduinoProjectCartridge implementing Quintessa's Cartridge SDK (zero PyTorch)."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any, Mapping

from cartridges.arduino_project.boards import get_board
from cartridges.arduino_project.generator import ArduinoProblemGenerator, ArduinoProblemSpec
from cartridges.arduino_project.rules import ArduinoRuleID, apply_rule, get_legal_actions
from cartridges.arduino_project.state import ProjectState, freeze_requirements
from cartridges.arduino_project.tokenizer import encode_project_state
from cartridges.arduino_project.verifier import ArduinoVerificationResult, verify_project_state
from cartridges.base import (
    Cartridge,
    CartridgeManifest,
    EncodedTree,
)

_MANIFEST_PATH = Path(__file__).resolve().parent / "manifest.json"


class ArduinoProjectCartridge(Cartridge):
    """Stateful, multi-turn Arduino sketch synthesis and delta-editing cartridge."""

    def __init__(self, manifest: CartridgeManifest | None = None, max_steps: int = 12) -> None:
        self._manifest = (
            manifest if manifest is not None else CartridgeManifest.from_json(_MANIFEST_PATH)
        )
        self.max_steps = int(max_steps)

    @property
    def manifest(self) -> CartridgeManifest:
        return self._manifest

    def initial_state(self, spec: Any) -> ProjectState:
        board = str(getattr(spec, "board", "arduino:avr:uno"))
        get_board(board)
        base = getattr(spec, "base_state", None)
        features = tuple(getattr(spec, "features", ()))
        reqs = freeze_requirements(getattr(spec, "requirements", None))
        overrides = tuple(getattr(spec, "pin_overrides", ()))
        dht_type = str(getattr(spec, "dht_type", "DHT22"))
        if isinstance(base, ProjectState):
            return base.next_state(
                spec_features=features,
                is_terminal=False,
                is_solved=False,
                pass_ratio=0.0,
                soft_score=0.0,
                verify_result=None,
                turn_requirements=reqs,
                pin_overrides=overrides,
                dht_type=dht_type,
            )
        turn = int(getattr(spec, "turn", 1))
        return ProjectState(
            board=board,
            turn=turn,
            spec_features=features,
            max_steps=self.max_steps,
            max_seq_len=self._manifest.max_seq_len,
            turn_requirements=reqs,
            pin_overrides=overrides,
            dht_type=dht_type,
        )

    def next_turn(self, state: ProjectState, next_spec: Any = None) -> ProjectState:
        """Advance an existing ProjectState to the next turn while preserving all pins/code."""
        features = tuple(getattr(next_spec, "features", ())) if next_spec is not None else ()
        reqs = getattr(next_spec, "requirements", None) if next_spec is not None else None
        overrides = tuple(getattr(next_spec, "pin_overrides", ())) if next_spec is not None else ()
        dht_type = str(getattr(next_spec, "dht_type", state.dht_type)) if next_spec is not None else state.dht_type
        return state.advance_turn(
            spec_features=features,
            turn_requirements=reqs,
            pin_overrides=overrides,
            dht_type=dht_type,
        )

    def legal_actions(
        self,
        state: ProjectState,
        spec: Any = None,
    ) -> list[tuple[tuple[int, ...], ArduinoRuleID]]:
        active_spec = spec if spec is not None else state._spec_view()
        return get_legal_actions(state, spec=active_spec)

    def step(
        self,
        state: ProjectState,
        action: tuple[Any, int],
        spec: Any = None,
    ) -> ProjectState:
        if spec is None:
            return state.apply_action(action)
        _node_ref, rule_id = action
        return apply_rule(state, rule_id, spec=spec)

    def is_terminal(self, state: ProjectState) -> bool:
        return state.is_terminal

    def verify(
        self,
        state: ProjectState,
        spec: Any,
        *,
        compile_check: bool = False,
    ) -> ArduinoVerificationResult:
        return verify_project_state(state, spec, compile_check=compile_check)

    def encode(self, state: ProjectState) -> EncodedTree:
        return encode_project_state(state, max_seq_len=self._manifest.max_seq_len)

    def render(self, state: ProjectState) -> str:
        return state.render_ino()

    def generate_problem(self, rng: random.Random, tier: int = 1) -> ArduinoProblemSpec:
        return ArduinoProblemGenerator(seed=rng.getrandbits(32)).generate_problem(tier=tier, rng=rng)

    def parse_spec(self, raw_text: str) -> ArduinoProblemSpec:
        text = raw_text.strip()
        if not text:
            raise ValueError("No Arduino project spec provided")
        parsed = json.loads(text)
        if not isinstance(parsed, Mapping):
            raise ValueError("Arduino project spec must be a JSON object")

        board = str(parsed.get("board", "arduino:avr:uno"))
        get_board(board)
        turn = int(parsed.get("turn", 1))
        requirements = dict(parsed.get("requirements", {}))
        raw_overrides = parsed.get("pin_overrides", {}) or {}
        if isinstance(raw_overrides, Mapping):
            overrides = tuple((str(k).upper(), str(v)) for k, v in raw_overrides.items())
        else:
            overrides = tuple((str(k).upper(), str(v)) for k, v in raw_overrides)
        dht_type = str(parsed.get("dht_type", "DHT22")).upper()
        features = tuple(str(f) for f in parsed.get("features", ()))

        return ArduinoProblemSpec(
            problem_id=str(parsed.get("problem_id", "arduino_cli_spec")),
            tier=int(parsed.get("tier", 0)),
            task_name=str(parsed.get("task_name", "cli_spec")),
            io_examples=((("board",), board),),
            board=board,
            turn=turn,
            requirements=requirements,
            pin_overrides=overrides,
            dht_type=dht_type,
            features=features,
        )


def load_cartridge() -> ArduinoProjectCartridge:
    """Factory entry point used by CartridgeRegistry."""
    return ArduinoProjectCartridge()
