"""Core dataclasses and abstract interface for Quintessa domain cartridges.

Zero PyTorch imports allowed in cartridges/.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import json
from pathlib import Path
import random
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable


@dataclass(frozen=True)
class CartridgeManifest:
    """Static metadata describing a Quintessa domain cartridge."""

    name: str
    version: str
    description: str
    vocab_size: int
    num_rules: int
    max_seq_len: int
    default_adapter_path: str | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("CartridgeManifest.name must be non-empty")
        if self.vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {self.vocab_size}")
        if self.num_rules < 1:
            raise ValueError(f"num_rules must be >= 1, got {self.num_rules}")
        if self.max_seq_len < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {self.max_seq_len}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize manifest to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "vocab_size": self.vocab_size,
            "num_rules": self.num_rules,
            "max_seq_len": self.max_seq_len,
            "default_adapter_path": self.default_adapter_path,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CartridgeManifest:
        """Deserialize a CartridgeManifest from a mapping."""
        return cls(
            name=str(data["name"]),
            version=str(data["version"]),
            description=str(data["description"]),
            vocab_size=int(data["vocab_size"]),
            num_rules=int(data["num_rules"]),
            max_seq_len=int(data["max_seq_len"]),
            default_adapter_path=(
                str(data["default_adapter_path"])
                if data.get("default_adapter_path") is not None
                else None
            ),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> CartridgeManifest:
        """Load a CartridgeManifest from a manifest.json file."""
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data)


@dataclass(frozen=True)
class EncodedTree:
    """Tree-aware prefix encoding ready for System 1 backbone input."""

    tokens: tuple[int, ...]
    depths: tuple[int, ...]
    parent_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        if not (len(self.tokens) == len(self.depths) == len(self.parent_indices)):
            raise ValueError(
                "EncodedTree lengths must match: "
                f"tokens={len(self.tokens)}, depths={len(self.depths)}, "
                f"parent_indices={len(self.parent_indices)}"
            )


@dataclass(frozen=True)
class VerificationResult:
    """Strict deterministic verification outcome for a candidate state."""

    solved: bool
    pass_ratio: float
    soft_score: float
    passed: int = 0
    total: int = 0
    output: str = ""
    error: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.solved, bool):
            raise TypeError(f"solved must be a strict bool, got {type(self.solved).__name__}")
        if not (0.0 <= self.pass_ratio <= 1.0):
            raise ValueError(f"pass_ratio must be in [0.0, 1.0], got {self.pass_ratio}")
        if not (0.0 <= self.soft_score <= 1.0):
            raise ValueError(f"soft_score must be in [0.0, 1.0], got {self.soft_score}")


@dataclass(frozen=True)
class ProblemSpec:
    """Domain-agnostic specification for a single synthesis/reasoning task."""

    problem_id: str
    tier: int
    task_name: str
    io_examples: tuple[tuple[tuple[Any, ...], Any], ...]
    reference_code: str | None = None
    reference_actions: tuple[tuple[Any, int], ...] = field(default_factory=tuple)


@runtime_checkable
class CartridgeProtocol(Protocol):
    """Structural protocol for Quintessa domain cartridges."""

    @property
    def manifest(self) -> CartridgeManifest: ...

    def initial_state(self, spec: Any) -> Any: ...

    def legal_actions(self, state: Any) -> list[tuple[Any, int]]: ...

    def step(self, state: Any, action: tuple[Any, int]) -> Any: ...

    def is_terminal(self, state: Any) -> bool: ...

    def verify(self, state: Any, spec: Any) -> VerificationResult: ...

    def encode(self, state: Any) -> EncodedTree: ...

    def render(self, state: Any) -> str: ...

    def generate_problem(self, rng: random.Random, tier: int = 1) -> ProblemSpec: ...


class Cartridge(ABC):
    """Abstract base class for Quintessa domain cartridges."""

    @property
    @abstractmethod
    def manifest(self) -> CartridgeManifest:
        """Return static metadata manifest for this cartridge."""

    @abstractmethod
    def initial_state(self, spec: Any) -> Any:
        """Construct an immutable initial search state from a problem spec."""

    @abstractmethod
    def legal_actions(self, state: Any) -> list[tuple[Any, int]]:
        """Return legal (node_ref, rule_id) actions available from state."""

    @abstractmethod
    def step(self, state: Any, action: tuple[Any, int]) -> Any:
        """Purely apply an action and return the next immutable state."""

    @abstractmethod
    def is_terminal(self, state: Any) -> bool:
        """Return True if state is terminal (solved, complete, or out of budget)."""

    @abstractmethod
    def verify(self, state: Any, spec: Any) -> VerificationResult:
        """Strictly verify state against spec with binary solved + soft score."""

    @abstractmethod
    def encode(self, state: Any) -> EncodedTree:
        """Encode state into (tokens, depths, parent_indices) for System 1."""

    @abstractmethod
    def render(self, state: Any) -> str:
        """Render state into human-readable domain output."""

    @abstractmethod
    def generate_problem(self, rng: random.Random, tier: int = 1) -> ProblemSpec:
        """Generate a single verifiable ProblemSpec for the requested tier."""

    def parse_spec(self, raw_text: str) -> ProblemSpec:
        """Parse a user-supplied CLI/REPL specification string into a ProblemSpec.

        Default accepts semicolon-separated JSON `[input, output]` pairs or a
        JSON array of `[input, output]` pairs / `{"input": ..., "output": ...}` objects.
        Domain cartridges (e.g. `intel_8080`) may override this for custom syntax.
        """
        text = raw_text.strip()
        if not text:
            raise ValueError("No specification provided")

        def _pair_to_io(pair: Any) -> tuple[tuple[Any, ...], Any]:
            if isinstance(pair, dict):
                if "input" not in pair or "output" not in pair:
                    raise ValueError("JSON object pairs need 'input' and 'output' keys")
                return (pair["input"],), pair["output"]
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                return (pair[0],), pair[1]
            raise ValueError(f"Each pair must be [input, output], got: {pair!r}")

        examples: list[tuple[tuple[Any, ...], Any]] = []
        if ";" in text:
            segments = [s.strip() for s in text.split(";") if s.strip()]
            for seg in segments:
                try:
                    pair = json.loads(seg)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON pair {seg!r}: {exc}") from exc
                examples.append(_pair_to_io(pair))
        else:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON spec {text!r}: {exc}") from exc
            if (
                isinstance(parsed, list)
                and parsed
                and all(
                    (isinstance(item, list) and len(item) == 2)
                    or (isinstance(item, dict) and "input" in item and "output" in item)
                    for item in parsed
                )
            ):
                examples = [_pair_to_io(p) for p in parsed]
            else:
                examples = [_pair_to_io(parsed)]

        return ProblemSpec(
            problem_id="cli_spec",
            tier=0,
            task_name="cli_spec",
            io_examples=tuple(examples),
        )
