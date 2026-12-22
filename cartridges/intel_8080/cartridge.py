"""Intel8080Cartridge implementing Quintessa's Cartridge SDK (strictly PyTorch-free)."""

from __future__ import annotations

import ast
import json
import operator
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


_ALLOWED_REGS: frozenset[str] = frozenset({"A", "B", "C", "D", "E"})
_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Invert: operator.invert,
}
_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
    ast.Mod: operator.mod,
}
_CANONICAL_8BIT_VALS: tuple[int, ...] = (0, 1, 5, 120, 255)
_CANONICAL_8BIT_B: tuple[int, ...] = (1, 3, 7, 128, 10)
_CANONICAL_8BIT_C: tuple[int, ...] = (2, 4, 6, 15, 255)


def _safe_eval_8080_expr(expr: str, env: Mapping[str, int]) -> int:
    """Strictly AST-whitelisted evaluator for Intel 8080 register-transfer expressions."""
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError(f"Intel 8080 expression must be a non-empty string, got {expr!r}")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid Intel 8080 expression {expr!r}: {exc}") from exc

    def _eval(node: ast.AST) -> int:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, int):
                raise ValueError(f"Only integer literals are allowed in {expr!r}")
            return int(node.value)
        if isinstance(node, ast.Name):
            name = node.id.upper()
            if name not in _ALLOWED_REGS:
                raise ValueError(f"Disallowed identifier {node.id!r} in Intel 8080 expr")
            if name not in env:
                raise ValueError(f"Register {name!r} referenced in expr but missing from inputs")
            return int(env[name])
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return int(_UNARY_OPS[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.LShift) and not (0 <= right <= 16):
                raise ValueError(f"Shift count out of safe range (0..16): {right}")
            if isinstance(node.op, ast.RShift) and not (0 <= right <= 16):
                raise ValueError(f"Shift count out of safe range (0..16): {right}")
            if isinstance(node.op, ast.Mod) and right == 0:
                raise ValueError("Modulo by zero in Intel 8080 expr")
            return int(_BIN_OPS[type(node.op)](left, right))
        raise ValueError(f"Disallowed AST node {type(node).__name__} in Intel 8080 expr {expr!r}")

    return _eval(tree.body) & 0xFF


def compile_8080_symbolic_spec(spec: Mapping[str, Any]) -> tuple[tuple[tuple[dict[str, int], ...], dict[str, int]], ...]:
    """Compile {'inputs': ['A', ...], 'expr': {'A': '(-A) & 0xFF'}} into exact 8-bit I/O pairs."""
    raw_inputs = spec.get("inputs")
    raw_expr = spec.get("expr")
    if not isinstance(raw_inputs, list) or not raw_inputs:
        raise ValueError("Intel 8080 symbolic spec requires non-empty 'inputs' list")
    if not isinstance(raw_expr, Mapping) or not raw_expr:
        raise ValueError("Intel 8080 symbolic spec requires non-empty 'expr' dict")

    in_regs: list[str] = []
    for r in raw_inputs:
        name = str(r).strip().upper()
        if name not in _ALLOWED_REGS:
            raise ValueError(f"Invalid Intel 8080 input register {r!r}")
        if name not in in_regs:
            in_regs.append(name)

    expr_map: dict[str, str] = {}
    for k, v in raw_expr.items():
        name = str(k).strip().upper()
        if name not in _ALLOWED_REGS:
            raise ValueError(f"Invalid Intel 8080 output register {k!r}")
        expr_map[name] = str(v)

    pools: dict[str, tuple[int, ...]] = {
        "A": _CANONICAL_8BIT_VALS,
        "B": _CANONICAL_8BIT_B,
        "C": _CANONICAL_8BIT_C,
        "D": (0, 4, 15, 64, 200),
        "E": (1, 2, 8, 32, 250),
    }

    pairs: list[tuple[tuple[dict[str, int], ...], dict[str, int]]] = []
    for i in range(5):
        env = {reg: pools[reg][i] & 0xFF for reg in in_regs}
        out_env = {out_reg: _safe_eval_8080_expr(expr_str, env) for out_reg, expr_str in expr_map.items()}
        pairs.append(((env,), out_env))
    return tuple(pairs)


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
            if isinstance(parsed, Mapping) and "spec" in parsed and isinstance(parsed["spec"], Mapping):
                pairs = list(compile_8080_symbolic_spec(parsed["spec"]))
            elif (
                isinstance(parsed, Mapping)
                and "inputs" in parsed
                and "expr" in parsed
                and isinstance(parsed["inputs"], list)
                and isinstance(parsed["expr"], Mapping)
            ):
                pairs = list(compile_8080_symbolic_spec(parsed))
            elif (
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
