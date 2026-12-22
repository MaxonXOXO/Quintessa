"""python_core Cartridge wrapping existing env_code/ and data_code/ modules.

Zero PyTorch imports allowed in cartridges/.
"""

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
from data_code.generator import CodeProblemGenerator
from data_code.procedural import ProceduralCodeGenerator
from env_code.rules import CodeRuleID
from env_code.state import CodeSynthesisState
from env_code.tokenizer import encode_synthesis_state
from env_code.verifier import verify_program

_MANIFEST_PATH = Path(__file__).resolve().parent / "manifest.json"


_PY_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Not: operator.not_,
}
_PY_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: operator.pow,
}
_PY_CMP_OPS: dict[type[ast.cmpop], Any] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}
_CORE_LIST_SUITE: tuple[list[int], ...] = (
    [],
    [1, 2, 3, 4],
    [-3, -2, 0, 5],
    [-1, 3, -5],
    [2, -4, 4, 1],
)
_CORE_NONEMPTY_SUITE: tuple[list[int], ...] = (
    [3, 1, 7, 2],
    [-5, -2, -9, -1],
    [4, 8, 2, 10],
    [-3, 0, 5, -1],
)


def _safe_eval_x_expr(expr: str, x: int) -> Any:
    """Strictly AST-whitelisted evaluator over integer variable `x` (plus `max(0, x)`)."""
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError(f"Expression must be a non-empty string, got {expr!r}")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression {expr!r}: {exc}") from exc

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError(f"Disallowed literal {node.value!r} in {expr!r}")
            return int(node.value) if isinstance(node.value, int) else node.value
        if isinstance(node, ast.Name):
            if node.id != "x":
                raise ValueError(f"Only variable 'x' is allowed in {expr!r}, got {node.id!r}")
            return x
        if isinstance(node, ast.UnaryOp) and type(node.op) in _PY_UNARY_OPS:
            return _PY_UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _PY_BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and (not isinstance(right, int) or not (0 <= right <= 4)):
                raise ValueError(f"Exponent out of safe range (0..4): {right!r}")
            if isinstance(node.op, (ast.Mod, ast.FloorDiv)) and right == 0:
                raise ValueError("Division/modulo by zero in expression")
            return _PY_BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.BoolOp):
            vals = [_eval(v) for v in node.values]
            if isinstance(node.op, ast.And):
                return all(bool(v) for v in vals)
            if isinstance(node.op, ast.Or):
                return any(bool(v) for v in vals)
            raise ValueError(f"Disallowed bool op in {expr!r}")
        if isinstance(node, ast.Compare):
            left = _eval(node.left)
            for op, comp in zip(node.ops, node.comparators):
                if type(op) not in _PY_CMP_OPS:
                    raise ValueError(f"Disallowed comparison {type(op).__name__} in {expr!r}")
                right = _eval(comp)
                if not _PY_CMP_OPS[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Name)
                and node.func.id in ("max", "min", "abs")
                and not node.keywords
            ):
                args = [_eval(a) for a in node.args]
                if node.func.id == "abs" and len(args) == 1:
                    return abs(args[0])
                if node.func.id == "max" and len(args) == 2:
                    return max(args[0], args[1])
                if node.func.id == "min" and len(args) == 2:
                    return min(args[0], args[1])
            raise ValueError(f"Disallowed call in expression {expr!r}")
        raise ValueError(f"Disallowed AST node {type(node).__name__} in expression {expr!r}")

    return _eval(tree.body)


def compile_core_pipeline_spec(spec: Mapping[str, Any]) -> tuple[tuple[tuple[Any, ...], Any], ...]:
    """Deterministically compile a python_core compositional pipeline spec to exact I/O pairs."""
    op = str(spec.get("op", "")).strip().lower()
    map_expr = spec.get("map")
    filter_expr = spec.get("filter")
    valid_ops = {
        "sum",
        "count",
        "filter",
        "map",
        "max",
        "min",
        "index_weighted_sum",
        "even_index_sum",
    }
    if op not in valid_ops:
        raise ValueError(f"Unsupported python_core op {op!r}. Expected one of: {sorted(valid_ops)}")

    if map_expr is not None:
        _safe_eval_x_expr(str(map_expr), 1)
    if filter_expr is not None:
        _safe_eval_x_expr(str(filter_expr), 1)

    suite = _CORE_NONEMPTY_SUITE if op in ("max", "min") else _CORE_LIST_SUITE
    pairs: list[tuple[tuple[Any, ...], Any]] = []
    for xs in suite:
        filtered = [x for x in xs if bool(_safe_eval_x_expr(str(filter_expr), x))] if filter_expr is not None else list(xs)
        mapped = [int(_safe_eval_x_expr(str(map_expr), x)) for x in filtered] if map_expr is not None else filtered
        if op == "sum":
            out: Any = sum(mapped)
        elif op == "count":
            out = len(mapped)
        elif op in ("filter", "map"):
            out = mapped
        elif op == "max":
            out = max(mapped)
        elif op == "min":
            out = min(mapped)
        elif op == "index_weighted_sum":
            out = sum(i * v for i, v in enumerate(mapped))
        elif op == "even_index_sum":
            out = sum(v for i, v in enumerate(mapped) if i % 2 == 0)
        else:
            raise ValueError(f"Unsupported op {op!r}")
        pairs.append(((list(xs),), out))
    return tuple(pairs)


def _extract_io_examples(spec: Any) -> tuple[tuple[tuple[Any, ...], Any], ...]:
    if hasattr(spec, "io_examples"):
        raw = spec.io_examples
    else:
        raw = spec
    return tuple((tuple(inputs), output) for inputs, output in raw)


class PythonCoreCartridge(Cartridge):
    """Cartridge adapter for Quintessa v3.5 Python AST program synthesis."""

    def __init__(
        self,
        manifest: CartridgeManifest | None = None,
        max_steps: int = 24,
        max_depth: int = 12,
        max_exec_steps: int = 5000,
    ) -> None:
        self._manifest = (
            manifest if manifest is not None else CartridgeManifest.from_json(_MANIFEST_PATH)
        )
        self._max_steps = int(max_steps)
        self._max_depth = int(max_depth)
        self._max_exec_steps = int(max_exec_steps)

    @property
    def manifest(self) -> CartridgeManifest:
        return self._manifest

    def initial_state(self, spec: Any) -> CodeSynthesisState:
        io_examples = _extract_io_examples(spec)
        return CodeSynthesisState.from_io(
            io_examples=io_examples,
            max_steps=self._max_steps,
            max_depth=self._max_depth,
            max_exec_steps=self._max_exec_steps,
        )

    def legal_actions(self, state: CodeSynthesisState) -> list[tuple[tuple[int, ...], CodeRuleID]]:
        return state.get_legal_actions()

    def step(
        self,
        state: CodeSynthesisState,
        action: tuple[Any, int],
    ) -> CodeSynthesisState:
        return state.apply_action(action)

    def is_terminal(self, state: CodeSynthesisState) -> bool:
        return state.is_terminal

    def verify(self, state: CodeSynthesisState, spec: Any) -> VerificationResult:
        io_examples = _extract_io_examples(spec)
        res = verify_program(
            state.tree,
            io_examples,
            max_exec_steps=state.max_exec_steps,
        )
        return VerificationResult(
            solved=bool(res.is_solved),
            pass_ratio=float(res.pass_ratio),
            soft_score=float(res.soft_score),
            passed=int(res.passed),
            total=int(res.total),
            output=res.code,
            error=res.error,
        )

    def encode(self, state: CodeSynthesisState) -> EncodedTree:
        tids, depths, parents = encode_synthesis_state(
            io_examples=list(state.io_examples),
            partial_ast=state.tree,
        )
        return EncodedTree(
            tokens=tuple(tids),
            depths=tuple(depths),
            parent_indices=tuple(parents),
        )

    def render(self, state: CodeSynthesisState) -> str:
        return ast.unparse(state.tree)

    def parse_spec(self, raw_text: str) -> ProblemSpec:
        """Parse symbolic pipeline spec ({'spec': {...}}), JSON list, or semicolon CLI pairs."""
        text = raw_text.strip()
        if not text:
            raise ValueError("No python_core specification provided")
        if ";" in text:
            pairs: list[tuple[tuple[Any, ...], Any]] = []
            for seg in (s.strip() for s in text.split(";") if s.strip()):
                item = json.loads(seg)
                if isinstance(item, list) and len(item) == 2:
                    pairs.append(((list(item[0]),), item[1]))
                else:
                    raise ValueError(f"Expected [input_list, output] pair, got {item!r}")
            return ProblemSpec(
                problem_id="pycore_cli_spec",
                tier=0,
                task_name="cli_spec",
                io_examples=tuple(pairs),
            )
        parsed = json.loads(text)
        if isinstance(parsed, Mapping) and "spec" in parsed and isinstance(parsed["spec"], Mapping):
            io_examples = compile_core_pipeline_spec(parsed["spec"])
            return ProblemSpec(
                problem_id="pycore_symbolic_spec",
                tier=0,
                task_name=str(parsed["spec"].get("op", "symbolic_spec")),
                io_examples=io_examples,
            )
        if isinstance(parsed, Mapping) and "op" in parsed:
            io_examples = compile_core_pipeline_spec(parsed)
            return ProblemSpec(
                problem_id="pycore_symbolic_spec",
                tier=0,
                task_name=str(parsed.get("op", "symbolic_spec")),
                io_examples=io_examples,
            )
        if isinstance(parsed, list):
            pairs: list[tuple[tuple[Any, ...], Any]] = []
            for item in parsed:
                if isinstance(item, list) and len(item) == 2:
                    pairs.append(((list(item[0]),), item[1]))
                else:
                    raise ValueError(f"Expected [input_list, output] pair, got {item!r}")
            return ProblemSpec(
                problem_id="pycore_cli_spec",
                tier=0,
                task_name="cli_spec",
                io_examples=tuple(pairs),
            )
        raise ValueError(f"Unsupported python_core spec payload: {parsed!r}")

    def generate_problem(
        self,
        rng: random.Random,
        tier: int = 1,
        randomize_io: bool = True,
    ) -> ProblemSpec:
        """Generate a single verified ProblemSpec using the procedural or curated generator."""
        seed = rng.getrandbits(32)
        if randomize_io:
            proc_gen = ProceduralCodeGenerator(seed=seed)
            for _ in range(5):
                candidates = proc_gen.generate(
                    count=1, max_attempts=200, randomize_io=True
                )
                if candidates:
                    prob = candidates[0]
                    return ProblemSpec(
                        problem_id=prob.problem_id,
                        tier=prob.tier,
                        task_name=prob.task_name,
                        io_examples=_extract_io_examples(prob.io_examples),
                        reference_code=prob.reference_code,
                        reference_actions=tuple(prob.reference_actions),
                    )

        curated = CodeProblemGenerator(seed=seed)
        prob = curated.generate_problem(tier=tier)
        io_examples = list(prob.io_examples)
        if randomize_io:
            num_pairs = rng.randint(2, max(2, min(6, len(io_examples))))
            rng.shuffle(io_examples)
            io_examples = io_examples[:num_pairs]
        return ProblemSpec(
            problem_id=prob.problem_id,
            tier=prob.tier,
            task_name=prob.task_name,
            io_examples=_extract_io_examples(io_examples),
            reference_code=prob.reference_code,
            reference_actions=tuple(prob.reference_actions),
        )


def load_cartridge() -> PythonCoreCartridge:
    """Factory entry point used by CartridgeRegistry."""
    return PythonCoreCartridge()
