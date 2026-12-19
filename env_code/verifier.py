"""In-process safe AST execution and I/O verification for Quintessa v3.

Zero PyTorch imports allowed in env_code/.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass
import math
import sys
from typing import Any, Sequence

from env_code.tokenizer import has_holes

_BANNED_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "open",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "breakpoint",
        "input",
        "exit",
        "quit",
    }
)

_SAFE_BUILTINS: dict[str, Any] = {
    "len": len,
    "range": range,
    "min": min,
    "max": max,
    "abs": abs,
    "sum": sum,
    "int": int,
    "list": list,
    "bool": bool,
}


class _StepLimitExceeded(Exception):
    """Internal exception raised when trace step budget is exceeded."""


@dataclass(frozen=True)
class CodeVerifyResult:
    """Result of compiling and evaluating a candidate Python AST against I/O examples."""

    is_solved: bool
    pass_ratio: float
    passed: int
    total: int
    code: str
    error: str | None = None
    soft_score: float = 0.0


def _validate_ast_safety(tree: ast.AST) -> str | None:
    """Reject unsafe AST constructs (imports, dunders, eval/exec/open, non-append attrs)."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return f"Disallowed import statement: {type(node).__name__}"
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr.endswith("__"):
                return f"Disallowed dunder attribute: {node.attr!r}"
            if node.attr != "append":
                return f"Disallowed attribute access: {node.attr!r}"
        if isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id.endswith("__"):
                return f"Disallowed dunder name: {node.id!r}"
            if node.id in _BANNED_NAMES:
                return f"Disallowed builtin/name: {node.id!r}"
        if isinstance(node, ast.FunctionDef):
            if node.name.startswith("__") or node.name.endswith("__"):
                return f"Disallowed dunder function name: {node.name!r}"
    return None


def _results_equal(actual: Any, expected: Any) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        return (
            type(actual) is type(expected)
            and len(actual) == len(expected)
            and all(_results_equal(a, b) for a, b in zip(actual, expected))
        )
    return actual == expected


def _compile_safe_solve(tree: ast.AST) -> tuple[Any | None, str, str | None]:
    """Validate, compile, and return (solve_fn, code_str, error_msg)."""
    try:
        code_str = ast.unparse(tree)
    except Exception as exc:
        return None, "", f"Failed to unparse AST: {exc}"

    if has_holes(tree):
        return None, code_str, "Program contains unfilled AST holes"

    safety_err = _validate_ast_safety(tree)
    if safety_err is not None:
        return None, code_str, safety_err

    try:
        repaired = ast.fix_missing_locations(copy.deepcopy(tree))
        compiled = compile(repaired, "<quintessa_synth>", "exec")
        namespace: dict[str, Any] = {"__builtins__": dict(_SAFE_BUILTINS)}
        exec(compiled, namespace, namespace)
    except Exception as exc:
        return None, code_str, f"Compilation/exec failed: {exc}"

    solve_fn = namespace.get("solve")
    if not callable(solve_fn):
        return None, code_str, "Compiled module does not define callable solve()"

    return solve_fn, code_str, None


def _run_solve_step_limited(
    solve_fn: Any,
    raw_inputs: Sequence[Any],
    max_exec_steps: int,
) -> Any:
    args = tuple(copy.deepcopy(x) for x in raw_inputs)
    steps = 0

    def _tracer(_frame: Any, event: str, _arg: Any) -> Any:
        nonlocal steps
        if event in ("line", "call"):
            steps += 1
            if steps > max_exec_steps:
                raise _StepLimitExceeded(
                    f"Execution exceeded max_exec_steps={max_exec_steps}"
                )
        return _tracer

    old_trace = sys.gettrace()
    try:
        sys.settrace(_tracer)
        return solve_fn(*args)
    finally:
        sys.settrace(old_trace)


def evaluate_program(
    tree: ast.AST,
    inputs_list: Sequence[Sequence[Any]],
    max_exec_steps: int = 5000,
) -> tuple[list[Any] | None, str, str | None]:
    """Execute a complete AST safely on inputs_list, returning (outputs, code, error)."""
    solve_fn, code_str, err = _compile_safe_solve(tree)
    if err is not None or solve_fn is None:
        return None, code_str, err

    outputs: list[Any] = []
    for raw_inputs in inputs_list:
        try:
            outputs.append(
                _run_solve_step_limited(solve_fn, raw_inputs, max_exec_steps)
            )
        except Exception as exc:
            return None, code_str, f"{type(exc).__name__}: {exc}"
    return outputs, code_str, None


def _is_numeric_non_bool(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def compute_example_soft_score(actual: Any, expected: Any) -> float:
    """Compute continuous partial-credit score in [0.0, 1.0] for one I/O example."""
    if _results_equal(actual, expected):
        return 1.0

    # List outputs: length credit (<= 0.15) + element match/closeness credit (<= 0.70)
    if isinstance(actual, list) and isinstance(expected, list):
        len_a, len_e = len(actual), len(expected)
        if len_a == len_e:
            len_credit = 0.15
        else:
            len_credit = 0.15 * min(len_a, len_e) / max(1, max(len_a, len_e))

        aligned = min(len_a, len_e)
        denom = max(1, max(len_a, len_e))
        if aligned == 0:
            elem_credit = 0.0
        else:
            elem_sum = 0.0
            for a_i, e_i in zip(actual[:aligned], expected[:aligned]):
                if _results_equal(a_i, e_i):
                    elem_sum += 1.0
                elif _is_numeric_non_bool(a_i) and _is_numeric_non_bool(e_i):
                    elem_sum += 0.5 / (1.0 + abs(float(a_i) - float(e_i)))
            elem_credit = 0.70 * (elem_sum / denom)

        return min(0.85, len_credit + elem_credit)

    # Scalar numeric outputs (excluding bool mismatches)
    if _is_numeric_non_bool(actual) and _is_numeric_non_bool(expected):
        diff = abs(float(actual) - float(expected))
        scale = max(1.0, abs(float(expected)))
        score = 0.10 + 0.70 / (1.0 + diff / scale)
        return min(0.80, score)

    return 0.0


def verify_program(
    tree: ast.AST,
    io_examples: Sequence[tuple[Sequence[Any], Any]],
    max_exec_steps: int = 5000,
) -> CodeVerifyResult:
    """Safely compile and verify an AST program against I/O examples in-process."""
    total = len(io_examples)
    solve_fn, code_str, err = _compile_safe_solve(tree)
    if err is not None or solve_fn is None:
        return CodeVerifyResult(
            is_solved=False,
            pass_ratio=0.0,
            passed=0,
            total=total,
            code=code_str,
            error=err,
        )

    if total == 0:
        return CodeVerifyResult(
            is_solved=False,
            pass_ratio=0.0,
            passed=0,
            total=0,
            code=code_str,
            error="No I/O examples provided",
        )

    passed = 0
    soft_score_sum = 0.0
    first_error: str | None = None

    for raw_inputs, expected in io_examples:
        try:
            actual = _run_solve_step_limited(solve_fn, raw_inputs, max_exec_steps)
            if _results_equal(actual, expected):
                passed += 1
                soft_score_sum += 1.0
            else:
                soft_score_sum += compute_example_soft_score(actual, expected)
        except Exception as exc:
            if first_error is None:
                first_error = f"{type(exc).__name__}: {exc}"

    pass_ratio = passed / total
    soft_score = soft_score_sum / total
    is_solved = passed == total
    return CodeVerifyResult(
        is_solved=is_solved,
        pass_ratio=pass_ratio,
        passed=passed,
        total=total,
        code=code_str,
        error=first_error if not is_solved else None,
        soft_score=soft_score,
    )
