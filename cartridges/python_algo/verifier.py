"""Sandboxed in-process verifier for multi-arg algorithmic Python ASTs.

Zero PyTorch imports allowed in cartridges/.
"""

from __future__ import annotations

import ast
import copy
import math
import sys
from typing import Any, Mapping, Sequence

from cartridges.base import VerificationResult
from cartridges.python_algo.tokenizer import (
    CONST_0_NAME,
    CONST_1_NAME,
    has_holes,
)

_ALLOWED_ATTRS: frozenset[str] = frozenset({"append", "get"})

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
    "dict": dict,
    "list": list,
    "int": int,
    "bool": bool,
}


class _StepLimitExceeded(Exception):
    """Internal exception raised when trace step budget is exceeded."""


def _validate_ast_safety(tree: ast.AST) -> str | None:
    """Reject unsafe AST constructs (imports, dunders, banned builtins, non-allowlisted attrs)."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return f"Disallowed import statement: {type(node).__name__}"
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr.endswith("__"):
                return f"Disallowed dunder attribute: {node.attr!r}"
            if node.attr not in _ALLOWED_ATTRS:
                return f"Disallowed attribute access: {node.attr!r}"
        if isinstance(node, ast.Name):
            if node.id in (CONST_0_NAME, CONST_1_NAME):
                continue
            if node.id.startswith("__") or node.id.endswith("__"):
                return f"Disallowed dunder name: {node.id!r}"
            if node.id in _BANNED_NAMES:
                return f"Disallowed builtin/name: {node.id!r}"
        if isinstance(node, ast.FunctionDef):
            if node.name.startswith("__") or node.name.endswith("__"):
                return f"Disallowed dunder function name: {node.name!r}"
    return None


def strict_results_equal(actual: Any, expected: Any) -> bool:
    """Strict equality where bool and int NEVER compare equal (`1 != True`)."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        return (
            type(actual) is type(expected)
            and len(actual) == len(expected)
            and all(strict_results_equal(a, b) for a, b in zip(actual, expected))
        )
    if isinstance(actual, Mapping) and isinstance(expected, Mapping):
        if len(actual) != len(expected):
            return False
        for k, ev in expected.items():
            if k not in actual:
                return False
            if not strict_results_equal(actual[k], ev):
                return False
        return True
    return type(actual) is type(expected) and actual == expected


def _substitute_constants(tree: ast.AST, constants: Sequence[int]) -> ast.AST:
    cloned = copy.deepcopy(tree)
    if not constants:
        return cloned

    class _ConstSub(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id == CONST_0_NAME and len(constants) >= 1:
                return ast.copy_location(ast.Constant(value=int(constants[0])), node)
            if node.id == CONST_1_NAME and len(constants) >= 2:
                return ast.copy_location(ast.Constant(value=int(constants[1])), node)
            return node

    return ast.fix_missing_locations(_ConstSub().visit(cloned))


def _compile_safe_solve(
    tree: ast.AST,
    constants: Sequence[int] = (),
) -> tuple[Any | None, str, str | None]:
    try:
        resolved = _substitute_constants(tree, constants)
        code_str = ast.unparse(resolved)
    except Exception as exc:
        return None, "", f"Failed to unparse AST: {exc}"

    if has_holes(resolved):
        return None, code_str, "Program contains unfilled AST holes"

    safety_err = _validate_ast_safety(resolved)
    if safety_err is not None:
        return None, code_str, safety_err

    try:
        repaired = ast.fix_missing_locations(resolved)
        compiled = compile(repaired, "<quintessa_algo>", "exec")
        namespace: dict[str, Any] = {"__builtins__": dict(_SAFE_BUILTINS)}
        exec(compiled, namespace, namespace)
    except Exception as exc:
        return None, code_str, f"Compilation/exec failed: {exc}"

    solve_fn = namespace.get("solve")
    if not callable(solve_fn):
        return None, code_str, "Compiled module does not define callable solve()"
    return solve_fn, code_str, None


def _run_step_limited(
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


def evaluate_algo_program(
    tree: ast.AST,
    inputs_list: Sequence[Sequence[Any]],
    constants: Sequence[int] = (),
    max_exec_steps: int = 10000,
) -> tuple[list[Any] | None, str, str | None]:
    """Execute a complete algorithmic AST on a list of multi-arg input tuples."""
    solve_fn, code_str, err = _compile_safe_solve(tree, constants=constants)
    if err is not None or solve_fn is None:
        return None, code_str, err

    outputs: list[Any] = []
    for raw_inputs in inputs_list:
        try:
            outputs.append(_run_step_limited(solve_fn, raw_inputs, max_exec_steps))
        except Exception as exc:
            return None, code_str, f"{type(exc).__name__}: {exc}"
    return outputs, code_str, None


def _is_numeric_non_bool(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


def _example_soft_score(actual: Any, expected: Any) -> float:
    if strict_results_equal(actual, expected):
        return 1.0
    if isinstance(actual, bool) or isinstance(expected, bool):
        return 0.0
    if isinstance(actual, list) and isinstance(expected, list):
        len_a, len_e = len(actual), len(expected)
        denom = max(1, max(len_a, len_e))
        len_credit = 0.15 * (1.0 if len_a == len_e else min(len_a, len_e) / denom)
        elem_sum = 0.0
        for a_i, e_i in zip(actual, expected):
            if strict_results_equal(a_i, e_i):
                elem_sum += 1.0
            elif _is_numeric_non_bool(a_i) and _is_numeric_non_bool(e_i):
                elem_sum += 0.5 / (1.0 + abs(float(a_i) - float(e_i)))
        return min(0.85, len_credit + 0.70 * (elem_sum / denom))
    if isinstance(actual, Mapping) and isinstance(expected, Mapping):
        all_keys = set(actual.keys()) | set(expected.keys())
        if not all_keys:
            return 1.0
        matches = sum(
            1.0
            for k in all_keys
            if k in actual and k in expected and strict_results_equal(actual[k], expected[k])
        )
        return min(0.85, 0.85 * (matches / len(all_keys)))
    if _is_numeric_non_bool(actual) and _is_numeric_non_bool(expected):
        diff = abs(float(actual) - float(expected))
        scale = max(1.0, abs(float(expected)))
        return min(0.80, 0.10 + 0.70 / (1.0 + diff / scale))
    return 0.0


def verify_algo_program(
    tree: ast.AST,
    io_examples: Sequence[tuple[Sequence[Any], Any]],
    constants: Sequence[int] = (),
    max_exec_steps: int = 10000,
) -> VerificationResult:
    """Safely compile and verify an algorithmic Python AST against multi-arg I/O examples."""
    total = len(io_examples)
    solve_fn, code_str, err = _compile_safe_solve(tree, constants=constants)
    if err is not None or solve_fn is None:
        return VerificationResult(
            solved=False,
            pass_ratio=0.0,
            soft_score=0.0,
            passed=0,
            total=total,
            output=code_str,
            error=err,
        )

    if total == 0:
        return VerificationResult(
            solved=False,
            pass_ratio=0.0,
            soft_score=0.0,
            passed=0,
            total=0,
            output=code_str,
            error="No I/O examples provided",
        )

    passed = 0
    soft_sum = 0.0
    first_error: str | None = None

    for raw_inputs, expected in io_examples:
        try:
            actual = _run_step_limited(solve_fn, raw_inputs, max_exec_steps)
            if strict_results_equal(actual, expected):
                passed += 1
                soft_sum += 1.0
            else:
                soft_sum += _example_soft_score(actual, expected)
        except Exception as exc:
            if first_error is None:
                first_error = f"{type(exc).__name__}: {exc}"

    pass_ratio = passed / total
    solved = passed == total
    soft_score = 1.0 if solved else min(0.85, soft_sum / total)
    return VerificationResult(
        solved=solved,
        pass_ratio=pass_ratio,
        soft_score=soft_score,
        passed=passed,
        total=total,
        output=code_str,
        error=first_error if not solved else None,
    )
