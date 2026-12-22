"""PythonAlgoCartridge implementing Quintessa's Cartridge SDK (strictly PyTorch-free)."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

from cartridges.base import (
    Cartridge,
    CartridgeManifest,
    EncodedTree,
    ProblemSpec,
    VerificationResult,
)
from cartridges.python_algo.generator import (
    AlgoProblemGenerator,
    AlgoProblemSpec,
    ProceduralAlgoGenerator,
)
from cartridges.python_algo.rules import AlgoRuleID
from cartridges.python_algo.state import AlgoSynthesisState
from cartridges.python_algo.tokenizer import encode_algo_state
from cartridges.python_algo.verifier import verify_algo_program

_MANIFEST_PATH = Path(__file__).resolve().parent / "manifest.json"

_CMP_FUNCS: dict[str, Any] = {
    ">": lambda a, b: a > b,
    "<": lambda a, b: a < b,
    ">=": lambda a, b: a >= b,
    "<=": lambda a, b: a <= b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
}


def compile_algo_contract_spec(spec: Mapping[str, Any]) -> AlgoProblemSpec:
    """Deterministically compile a declarative python_algo contract into verified I/O pairs."""
    kind = str(spec.get("kind", "")).strip().lower()
    cmp_sym = str(spec.get("cmp", ">")).strip()
    if kind in ("count_k", "filter_k") and cmp_sym not in _CMP_FUNCS:
        raise ValueError(f"Unsupported comparison operator {cmp_sym!r} for {kind}")
    cmp_fn = _CMP_FUNCS.get(cmp_sym, _CMP_FUNCS[">"])

    if kind == "is_sorted":
        inputs = ([1, 2, 3, 4], [1, 3, 2, 4], [5, 5, 6], [4, 3, 2, 1], [])
        io = tuple(((list(x),), all(x[i] <= x[i + 1] for i in range(len(x) - 1))) for x in inputs)
        return AlgoProblemSpec(problem_id="algo_sym_is_sorted", tier=1, task_name="is_sorted", io_examples=io, arg_types=("list[int]",), return_type="bool")

    if kind == "contains_duplicate":
        inputs = ([1, 2, 3, 1], [1, 2, 3, 4], [5, 5], [7, 8, 9], [])
        io = tuple(((list(x),), len(x) != len(set(x))) for x in inputs)
        return AlgoProblemSpec(problem_id="algo_sym_contains_dup", tier=1, task_name="contains_duplicate", io_examples=io, arg_types=("list[int]",), return_type="bool")

    if kind == "remove_duplicates":
        inputs = ([1, 2, 1, 3, 2], [4, 4, 4], [1, 2, 3], [], [3, 1, 3, 5])
        io = tuple(
            ((list(x),), list(dict.fromkeys(x)))
            for x in inputs
        )
        return AlgoProblemSpec(problem_id="algo_sym_remove_dup", tier=2, task_name="remove_duplicates", io_examples=io, arg_types=("list[int]",), return_type="list[int]")

    if kind == "count_frequencies":
        inputs = ([1, 2, 1, 3, 2, 1], [4, 4], [-1, 0, -1], [], [5])
        io_list: list[tuple[tuple[Any, ...], Any]] = []
        for x in inputs:
            counts: dict[int, int] = {}
            for v in x:
                counts[v] = counts.get(v, 0) + 1
            io_list.append(((list(x),), counts))
        return AlgoProblemSpec(problem_id="algo_sym_count_freq", tier=2, task_name="count_frequencies", io_examples=tuple(io_list), arg_types=("list[int]",), return_type="dict[int, int]")

    if kind == "prefix_sums":
        inputs = ([1, 2, 3, 4], [5, -2, 3], [0, 0, 1], [])
        io_list = []
        for x in inputs:
            acc = 0
            out = []
            for v in x:
                acc += v
                out.append(acc)
            io_list.append(((list(x),), out))
        return AlgoProblemSpec(problem_id="algo_sym_prefix_sums", tier=1, task_name="prefix_sums", io_examples=tuple(io_list), arg_types=("list[int]",), return_type="list[int]")

    if kind == "second_largest":
        inputs = ([3, 1, 5, 2], [10, 20, 4, 15], [1, 9, 3, 7], [-5, -1, -3, -2])
        io_list = []
        for x in inputs:
            mx = x[0]
            sec = x[1]
            if sec > mx:
                mx, sec = sec, mx
            for v in x[2:]:
                if v > mx:
                    sec = mx
                    mx = v
                elif v > sec:
                    sec = v
            io_list.append(((list(x),), sec))
        return AlgoProblemSpec(problem_id="algo_sym_second_largest", tier=2, task_name="second_largest", io_examples=tuple(io_list), arg_types=("list[int]",), return_type="int")

    if kind == "max_adjacent_diff":
        inputs = ([1, 5, 2, 9], [10, 10, 10], [-3, 4, 1, -2], [2, 8, 3])
        io_list = []
        for x in inputs:
            out = max(abs(x[i + 1] - x[i]) for i in range(len(x) - 1))
            io_list.append(((list(x),), out))
        return AlgoProblemSpec(problem_id="algo_sym_max_adj_diff", tier=3, task_name="max_adjacent_diff", io_examples=tuple(io_list), arg_types=("list[int]",), return_type="int")

    if kind == "find_index":
        multi = (([1, 4, 2, 7], 2), ([5, 6, 7], 9), ([3, 3, 1], 3), ([], 4))
        io_list = []
        for xs, target in multi:
            idx = xs.index(target) if target in xs else -1
            io_list.append(((list(xs), target), idx))
        return AlgoProblemSpec(problem_id="algo_sym_find_index", tier=1, task_name="find_index", io_examples=tuple(io_list), arg_types=("list[int]", "int"), return_type="int")

    if kind == "dot_product":
        multi2 = (([1, 2, 3], [4, 5, 6]), ([2, -1], [3, 4]), ([0, 5, 1], [7, 2, 9]), ([], []))
        io = tuple(((list(a), list(b)), sum(x * y for x, y in zip(a, b))) for a, b in multi2)
        return AlgoProblemSpec(problem_id="algo_sym_dot_product", tier=1, task_name="dot_product", io_examples=io, arg_types=("list[int]", "list[int]"), return_type="int")

    if kind == "merge_alternating":
        multi2 = (([1, 3, 5], [2, 4, 6]), ([10, 20], [1, 2]), ([7], [8]), ([], []))
        io_list = []
        for a, b in multi2:
            out = []
            for i in range(min(len(a), len(b))):
                out.append(a[i])
                out.append(b[i])
            io_list.append(((list(a), list(b)), out))
        return AlgoProblemSpec(problem_id="algo_sym_merge_alt", tier=2, task_name="merge_alternating", io_examples=tuple(io_list), arg_types=("list[int]", "list[int]"), return_type="list[int]")

    if kind == "list_intersection":
        multi2 = (([1, 2, 3, 4], [3, 4, 5]), ([1, 2], [3, 4]), ([2, 2, 3], [2, 5]), ([], [1, 2]))
        io_list = []
        for a, b in multi2:
            out = []
            for v in a:
                if v in b and v not in out:
                    out.append(v)
            io_list.append(((list(a), list(b)), out))
        return AlgoProblemSpec(problem_id="algo_sym_intersection", tier=3, task_name="list_intersection", io_examples=tuple(io_list), arg_types=("list[int]", "list[int]"), return_type="list[int]")

    if kind == "two_sum":
        multi = (([2, 7, 11, 15], 9), ([3, 2, 4], 6), ([1, 2, 3], 10), ([3, 3], 6), ([], 5))
        io_list = []
        for xs, target in multi:
            ans: list[int] = []
            for i in range(len(xs)):
                for j in range(i + 1, len(xs)):
                    if xs[i] + xs[j] == target:
                        ans = [i, j]
                        break
                if ans:
                    break
            io_list.append(((list(xs), target), ans))
        return AlgoProblemSpec(problem_id="algo_sym_two_sum", tier=3, task_name="two_sum", io_examples=tuple(io_list), arg_types=("list[int]", "int"), return_type="list[int]")

    if kind == "has_pair_with_sum":
        multi = (([2, 7, 11], 9), ([1, 2, 3], 10), ([3, 3], 6), ([4, 5], 12), ([], 1))
        io_list = []
        for xs, target in multi:
            found = any(xs[i] + xs[j] == target for i in range(len(xs)) for j in range(i + 1, len(xs)))
            io_list.append(((list(xs), target), found))
        return AlgoProblemSpec(problem_id="algo_sym_has_pair", tier=3, task_name="has_pair_with_sum", io_examples=tuple(io_list), arg_types=("list[int]", "int"), return_type="bool")

    if kind == "count_k":
        multi = (([1, 5, 2, 8, 3], 3), ([-2, 0, 4, 4], 0), ([1, 1, 2], 1), ([], 5))
        io = tuple(((list(xs), k), sum(1 for v in xs if cmp_fn(v, k))) for xs, k in multi)
        return AlgoProblemSpec(problem_id="algo_sym_count_k", tier=2, task_name="count_k", io_examples=io, arg_types=("list[int]", "int"), return_type="int")

    if kind == "filter_k":
        multi = (([1, 5, 2, 8, 3], 3), ([-2, 0, 4, 4], 0), ([1, 1, 2], 1), ([], 5))
        io = tuple(((list(xs), k), [v for v in xs if cmp_fn(v, k)]) for xs, k in multi)
        return AlgoProblemSpec(problem_id="algo_sym_filter_k", tier=3, task_name="filter_k", io_examples=io, arg_types=("list[int]", "int"), return_type="list[int]")

    raise ValueError(f"Unsupported python_algo contract kind: {kind!r}")


def _infer_type_str(val: Any) -> str:
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, Mapping):
        return "dict[int, int]"
    if isinstance(val, (list, tuple)):
        return "list[int]"
    return "int"


def _is_int_string(key: Any) -> bool:
    if isinstance(key, int) and not isinstance(key, bool):
        return True
    if isinstance(key, str):
        s = key.strip()
        if s.startswith(("-", "+")):
            return len(s) > 1 and s[1:].isdigit()
        return s.isdigit()
    return False


def _coerce_int_dict_keys(val: Any, force: bool = False) -> Any:
    """Coerce JSON string dict keys like '1' or '-2' into int keys when appropriate."""
    if isinstance(val, list):
        return [_coerce_int_dict_keys(item, force=force) for item in val]
    if isinstance(val, tuple):
        return tuple(_coerce_int_dict_keys(item, force=force) for item in val)
    if isinstance(val, Mapping):
        if not val:
            return dict(val)
        if force or all(_is_int_string(k) for k in val.keys()):
            coerced: dict[Any, Any] = {}
            for k, v in val.items():
                try:
                    coerced[int(k)] = v
                except (ValueError, TypeError):
                    coerced[k] = v
            return coerced
        return dict(val)
    return val


def _extract_spec_fields(
    spec: Any,
) -> tuple[
    tuple[tuple[Any, ...], Any],
    tuple[str, ...],
    str,
    tuple[int, ...],
]:
    if hasattr(spec, "io_examples"):
        raw_io = spec.io_examples
    else:
        raw_io = spec

    io_examples = tuple(
        (
            tuple(inp) if isinstance(inp, (list, tuple)) else (inp,),
            out,
        )
        for inp, out in raw_io
    )

    if hasattr(spec, "arg_types") and spec.arg_types:
        arg_types = tuple(spec.arg_types)
    elif io_examples:
        arg_types = tuple(_infer_type_str(a) for a in io_examples[0][0])
    else:
        arg_types = ("list[int]",)

    if hasattr(spec, "return_type") and spec.return_type:
        return_type = str(spec.return_type)
    elif io_examples:
        return_type = _infer_type_str(io_examples[0][1])
    else:
        return_type = "int"

    constants = tuple(int(c) for c in getattr(spec, "constants", ()))
    return io_examples, arg_types, return_type, constants  # type: ignore[return-value]


class PythonAlgoCartridge(Cartridge):
    """Cartridge adapter for multi-arg algorithmic Python AST synthesis."""

    def __init__(
        self,
        manifest: CartridgeManifest | None = None,
        max_steps: int = 36,
        max_depth: int = 16,
        max_exec_steps: int = 10000,
    ) -> None:
        self._manifest = (
            manifest if manifest is not None else CartridgeManifest.from_json(_MANIFEST_PATH)
        )
        self.max_steps = int(max_steps)
        self._max_steps = int(max_steps)
        self._max_depth = int(max_depth)
        self._max_exec_steps = int(max_exec_steps)

    @property
    def manifest(self) -> CartridgeManifest:
        return self._manifest

    def initial_state(self, spec: Any) -> AlgoSynthesisState:
        io_examples, arg_types, return_type, constants = _extract_spec_fields(spec)
        return AlgoSynthesisState.from_io(
            io_examples=io_examples,
            arg_types=arg_types,
            return_type=return_type,
            constants=constants,
            max_steps=self._max_steps,
            max_depth=self._max_depth,
            max_exec_steps=self._max_exec_steps,
            max_seq_len=self._manifest.max_seq_len,
        )

    def legal_actions(
        self, state: AlgoSynthesisState
    ) -> list[tuple[tuple[int, ...], AlgoRuleID]]:
        return state.get_legal_actions()

    def step(
        self,
        state: AlgoSynthesisState,
        action: tuple[Any, int],
    ) -> AlgoSynthesisState:
        return state.apply_action(action)

    def is_terminal(self, state: AlgoSynthesisState) -> bool:
        return state.is_terminal

    def verify(self, state: AlgoSynthesisState, spec: Any) -> VerificationResult:
        io_examples, _at, _rt, constants = _extract_spec_fields(spec)
        return verify_algo_program(
            state.tree,
            io_examples,
            constants=constants,
            max_exec_steps=state.max_exec_steps,
        )

    def encode(self, state: AlgoSynthesisState) -> EncodedTree:
        return encode_algo_state(
            io_examples=state.io_examples,
            partial_ast=state.tree,
            arg_types=state.arg_types,
            return_type=state.return_type,
            constants=state.constants,
            max_seq_len=self._manifest.max_seq_len,
        )

    def render(self, state: AlgoSynthesisState) -> str:
        return state.unparse()

    def generate_problem(
        self,
        rng: random.Random,
        tier: int = 1,
        randomize_io: bool = True,
    ) -> AlgoProblemSpec:
        seed = rng.getrandbits(32)
        if rng.random() < 0.6:
            gen = AlgoProblemGenerator(seed=seed, randomize_io=randomize_io)
            return gen.generate_problem(tier=tier, rng=rng)
        proc = ProceduralAlgoGenerator(seed=seed, randomize_io=randomize_io)
        candidates = proc.generate(count=1, max_attempts=250)
        if candidates:
            return candidates[0]
        return AlgoProblemGenerator(seed=seed, randomize_io=randomize_io).generate_problem(
            tier=tier, rng=rng
        )

    def parse_spec(self, raw_text: str) -> ProblemSpec:
        """Parse JSON multi-arg or single-arg I/O specs into an AlgoProblemSpec."""
        text = raw_text.strip()
        if not text:
            raise ValueError("No python_algo specification provided")

        def _norm_pair(
            pair: Any,
            expected_arity: int | None = None,
            expected_return_type: str | None = None,
        ) -> tuple[tuple[Any, ...], Any]:
            if isinstance(pair, Mapping):
                in_key = "inputs" if "inputs" in pair else ("input" if "input" in pair else None)
                if in_key is None or "output" not in pair:
                    raise ValueError("JSON object pairs require 'inputs'/'input' and 'output' keys")
                inp, out = pair[in_key], pair["output"]
                if (
                    expected_arity is not None
                    and expected_arity >= 2
                    and isinstance(inp, (list, tuple))
                    and len(inp) == expected_arity
                ):
                    return (
                        tuple(_coerce_int_dict_keys(x) for x in inp),
                        _coerce_int_dict_keys(out),
                    )
                if isinstance(inp, list) and inp and isinstance(inp[0], (list, dict)):
                    return tuple(_coerce_int_dict_keys(x) for x in inp), _coerce_int_dict_keys(out)
                return (_coerce_int_dict_keys(inp),), _coerce_int_dict_keys(out)
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                # Normalize flat multi-arg tuple: [arg0, arg1, ..., expected_output]
                if expected_arity is not None and len(pair) == expected_arity + 1 and expected_arity >= 2:
                    return (
                        tuple(_coerce_int_dict_keys(x) for x in pair[:-1]),
                        _coerce_int_dict_keys(pair[-1]),
                    )
                if len(pair) == 2:
                    inp, out = pair
                    if (
                        expected_arity is not None
                        and expected_arity >= 2
                        and isinstance(inp, (list, tuple))
                        and len(inp) == expected_arity
                    ):
                        # Guard against [nums, target] missing its expected output
                        ret_norm = (expected_return_type or "").replace(" ", "").lower()
                        if ret_norm.startswith("list") and not isinstance(out, (list, tuple)):
                            raise ValueError(
                                f"Multi-arg pair {pair!r} appears to be missing its expected output "
                                f"(expected return_type={expected_return_type!r}). "
                                'Use {"inputs": [arg0, arg1], "output": expected}.'
                            )
                        return (
                            tuple(_coerce_int_dict_keys(x) for x in inp),
                            _coerce_int_dict_keys(out),
                        )
                    if expected_arity is not None and expected_arity >= 2:
                        raise ValueError(
                            f"Multi-arg pair {pair!r} is missing its expected output for arity={expected_arity}. "
                            'Use {"inputs": [arg0, arg1], "output": expected}.'
                        )
                    return (_coerce_int_dict_keys(inp),), _coerce_int_dict_keys(out)
                return (
                    tuple(_coerce_int_dict_keys(x) for x in pair[:-1]),
                    _coerce_int_dict_keys(pair[-1]),
                )
            raise ValueError(f"Expected [input..., output] pair, got {pair!r}")

        if ";" in text:
            pairs = [_norm_pair(json.loads(s.strip())) for s in text.split(";") if s.strip()]
        else:
            parsed = json.loads(text)
            if isinstance(parsed, Mapping) and "spec" in parsed and isinstance(parsed["spec"], Mapping):
                return compile_algo_contract_spec(parsed["spec"])
            if isinstance(parsed, Mapping) and "kind" in parsed:
                return compile_algo_contract_spec(parsed)
            if isinstance(parsed, Mapping) and "io_examples" in parsed:
                raw_arg_types = tuple(parsed.get("arg_types") or ())
                expected_arity = len(raw_arg_types) if raw_arg_types else None
                expected_ret = str(parsed["return_type"]) if parsed.get("return_type") else None
                raw_io = [
                    _norm_pair(p, expected_arity=expected_arity, expected_return_type=expected_ret)
                    for p in parsed["io_examples"]
                ]
                arg_types = raw_arg_types or tuple(_infer_type_str(a) for a in raw_io[0][0])
                return_type = str(parsed.get("return_type") or _infer_type_str(raw_io[0][1]))
                constants = tuple(int(c) for c in parsed.get("constants", ()))
                is_dict_ret = return_type.replace(" ", "").lower().startswith("dict")
                coerced_io = tuple(
                    (
                        tuple(_coerce_int_dict_keys(a) for a in inp),
                        _coerce_int_dict_keys(out, force=is_dict_ret),
                    )
                    for inp, out in raw_io
                )
                return AlgoProblemSpec(
                    problem_id="algo_cli_spec",
                    tier=0,
                    task_name="cli_spec",
                    io_examples=coerced_io,
                    arg_types=arg_types,
                    return_type=return_type,
                    constants=constants,
                )
            if isinstance(parsed, list) and parsed and isinstance(parsed[0], (list, Mapping)):
                pairs = [_norm_pair(p) for p in parsed]
            else:
                pairs = [_norm_pair(parsed)]

        arg_types = tuple(_infer_type_str(a) for a in pairs[0][0])
        return_type = _infer_type_str(pairs[0][1])
        return AlgoProblemSpec(
            problem_id="algo_cli_spec",
            tier=0,
            task_name="cli_spec",
            io_examples=tuple(pairs),
            arg_types=arg_types,
            return_type=return_type,
            constants=(),
        )


def load_cartridge() -> PythonAlgoCartridge:
    """Factory entry point used by CartridgeRegistry."""
    return PythonAlgoCartridge()
