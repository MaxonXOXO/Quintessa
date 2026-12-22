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
        ) -> tuple[tuple[Any, ...], Any]:
            if isinstance(pair, Mapping):
                if "input" not in pair or "output" not in pair:
                    raise ValueError("JSON object pairs require 'input' and 'output' keys")
                inp, out = pair["input"], pair["output"]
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
                        return (
                            tuple(_coerce_int_dict_keys(x) for x in inp),
                            _coerce_int_dict_keys(out),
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
            if isinstance(parsed, Mapping) and "io_examples" in parsed:
                raw_arg_types = tuple(parsed.get("arg_types") or ())
                expected_arity = len(raw_arg_types) if raw_arg_types else None
                raw_io = [_norm_pair(p, expected_arity=expected_arity) for p in parsed["io_examples"]]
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
