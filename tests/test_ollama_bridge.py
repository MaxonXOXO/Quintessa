"""Unit tests for scripts/ollama_bridge.py (mocked Ollama HTTP + 3-pass bridge)."""

from __future__ import annotations

import io
import json
from unittest.mock import patch

import pytest

from scripts.ollama_bridge import (
    OllamaBridge,
    build_extraction_system_prompt,
    extract_json_object,
    ollama_chat,
    parse_args,
    parse_extracted_spec,
    run_chat_repl,
)
from scripts.solve_local import SolveReport


class _FakeSolver:
    def __init__(self) -> None:
        self.active = "python_core"
        self.swaps: list[str] = []
        self.solves: list[tuple[str, str]] = []

    def swap_cartridge(self, name: str, adapter_path=None) -> tuple[str, float]:
        self.active = name
        self.swaps.append(name)
        return name, 1.25

    def solve(self, raw_io: str) -> SolveReport:
        self.solves.append((self.active, raw_io))
        if self.active == "intel_8080":
            return SolveReport(True, "ADD B\nHLT\n; 11 T-states", 2, 2, 18, 42.0)
        if self.active == "atmega328p":
            return SolveReport(
                True,
                "#include <avr/io.h>\n\nvoid avr_init(void) {\n    DDRB |= (1 << PB5);\n    PORTB |= (1 << PB5);\n}",
                2,
                2,
                3,
                55.0,
            )
        if self.active == "python_algo":
            if "dict" in raw_io:
                return SolveReport(
                    True,
                    "def solve(VAR_0):\n    VAR_3 = {}\n    for VAR_5 in VAR_0:\n        VAR_3[VAR_5] = VAR_3.get(VAR_5, 0) + 1\n    return VAR_3",
                    2,
                    2,
                    6,
                    18.0,
                )
            return SolveReport(
                True,
                "def solve(VAR_0, VAR_1):\n    for VAR_5 in range(len(VAR_0)):\n        for VAR_6 in range(VAR_5 + 1, len(VAR_0)):\n            if VAR_0[VAR_5] + VAR_0[VAR_6] == VAR_1:\n                return [VAR_5, VAR_6]\n    return []",
                2,
                2,
                13,
                45.0,
            )
        return SolveReport(
            True,
            "def solve(VAR_0):\n    results = []\n    for item in VAR_0:\n        if item % 2 == 0:\n            results.append(item)\n    return results",
            3,
            3,
            54,
            120.0,
        )


def test_extract_json_object_variants() -> None:
    raw = '{"cartridge": "python_core", "io_spec": [[[1], 1]]}'
    assert extract_json_object(raw)["cartridge"] == "python_core"

    fenced = 'Sure! Here is the spec:\n```json\n{"cartridge": "intel_8080", "io_spec": [[{"A": 1}, {"A": 2}]]}\n```\nDone.'
    assert extract_json_object(fenced)["cartridge"] == "intel_8080"

    with_prose = 'Output: {"cartridge": "none", "reason": "SQL not supported"} thanks.'
    assert extract_json_object(with_prose)["cartridge"] == "none"

    with pytest.raises(ValueError):
        extract_json_object("no json here at all")


def test_ollama_chat_uses_stdlib_urllib() -> None:
    captured: dict = {}

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return json.dumps({"message": {"role": "assistant", "content": "ok"}}).encode("utf-8")

    def _fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResp()

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        reply = ollama_chat(
            [{"role": "user", "content": "hi"}],
            model="gemma4:e4b",
            ollama_url="http://localhost:11434",
        )

    assert reply == "ok"
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["body"]["model"] == "gemma4:e4b"
    assert captured["body"]["stream"] is False


def test_extraction_prompt_contains_hygiene_rules_and_cartridges() -> None:
    prompt = build_extraction_system_prompt(["python_core", "intel_8080"])
    assert "python_core" in prompt
    assert "intel_8080" in prompt
    assert "[[], []]" in prompt
    assert "0..255" in prompt
    assert '"cartridge": "none"' in prompt


def test_bridge_auto_hot_swap_python_and_intel_8080() -> None:
    solver = _FakeSolver()
    outputs: list[str] = []
    responses = iter(
        [
            # Pass 1 for Python
            json.dumps(
                {
                    "cartridge": "python_core",
                    "io_spec": [[[1, 2, 3, 4], [2, 4]], [[-1, 3], []], [[], []]],
                    "fn_name": "filter_even",
                    "arg_name": "numbers",
                }
            ),
            # Pass 3 for Python
            "Verified filter_even returns all even integers.",
            # Pass 1 for 8080
            json.dumps(
                {
                    "cartridge": "intel_8080",
                    "io_spec": [[{"A": 5, "B": 3}, {"A": 8}], [{"A": 10, "B": 2}, {"A": 12}]],
                }
            ),
            # Pass 3 for 8080
            "Verified ADD B; HLT adds A and B in 11 T-states.",
        ]
    )

    bridge = OllamaBridge(
        solver=solver,  # type: ignore[arg-type]
        chat_fn=lambda _msgs: next(responses),
        output_fn=outputs.append,
    )

    res_py = bridge.run_prompt("Write a function to filter even numbers from a list.")
    assert res_py.report is not None and res_py.report.solved is True
    assert "def filter_even(numbers):" in (res_py.report.code or "")
    assert res_py.swap_ms == pytest.approx(1.25)

    res_8080 = bridge.run_prompt("Write Intel 8080 assembly to add B into A.")
    assert res_8080.report is not None and res_8080.report.solved is True
    assert "ADD B" in (res_8080.report.code or "")
    assert solver.swaps == ["python_core", "intel_8080"]
    assert "11 T-states" in res_8080.narration


def test_bridge_out_of_scope_rejection() -> None:
    solver = _FakeSolver()
    bridge = OllamaBridge(
        solver=solver,  # type: ignore[arg-type]
        chat_fn=lambda _msgs: '{"cartridge": "none", "reason": "SQL is not supported"}',
        output_fn=lambda _s: None,
    )
    res = bridge.run_prompt("Write a SQL query joining users and orders.")
    assert res.rejected is True
    assert res.report is None
    assert solver.swaps == []
    assert "SQL" in res.narration


def test_bridge_recovers_from_malformed_json() -> None:
    solver = _FakeSolver()
    calls = {"n": 0}

    def _flaky_chat(_msgs):
        calls["n"] += 1
        if calls["n"] == 1:
            return "{not valid json at all"
        if calls["n"] == 2:
            return '```json\n{"cartridge": "intel_8080", "io_spec": [[{"A": 2, "B": 3}, {"A": 5}]]}\n```'
        return "Recovered and verified ADD B; HLT."

    bridge = OllamaBridge(
        solver=solver,  # type: ignore[arg-type]
        chat_fn=_flaky_chat,
        output_fn=lambda _s: None,
    )
    res = bridge.run_prompt("Add B to A in 8080")
    assert res.report is not None and res.report.solved is True
    assert calls["n"] == 3


def test_bridge_cli_defaults_and_repl_commands() -> None:
    args = parse_args([])
    assert args.model == "gemma4:e4b"
    assert args.ollama_url == "http://localhost:11434"
    assert args.amp_dtype == "bf16"
    assert args.simulations == 128
    assert args.show_spec is True

    outputs: list[str] = []
    inputs = iter([":help", ":cartridges", ":quit"])
    bridge = OllamaBridge(
        solver=_FakeSolver(),  # type: ignore[arg-type]
        chat_fn=lambda _m: "",
        output_fn=outputs.append,
    )
    run_chat_repl(bridge, input_fn=lambda _p: next(inputs), output_fn=outputs.append)
    joined = "\n".join(outputs)
    assert "python_core" in joined
    assert "intel_8080" in joined


def test_bridge_arg_name_fallback_defaults_to_nums() -> None:
    solver = _FakeSolver()
    responses = iter(
        [
            json.dumps(
                {
                    "cartridge": "python_core",
                    "io_spec": [[[1, 2, 3, 4], [2, 4]], [[], []]],
                    "fn_name": "filter_even_numbers",
                    "arg_name": None,
                }
            ),
            "Verified filter_even_numbers.",
        ]
    )
    bridge = OllamaBridge(
        solver=solver,  # type: ignore[arg-type]
        chat_fn=lambda _msgs: next(responses),
        output_fn=lambda _s: None,
    )
    res = bridge.run_prompt("Filter even numbers")
    assert res.report is not None and res.report.solved is True
    assert "def filter_even_numbers(nums):" in (res.report.code or "")
    assert "VAR_0" not in (res.report.code or "")


def test_bridge_routes_python_algo_multi_arg_and_dict_tasks() -> None:
    solver = _FakeSolver()
    responses = iter(
        [
            # 1. two_sum with omitted arg_names -> deterministic fallback (nums, target)
            json.dumps(
                {
                    "cartridge": "python_algo",
                    "arg_types": ["list[int]", "int"],
                    "return_type": "list[int]",
                    "fn_name": "two_sum",
                    "io_spec": [[[[2, 7, 11, 15], 9], [0, 1]], [[[1, 2, 3], 10], []]],
                }
            ),
            "Verified two_sum.",
            # 2. count_frequencies with explicit arg_names
            json.dumps(
                {
                    "cartridge": "python_algo",
                    "arg_types": ["list[int]"],
                    "return_type": "dict[int, int]",
                    "fn_name": "count_frequencies",
                    "arg_names": ["values"],
                    "io_spec": [[[1, 2, 1], {"1": 2, "2": 1}], [[], {}]],
                }
            ),
            "Verified count_frequencies.",
        ]
    )
    bridge = OllamaBridge(
        solver=solver,  # type: ignore[arg-type]
        chat_fn=lambda _msgs: next(responses),
        output_fn=lambda _s: None,
    )

    res_ts = bridge.run_prompt("Find two indices summing to target.")
    assert res_ts.report is not None and res_ts.report.solved is True
    assert "def two_sum(nums, target):" in (res_ts.report.code or "")
    assert "for i in range" in (res_ts.report.code or "")
    assert "for j in range" in (res_ts.report.code or "")

    res_cf = bridge.run_prompt("Count element frequencies in a list.")
    assert res_cf.report is not None and res_cf.report.solved is True
    assert "def count_frequencies(values):" in (res_cf.report.code or "")
    assert "counts" in (res_cf.report.code or "")
    assert solver.swaps == ["python_algo", "python_algo"]


def test_bridge_three_way_hot_swap_sequence() -> None:
    solver = _FakeSolver()
    responses = iter(
        [
            json.dumps(
                {
                    "cartridge": "python_core",
                    "io_spec": [[[1, 2, 3, 4], [2, 4]], [[], []]],
                    "fn_name": "filter_even",
                    "arg_name": "nums",
                }
            ),
            "Core OK.",
            json.dumps(
                {
                    "cartridge": "python_algo",
                    "arg_types": ["list[int]", "int"],
                    "return_type": "list[int]",
                    "fn_name": "two_sum",
                    "arg_names": ["nums", "target"],
                    "io_spec": [[[[2, 7], 9], [0, 1]], [[[1, 2], 9], []]],
                }
            ),
            "Algo OK.",
            json.dumps(
                {
                    "cartridge": "intel_8080",
                    "io_spec": [[{"A": 5, "B": 3}, {"A": 8}]],
                }
            ),
            "8080 OK.",
        ]
    )
    bridge = OllamaBridge(
        solver=solver,  # type: ignore[arg-type]
        chat_fn=lambda _msgs: next(responses),
        output_fn=lambda _s: None,
    )
    bridge.run_prompt("filter evens")
    bridge.run_prompt("two sum")
    bridge.run_prompt("8080 add B to A")
    assert solver.swaps == ["python_core", "python_algo", "intel_8080"]


def test_bridge_handles_invalid_spec_value_error_gracefully() -> None:
    class _BadSpecSolver(_FakeSolver):
        def solve(self, raw_io: str) -> SolveReport:
            raise ValueError("Expected register dict pair, got garbage")

    outputs: list[str] = []
    bridge = OllamaBridge(
        solver=_BadSpecSolver(),  # type: ignore[arg-type]
        chat_fn=lambda _msgs: json.dumps(
            {
                "cartridge": "intel_8080",
                "io_spec": [[{"A": 5}, {"A": 6}]],
            }
        ),
        output_fn=outputs.append,
    )
    res = bridge.run_prompt("Increment A in 8080")
    assert res.report is None
    assert res.error is not None and "Invalid spec" in res.error
    assert any("[Error] Invalid spec:" in line for line in outputs)


def test_format_session_context_and_arduino_project_spec_parsing() -> None:
    from cartridges.arduino_project.state import ProjectState
    from scripts.ollama_bridge import (
        build_compact_extraction_system_prompt,
        format_session_context,
        parse_extracted_spec,
    )

    state = ProjectState(
        board="arduino:avr:uno",
        includes=("DHT.h",),
        occupied_pins=(("D13", "LED_OUT"), ("D2", "DHT_DATA")),
        globals_ast=("const int LED_PIN = 13;", "unsigned long lastBlinkMs = 0;"),
        setup_stmts=("pinMode(LED_PIN, OUTPUT);", "Serial.begin(9600);"),
        loop_stmts=("unsigned long nowMs = millis();\nif (nowMs - lastBlinkMs >= 500UL) {}",),
        turn=2,
    )
    hdr = format_session_context(state)
    assert hdr.startswith("[SESSION turn=2 board=arduino:avr:uno")
    assert "D13:LED_OUT" in hdr and "D2:DHT_DATA" in hdr
    assert "libs=[DHT.h]" in hdr
    assert "LED_BLINK" in hdr and "SERIAL" in hdr and "DHT" in hdr
    assert format_session_context(None) == ""

    prompt = build_compact_extraction_system_prompt(
        ["python_core", "python_algo", "intel_8080", "atmega328p", "arduino_project"]
    )
    assert "atmega328p" in prompt and "arduino_project" in prompt
    assert "DISAMBIGUATION" in prompt
    assert "reset_project" in prompt

    spec = parse_extracted_spec(
        json.dumps(
            {
                "cartridge": "arduino_project",
                "io_spec": {
                    "board": "arduino:avr:uno",
                    "turn": 2,
                    "requirements": {"includes": ["DHT.h"]},
                    "pin_overrides": {"DHT_DATA": "D2"},
                },
            }
        ),
        ["python_core", "atmega328p", "arduino_project"],
    )
    assert spec.cartridge == "arduino_project"
    assert spec.reset_project is False
    assert spec.io_spec["pin_overrides"] == {"DHT_DATA": "D2"}

    reset_spec = parse_extracted_spec(
        json.dumps({"cartridge": "arduino_project", "reset_project": True}),
        ["arduino_project"],
    )
    assert reset_spec.cartridge == "arduino_project"
    assert reset_spec.reset_project is True


def test_pass1_sets_json_format_and_pass3_does_not() -> None:
    solver = _FakeSolver()
    payloads: list[dict] = []

    class _FakeResp:
        def __init__(self, content: str) -> None:
            self._content = content

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return json.dumps({"message": {"role": "assistant", "content": self._content}}).encode(
                "utf-8"
            )

    def _fake_urlopen(req, timeout=None):
        body = json.loads(req.data.decode("utf-8"))
        payloads.append(body)
        if len(payloads) == 1:
            return _FakeResp(
                json.dumps(
                    {
                        "cartridge": "python_core",
                        "fn_name": "filter_even",
                        "arg_name": "nums",
                        "io_spec": [[[1, 2, 3, 4], [2, 4]], [[], []]],
                    }
                )
            )
        return _FakeResp("Verified filter_even returns even integers.")

    bridge = OllamaBridge(
        solver=solver,  # type: ignore[arg-type]
        chat_fn=None,
        output_fn=lambda _s: None,
    )
    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        res = bridge.run_prompt("Filter even numbers")

    assert res.report is not None and res.report.solved is True
    assert len(payloads) == 2
    assert payloads[0].get("format") == "json"
    assert "format" not in payloads[1]


def test_extract_json_object_resilient_fallbacks() -> None:
    # Trailing commas inside object and array
    trailing = '{"cartridge": "python_core", "io_spec": [[[1, 2,], [2,]],],}'
    obj1 = extract_json_object(trailing)
    assert obj1["cartridge"] == "python_core"
    assert obj1["io_spec"] == [[[1, 2], [2]]]

    # Unquoted integer dict keys + JSON literals (true/false/null)
    unquoted = (
        '{"cartridge": "python_algo", "return_type": "dict[int, int]", '
        '"io_spec": [[[1, 2, 1], {1: 2, 2: 1,}], [[], {}]], "flag": true, "extra": null}'
    )
    obj2 = extract_json_object(unquoted)
    assert obj2["cartridge"] == "python_algo"
    assert obj2["io_spec"][0][1] == {1: 2, 2: 1}
    assert obj2["flag"] is True
    assert obj2["extra"] is None

    # Double-quoted keys rule present in system prompt
    assert "MUST be double-quoted strings" in build_extraction_system_prompt(["python_algo"])

    # Malformed snippet appears in ValueError
    with pytest.raises(ValueError, match="completely_broken_payload"):
        extract_json_object("completely_broken_payload")


def test_bridge_routes_atmega328p_and_four_way_swap_sequence() -> None:
    solver = _FakeSolver()
    responses = iter(
        [
            json.dumps(
                {
                    "cartridge": "python_core",
                    "io_spec": [[[1, 2, 3, 4], [2, 4]], [[], []]],
                    "fn_name": "filter_even",
                    "arg_name": "nums",
                }
            ),
            "Core OK.",
            json.dumps(
                {
                    "cartridge": "python_algo",
                    "arg_types": ["list[int]", "int"],
                    "return_type": "list[int]",
                    "fn_name": "two_sum",
                    "arg_names": ["nums", "target"],
                    "io_spec": [[[[2, 7], 9], [0, 1]], [[[1, 2], 9], []]],
                }
            ),
            "Algo OK.",
            json.dumps(
                {
                    "cartridge": "intel_8080",
                    "io_spec": [[{"A": 5, "B": 3}, {"A": 8}]],
                }
            ),
            "8080 OK.",
            json.dumps(
                {
                    "cartridge": "atmega328p",
                    "io_spec": {"registers": {"DDRB": 32, "PORTB": 32}},
                }
            ),
            "AVR OK.",
        ]
    )
    bridge = OllamaBridge(
        solver=solver,  # type: ignore[arg-type]
        chat_fn=lambda _msgs: next(responses),
        output_fn=lambda _s: None,
    )
    bridge.run_prompt("filter evens")
    bridge.run_prompt("two sum")
    bridge.run_prompt("8080 add B to A")
    res_avr = bridge.run_prompt("Configure ATmega328P PB5 output high")
    assert res_avr.report is not None and res_avr.report.solved is True
    assert "void avr_init(void)" in (res_avr.report.code or "")
    assert solver.swaps == ["python_core", "python_algo", "intel_8080", "atmega328p"]
    assert "atmega328p" in build_extraction_system_prompt(
        ["python_core", "python_algo", "intel_8080", "atmega328p"]
    )


def test_retry_hint_is_cartridge_neutral() -> None:
    from scripts.ollama_bridge import build_retry_hint

    valid = ["python_core", "python_algo", "intel_8080", "atmega328p"]
    # Mentioning python_algo must NOT inject intel_8080 examples
    hint_algo = build_retry_hint(
        '{"cartridge": "python_algo", "io_spec": [bad',
        ValueError("syntax error"),
        valid,
    )
    assert "python_algo" in hint_algo
    assert "intel_8080" not in hint_algo

    # Unknown cartridge stays completely neutral
    hint_generic = build_retry_hint("{broken", ValueError("syntax error"), valid)
    assert "intel_8080" not in hint_generic
    assert "python_algo" not in hint_generic


def test_bridge_accepts_symbolic_specs_across_all_cartridges() -> None:
    from scripts.ollama_bridge import (
        build_compact_extraction_system_prompt,
        parse_extracted_spec,
    )

    valid = ["python_core", "python_algo", "intel_8080", "atmega328p"]
    compact_prompt = build_compact_extraction_system_prompt(valid)
    assert "ZERO-MATH" in compact_prompt

    s_core = parse_extracted_spec(
        '{"cartridge": "python_core", "spec": {"op": "sum", "map": "x * x"}, "fn_name": "sum_sq", "arg_name": "nums"}',
        valid,
    )
    assert s_core.cartridge == "python_core"
    assert s_core.io_spec == {"spec": {"op": "sum", "map": "x * x"}}

    s_algo = parse_extracted_spec(
        '{"cartridge": "python_algo", "spec": {"kind": "two_sum"}, "fn_name": "two_sum", "arg_names": ["nums", "target"]}',
        valid,
    )
    assert s_algo.cartridge == "python_algo"
    assert s_algo.io_spec == {"spec": {"kind": "two_sum"}}

    s_8080 = parse_extracted_spec(
        '{"cartridge": "intel_8080", "spec": {"inputs": ["A"], "expr": {"A": "(-A) & 0xFF"}}}',
        valid,
    )
    assert s_8080.cartridge == "intel_8080"
    assert s_8080.io_spec == {"spec": {"inputs": ["A"], "expr": {"A": "(-A) & 0xFF"}}}

    s_avr = parse_extracted_spec(
        '{"cartridge": "atmega328p", "directives": ["I2C_100KHZ", "ADC_CH0"]}',
        valid,
    )
    assert s_avr.cartridge == "atmega328p"
    assert s_avr.io_spec == {"directives": ["I2C_100KHZ", "ADC_CH0"]}
