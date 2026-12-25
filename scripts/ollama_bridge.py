"""Local Ollama + Gemma 4 bridge for Quintessa with strict 3-pass separation of powers.

HTTP uses stdlib `urllib.request` only (zero extra pip dependencies).

Pass 1 (Spec Extraction):  Gemma 4 -> strict JSON {"cartridge", "io_spec", "fn_name", "arg_name"}
Pass 2 (Verified Synth):   LocalSolver hot-swap + MCTS + strict cartridge verifier
Pass 3 (Grounded Explain): Gemma 4 narrates ONLY the verified result (2-3 sentences)
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from typing import Any, Callable, Mapping, Sequence
import urllib.error
import urllib.request

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cartridges.naming import SymbolMap, apply_heuristic_renames
from cartridges.registry import get_manifest, list_cartridges
from scripts.solve_local import LocalSolver, SolveReport, format_report

ChatFn = Callable[[list[dict[str, str]]], str]

BRIDGE_HELP = (
    "Enter a plain-English coding or Intel 8080 task.\n"
    "Commands: :cartridges  :help  :quit"
)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ExtractedSpec:
    cartridge: str
    io_spec: Any
    fn_name: str | None = None
    arg_name: str | None = None
    arg_names: tuple[str, ...] = ()
    arg_types: tuple[str, ...] = ()
    return_type: str | None = None
    reason: str | None = None
    raw_response: str = ""
    reset_project: bool = False


def format_session_context(project_state: Any | None) -> str:
    """Format a compact (~20-30 token) multi-turn state header for Pass-1 routing."""
    if project_state is None:
        return ""
    turn = int(getattr(project_state, "turn", 1))
    board = str(getattr(project_state, "board", "arduino:avr:uno"))
    occupied = getattr(project_state, "occupied_pins", ()) or ()
    pins_str = ",".join(f"{p}:{r}" for p, r in occupied)
    includes = getattr(project_state, "includes", ()) or ()
    libs_str = ",".join(str(h) for h in includes)

    has_tags: list[str] = []
    if hasattr(project_state, "has_loop") and project_state.has_loop("lastBlinkMs"):
        has_tags.append("LED_BLINK")
    elif hasattr(project_state, "has_role") and project_state.has_role("LED_OUT"):
        has_tags.append("LED")
    if hasattr(project_state, "has_role") and project_state.has_role("LED_PWM"):
        has_tags.append("PWM_LED")
    if hasattr(project_state, "has_role") and project_state.has_role("BUTTON_IN"):
        has_tags.append("BUTTON")
    if hasattr(project_state, "has_setup") and project_state.has_setup("Serial.begin("):
        has_tags.append("SERIAL")
    if hasattr(project_state, "has_role") and project_state.has_role("DHT_DATA"):
        has_tags.append("DHT")
    if hasattr(project_state, "has_role") and project_state.has_role("US_ECHO"):
        has_tags.append("ULTRASONIC")
    if hasattr(project_state, "has_role") and project_state.has_role("POT_ADC"):
        has_tags.append("POT")
    if hasattr(project_state, "has_role") and project_state.has_role("SERVO_PWM"):
        has_tags.append("SERVO")
    if hasattr(project_state, "has_role") and project_state.has_role("BUZZER_OUT"):
        has_tags.append("BUZZER")
    has_str = ",".join(has_tags)
    return f"[SESSION turn={turn} board={board} pins={{{pins_str}}} libs=[{libs_str}] has=[{has_str}]]"


@dataclass(frozen=True)
class BridgeResult:
    spec: ExtractedSpec | None
    report: SolveReport | None
    swap_ms: float | None
    narration: str
    rejected: bool = False
    error: str | None = None


def build_compact_extraction_system_prompt(cartridge_names: Sequence[str] | None = None) -> str:
    """Compact zero-math Pass-1 system prompt for Quintessa 5-cartridge routers."""
    names = list(cartridge_names) if cartridge_names is not None else list_cartridges()
    carts = ", ".join(names)
    return (
        f"You are Quintessa's neuro-symbolic router. Available cartridges: {carts}.\n"
        "Prefer ZERO-MATH symbolic specs so pure Python computes exact I/O pairs.\n"
        "Return ONLY valid JSON matching the cartridge schema:\n"
        '- python_core: {"cartridge":"python_core","spec":{"op":"sum|count|filter|map|max|min|index_weighted_sum|even_index_sum","map":"<expr>","filter":"<expr>"},"fn_name":"...","arg_name":"nums"}\n'
        '- python_algo: {"cartridge":"python_algo","spec":{"kind":"two_sum|is_sorted|contains_duplicate|remove_duplicates|count_frequencies|prefix_sums|second_largest|max_adjacent_diff|find_index|dot_product|merge_alternating|list_intersection|has_pair_with_sum|count_k|filter_k"},"fn_name":"...","arg_names":[...]}\n'
        '- intel_8080: {"cartridge":"intel_8080","spec":{"inputs":["A",...],"expr":{"A":"(-A) & 0xFF"}}}\n'
        '- atmega328p: {"cartridge":"atmega328p","io_spec":{"directives":[...]}}\n'
        '- arduino_project: {"cartridge":"arduino_project","io_spec":{"board":"arduino:avr:uno","turn":1,"requirements":{...},"pin_overrides":{...},"features":[...]}}\n'
        '- reset circuit: {"cartridge":"arduino_project","reset_project":true,"io_spec":{"board":"arduino:avr:uno","turn":1,"requirements":{},"features":[]}}\n'
        '- out-of-scope: {"cartridge":"none","reason":"..."}\n'
        "DISAMBIGUATION: atmega328p = bare-metal AVR registers (DDRB/PORTB/TCCR0A/OCR0A/ADMUX/ADCSRA/TWBR/TWCR, raw Timer0 PWM/ADC/I2C init). "
        "arduino_project = high-level Arduino .ino sketches (setup()/loop(), DHT.h/Servo.h/Wire.h/LiquidCrystal_I2C.h, non-blocking millis() blink, buttons, potentiometers, multi-turn 'now add'/'wire X to Y').\n"
        "If the user explicitly asks to put a new component on an occupied pin, faithfully emit that pin in pin_overrides so the verifier reports the conflict.\n"
        "python_core/python_algo ONLY accept pure list[int] functions (no input()/print(), no top-level scripts or 'without functions', no scalar-only arithmetic like adding two numbers).\n"
        "Use explicit io_spec ONLY if the user provided concrete I/O examples. Never write code or C++."
    )


def build_extraction_system_prompt(cartridge_names: Sequence[str] | None = None) -> str:
    """Build the Pass-1 system prompt with live cartridge inventory and spec hygiene rules."""
    names = list(cartridge_names) if cartridge_names is not None else list_cartridges()
    lines = ["You are a strict specification extractor for the Quintessa neuro-symbolic engine."]
    lines.append("Available cartridges:")
    for name in names:
        try:
            m = get_manifest(name)
            lines.append(
                f"- {m.name} (v{m.version}, vocab={m.vocab_size}, rules={m.num_rules}): {m.description}"
            )
        except KeyError:
            lines.append(f"- {name}")

    lines.extend(
        [
            "",
            "Routing rules:",
            "- python_core: simple single-list[int] -> int or list[int] tasks (e.g., filter evens, sum positives, square elements).",
            "- python_algo: multi-argument tasks (list[int], int or list[int], list[int]), boolean predicates",
            "  (is_sorted, contains_duplicate, has_pair_with_sum), dict/frequency tasks (count_frequencies),",
            "  or nested-loop / two-pointer tasks (two_sum, remove_duplicates, dot_product, merge_alternating, second_largest).",
            "- intel_8080: Intel 8080 8-bit register/flag assembly tasks.",
            "- atmega328p: bare-metal ATmega328P C peripheral init (GPIO DDRB/C/D & PORTB/C/D,",
            "  Timer0 Fast PWM TCCR0A/B & OCR0A/B, 10-bit ADC ADMUX/ADCSRA, I2C/TWI TWBR/TWCR).",
            "",
            "Respond with ONLY a single JSON object matching one of these schemas:",
            '1) python_core: {"cartridge": "python_core", "io_spec": [...], "fn_name": "<snake_case>", "arg_name": "nums"}',
            '2) python_algo: {"cartridge": "python_algo", "arg_types": ["list[int]", "int"], "return_type": "list[int]", "io_spec": [...], "fn_name": "<snake_case>", "arg_names": ["nums", "target"]}',
            '3) intel_8080:  {"cartridge": "intel_8080", "io_spec": [...]}',
            '4) atmega328p:  {"cartridge": "atmega328p", "io_spec": {"directives": ["I2C_100KHZ", "ADC_AVCC", "ADC_CH0", "ADC_PRESCALE_128"]}}',
            '5) Out-of-scope: {"cartridge": "none", "reason": "<short reason>"}',
            "",
            "Strict spec-hygiene rules:",
            "- For python_core tasks, always provide a clean PEP-8 `arg_name` (e.g., `nums`, `items`, `values`)",
            "  rather than null, and a descriptive snake_case `fn_name`.",
            "- For python_algo tasks, always provide `arg_names` (list of PEP-8 names matching arity), `arg_types`,",
            '  and `return_type`. ALWAYS use explicit {"inputs": [...], "output": ...} objects so outputs are never dropped.',
            "- For list-returning python_core / python_algo tasks, always include 4-5 diverse examples including [[], []],",
            "  and never put the min/max at index 0 in every example.",
            "- Double-check arithmetic on every I/O example (especially negative numbers, wrap-around, and 0-based indices in two_sum).",
            "- For python_core io_spec, each element is [input_list, expected_output], e.g.:",
            "  [[[1, 2, 3, 4], [2, 4]], [[-3, -2, 0, 5], [-2, 0]], [[-1, 3], []], [[], []]]",
            "- For python_algo multi-arg io_spec example (two_sum):",
            '  {"cartridge": "python_algo", "arg_types": ["list[int]", "int"], "return_type": "list[int]", "fn_name": "two_sum", "arg_names": ["nums", "target"], "io_spec": [{"inputs": [[2, 7, 11, 15], 9], "output": [0, 1]}, {"inputs": [[3, 2, 4], 6], "output": [1, 2]}, {"inputs": [[1, 2, 3], 10], "output": []}, {"inputs": [[], 5], "output": []}]}',
            "- For python_algo dict io_spec example (count_frequencies):",
            '  {"cartridge": "python_algo", "arg_types": ["list[int]"], "return_type": "dict[int, int]", "fn_name": "count_frequencies", "arg_names": ["nums"], "io_spec": [[[1, 2, 1], {"1": 2, "2": 1}], [[], {}]]}',
            "- For intel_8080, provide 3-4 register I/O pairs using 8-bit unsigned values (0..255), e.g.:",
            '  [[{"A": 5, "B": 3}, {"A": 8}], [{"A": 10, "B": 2}, {"A": 12}], [{"A": 250, "B": 10}, {"A": 4}]]',
            "- For atmega328p, PREFER high-level symbolic directives instead of hand-computing register bytes:",
            '  {"directives": ["I2C_100KHZ", "ADC_AVCC", "ADC_CH0", "ADC_PRESCALE_128"]}',
            '  or structured keys {"i2c_khz": 100, "adc_channel": 0, "adc_ref": "AVCC", "adc_prescaler": 128, "pwm_oc0a_duty": 50, "pwm_prescaler": 64, "outputs": ["PB5"], "high": ["PB5"], "pullups": ["PD2"]}.',
            "  Available directives: I2C_100KHZ, I2C_400KHZ, ADC_AVCC, ADC_EN, ADC_PRESCALE_128, ADC_CH0..ADC_CH5,",
            "  PWM_FAST_OC0A, PWM_FAST_OC0B, OC0A_DUTY_25/50/75, OC0B_DUTY_25/50/75, PRESCALE_64, PRESCALE_8, OUT_<PIN>, HIGH_<PIN>, PULLUP_<PIN>.",
            '  Raw {"registers": {"DDRB": 32, "PORTB": 32}} is also supported if needed.',
            "- If the request is outside the supported cartridges (e.g., SQL, HTML, English essay, floats, strings, "
            "interactive input()/print() scripts, 'without functions'/no-def scripts, or scalar-only math like adding two numbers without a list),",
            '  return {"cartridge": "none", "reason": "..."}.',
            '- All JSON object keys MUST be double-quoted strings (e.g. {"1": 2}); the verifier automatically converts integer-string keys to int.',
            "- Do NOT write code in Pass 1. Output valid JSON only.",
        ]
    )
    return "\n".join(lines)


def build_narration_prompt(
    user_prompt: str,
    spec: ExtractedSpec,
    report: SolveReport,
    swap_ms: float | None,
) -> list[dict[str, str]]:
    """Build the Pass-3 grounded explanation messages."""
    status = "PASSED" if report.solved else "FAILED"
    tstates_note = ""
    if report.code and "T-states" in report.code:
        for line in report.code.splitlines():
            if "T-states" in line:
                tstates_note = f"\nCycle count: {line.strip().lstrip(';').strip()}"
                break

    system_msg = (
        "You are a concise, strictly grounded narrator for Quintessa. "
        "Explain the verified result in 2-3 sentences. "
        "NEVER invent, modify, or rewrite any code. "
        "If verification FAILED, state the failure honestly."
    )
    user_msg = (
        f"User request: {user_prompt}\n"
        f"Cartridge: {spec.cartridge}\n"
        f"Hot-swap latency: {swap_ms:.2f} ms\n" if swap_ms is not None else f"User request: {user_prompt}\nCartridge: {spec.cartridge}\n"
    )
    user_msg += (
        f"Verification: {status} ({report.passed}/{report.total} I/O pairs)\n"
        f"MCTS simulations: {report.simulations}\n"
        f"Solve latency: {report.latency_ms:.1f} ms"
        f"{tstates_note}\n"
    )
    if report.solved and report.code:
        user_msg += f"\nVerified output:\n{report.code}\n"
    elif report.error:
        user_msg += f"\nError note: {report.error}\n"

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def ollama_chat(
    messages: list[dict[str, str]],
    model: str = "gemma4:e4b",
    ollama_url: str = "http://localhost:11434",
    timeout_s: float = 120.0,
    json_mode: bool = False,
) -> str:
    """Call Ollama's local /api/chat endpoint using stdlib urllib only."""
    endpoint = ollama_url.rstrip("/") + "/api/chat"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
    }
    if json_mode:
        payload["format"] = "json"

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to reach Ollama at {endpoint}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON response from Ollama at {endpoint}: {exc}") from exc

    message = body.get("message")
    if isinstance(message, Mapping) and isinstance(message.get("content"), str):
        return message["content"]
    raise RuntimeError(f"Unexpected Ollama response shape: {body!r}")


_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_JSON_LITERAL_RE = re.compile(r'("(?:\\.|[^"\\])*")|\b(true|false|null)\b')


def _json_literals_to_python(text: str) -> str:
    """Replace JSON true/false/null with Python True/False/None outside double-quoted strings."""
    mapping = {"true": "True", "false": "False", "null": "None"}

    def _repl(match: re.Match[str]) -> str:
        if match.group(1) is not None:
            return match.group(1)
        return mapping[match.group(2)]

    return _JSON_LITERAL_RE.sub(_repl, text)


def _try_resilient_dict_parse(candidate: str) -> dict[str, Any] | None:
    """Attempt strict JSON, trailing-comma-stripped JSON, then safe ast.literal_eval."""
    try:
        obj = json.loads(candidate)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    cleaned = _TRAILING_COMMA_RE.sub(r"\1", candidate)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    try:
        py_candidate = _json_literals_to_python(cleaned)
        obj = ast.literal_eval(py_candidate)
        if isinstance(obj, dict):
            return obj
    except (ValueError, SyntaxError, TypeError):
        pass

    return None


def extract_json_object(text: str) -> dict[str, Any]:
    """Recover a JSON object from raw LLM output (fences, prose, trailing commas, int keys)."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("Empty LLM response")

    # 1. Direct parse (strict + resilient)
    obj = _try_resilient_dict_parse(stripped)
    if obj is not None:
        return obj

    # 2. Fenced ```json ... ``` block
    fence_match = _JSON_BLOCK_RE.search(stripped)
    if fence_match:
        obj = _try_resilient_dict_parse(fence_match.group(1).strip())
        if obj is not None:
            return obj

    # 3. Balanced brace slice from first '{' to last '}'
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        candidate = stripped[start : end + 1]
        obj = _try_resilient_dict_parse(candidate)
        if obj is not None:
            return obj
        raise ValueError(
            f"Malformed JSON object in LLM output: {candidate[:250]!r}"
        )

    raise ValueError(f"No JSON object found in LLM output: {stripped[:250]!r}")


def parse_extracted_spec(raw_text: str, valid_cartridges: Sequence[str]) -> ExtractedSpec:
    """Validate the Pass-1 JSON dict into an ExtractedSpec."""
    obj = extract_json_object(raw_text)
    cart = str(obj.get("cartridge", "")).strip()
    if not cart:
        raise ValueError("Missing 'cartridge' key in extracted JSON")

    if cart.lower() == "none":
        reason = str(obj.get("reason") or "Task is outside supported cartridges.")
        return ExtractedSpec(
            cartridge="none",
            io_spec=[],
            reason=reason,
            raw_response=raw_text,
        )

    if cart not in valid_cartridges:
        raise ValueError(
            f"Unsupported cartridge {cart!r}. Available: {', '.join(valid_cartridges)}"
        )

    io_spec = obj.get("io_spec")
    if io_spec is None:
        io_spec = obj.get("io_examples")
    sym_spec = obj.get("spec")
    if io_spec is None and isinstance(sym_spec, Mapping) and sym_spec:
        io_spec = {"spec": dict(sym_spec)}
    elif io_spec is None and cart == "atmega328p":
        if isinstance(obj.get("directives"), list) and obj["directives"]:
            io_spec = {"directives": list(obj["directives"])}
        elif isinstance(obj.get("registers"), Mapping) and obj["registers"]:
            io_spec = {"registers": dict(obj["registers"])}
    elif io_spec is None and cart == "arduino_project":
        reset_flag = bool(obj.get("reset_project", False))
        built: dict[str, Any] = {"board": str(obj.get("board", "arduino:avr:uno"))}
        if "turn" in obj:
            built["turn"] = int(obj["turn"])
        if isinstance(obj.get("requirements"), Mapping):
            built["requirements"] = dict(obj["requirements"])
        if isinstance(obj.get("pin_overrides"), Mapping):
            built["pin_overrides"] = dict(obj["pin_overrides"])
        if isinstance(obj.get("features"), list):
            built["features"] = list(obj["features"])
        if "dht_type" in obj:
            built["dht_type"] = str(obj["dht_type"])
        if reset_flag or len(built) > 1:
            io_spec = built

    reset_project = bool(obj.get("reset_project", False))
    if cart == "atmega328p":
        if not isinstance(io_spec, Mapping) or not io_spec:
            raise ValueError(
                "'io_spec' for atmega328p must be a non-empty register/directive dict object"
            )
    elif cart == "arduino_project":
        if reset_project and not isinstance(io_spec, Mapping):
            io_spec = {"board": "arduino:avr:uno", "turn": 1, "requirements": {}, "features": []}
        elif not isinstance(io_spec, Mapping) or not io_spec:
            raise ValueError(
                "'io_spec' for arduino_project must be a non-empty dict object"
            )
    elif isinstance(io_spec, Mapping) and "spec" in io_spec and isinstance(io_spec["spec"], Mapping) and io_spec["spec"]:
        pass
    elif not isinstance(io_spec, list) or not io_spec:
        raise ValueError("'io_spec' must be a non-empty list of I/O pairs or a symbolic 'spec' object")

    fn_name = obj.get("fn_name")
    arg_name = obj.get("arg_name")
    raw_arg_names = obj.get("arg_names")
    arg_names: tuple[str, ...] = ()
    if isinstance(raw_arg_names, list):
        arg_names = tuple(str(n).strip() for n in raw_arg_names if isinstance(n, str))
    elif isinstance(arg_name, str) and arg_name.strip():
        arg_names = (arg_name.strip(),)

    raw_arg_types = obj.get("arg_types")
    arg_types: tuple[str, ...] = ()
    if isinstance(raw_arg_types, list):
        arg_types = tuple(str(t).strip() for t in raw_arg_types if isinstance(t, str) and t.strip())

    raw_ret = obj.get("return_type")
    return_type = str(raw_ret).strip() if isinstance(raw_ret, str) and raw_ret.strip() else None

    return ExtractedSpec(
        cartridge=cart,
        io_spec=io_spec,
        fn_name=str(fn_name).strip() if isinstance(fn_name, str) and fn_name.strip() else None,
        arg_name=str(arg_name).strip() if isinstance(arg_name, str) and arg_name.strip() else None,
        arg_names=arg_names,
        arg_types=arg_types,
        return_type=return_type,
        raw_response=raw_text,
        reset_project=reset_project,
    )


def _infer_algo_arity(spec: ExtractedSpec) -> int:
    if spec.arg_types:
        return len(spec.arg_types)
    if spec.arg_names:
        return len(spec.arg_names)
    if spec.io_spec:
        first = spec.io_spec[0]
        if isinstance(first, list) and len(first) >= 2:
            if len(first) > 2:
                return len(first) - 1
            if isinstance(first[0], list) and first[0] and isinstance(first[0][0], (list, dict)):
                return len(first[0])
    return 1


def _default_algo_arg_names(arg_types: Sequence[str], arity: int) -> list[str]:
    """Deterministic PEP-8 fallback names for VAR_0, VAR_1, VAR_2."""
    is_two_lists = (
        len(arg_types) >= 2
        and "list" in arg_types[0].lower()
        and "list" in arg_types[1].lower()
    )
    defaults = [
        "a" if is_two_lists else "nums",
        "other" if (len(arg_types) >= 2 and "list" in arg_types[1].lower()) else "target",
        "k",
    ]
    return [defaults[i] if i < len(defaults) else f"arg_{i}" for i in range(arity)]


def _resolve_algo_arg_names(spec: ExtractedSpec) -> list[str]:
    arity = _infer_algo_arity(spec)
    defaults = _default_algo_arg_names(spec.arg_types, arity)
    resolved: list[str] = []
    for i in range(arity):
        candidate = spec.arg_names[i] if i < len(spec.arg_names) else ""
        if candidate and candidate.isidentifier() and candidate not in resolved:
            resolved.append(candidate)
        else:
            fallback = defaults[i]
            if fallback in resolved:
                fallback = f"{fallback}_{i}"
            resolved.append(fallback)
    return resolved


def _apply_requested_names(
    code_str: str,
    fn_name: str | None,
    arg_name: str | None = None,
    arg_names: Sequence[str] = (),
) -> str:
    """Deterministically map solve/VAR_0..VAR_k to user-requested names when safe."""
    mapping: dict[str, str] = {}
    if fn_name and fn_name.isidentifier():
        mapping[fn_name] = "FUNC_0"
        code_str = code_str.replace("def solve(", "def FUNC_0(", 1)
    if arg_names:
        for idx, name in enumerate(arg_names):
            if name and name.isidentifier() and name not in mapping:
                mapping[name] = f"VAR_{idx}"
    elif arg_name and arg_name.isidentifier():
        mapping[arg_name] = "VAR_0"
    smap = SymbolMap.from_mapping(mapping) if mapping else None
    try:
        return apply_heuristic_renames(code_str, symbol_map=smap)
    except Exception:
        return code_str


def build_retry_hint(raw_output: str, error: Exception, valid_cartridges: Sequence[str]) -> str:
    """Build a cartridge-neutral JSON retry hint tailored only to the cartridge mentioned."""
    matched_cart: str | None = None
    for name in valid_cartridges:
        if f'"{name}"' in raw_output or f"'{name}'" in raw_output or name in raw_output:
            matched_cart = name
            break
    if matched_cart is not None:
        return (
            f"Your previous output could not be parsed ({error}). "
            f"Keep cartridge={matched_cart!r} unchanged and reply with ONLY a valid JSON object "
            "fixing the syntax error."
        )
    return (
        f"Your previous output could not be parsed ({error}). "
        "Reply with ONLY a valid JSON object following the schema, keeping the same intended cartridge."
    )


class OllamaBridge:
    """Coordinates Pass 1 (Gemma 4), Pass 2 (Quintessa hot-swap + MCTS), and Pass 3."""

    def __init__(
        self,
        solver: LocalSolver,
        chat_fn: ChatFn | None = None,
        model: str = "gemma4:e4b",
        ollama_url: str = "http://localhost:11434",
        show_spec: bool = True,
        output_fn: Callable[[str], None] = print,
    ) -> None:
        self.solver = solver
        self.model = model
        self.ollama_url = ollama_url
        self.show_spec = bool(show_spec)
        self.output_fn = output_fn
        self._custom_chat_fn = chat_fn
        self._chat_fn: ChatFn = (
            chat_fn
            if chat_fn is not None
            else (
                lambda msgs: ollama_chat(
                    msgs,
                    model=self.model,
                    ollama_url=self.ollama_url,
                )
            )
        )

    def _call_chat(self, messages: list[dict[str, str]], json_mode: bool = False) -> str:
        if self._custom_chat_fn is not None:
            return self._custom_chat_fn(messages)
        return ollama_chat(
            messages,
            model=self.model,
            ollama_url=self.ollama_url,
            json_mode=json_mode,
        )

    def _extract_spec(self, user_prompt: str, available: Sequence[str]) -> ExtractedSpec:
        if "quintessa-router" in self.model.lower():
            sys_prompt = build_compact_extraction_system_prompt(available)
        else:
            sys_prompt = build_extraction_system_prompt(available)
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
        raw = self._call_chat(messages, json_mode=True)
        try:
            return parse_extracted_spec(raw, available)
        except ValueError as first_err:
            # One clean retry asking for strictly valid JSON only
            retry_messages = messages + [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": build_retry_hint(raw, first_err, available),
                },
            ]
            raw_retry = self._call_chat(retry_messages, json_mode=True)
            return parse_extracted_spec(raw_retry, available)

    def run_prompt(self, user_prompt: str) -> BridgeResult:
        """Execute all 3 passes for a single plain-English prompt."""
        available = list_cartridges()

        # Pass 1: Spec Extraction
        try:
            spec = self._extract_spec(user_prompt, available)
        except Exception as exc:
            msg = f"Failed to extract valid JSON spec: {exc}"
            self.output_fn(f"[Error] {msg}")
            return BridgeResult(spec=None, report=None, swap_ms=None, narration=msg, error=msg)

        if spec.cartridge == "none":
            reason = spec.reason or "Request is outside supported cartridges."
            self.output_fn(f"[Out of scope] {reason}")
            return BridgeResult(
                spec=spec,
                report=None,
                swap_ms=None,
                narration=reason,
                rejected=True,
            )

        if self.show_spec:
            spec_view: dict[str, Any] = {
                "cartridge": spec.cartridge,
                "io_spec": spec.io_spec,
                "fn_name": spec.fn_name,
            }
            if spec.cartridge == "python_algo":
                spec_view["arg_names"] = list(spec.arg_names)
                spec_view["arg_types"] = list(spec.arg_types)
                spec_view["return_type"] = spec.return_type
            else:
                spec_view["arg_name"] = spec.arg_name
            self.output_fn(
                "Extracted spec:\n" + json.dumps(spec_view, indent=2)
            )

        # Pass 2: Hot-Swap + Verified Synthesis
        try:
            swapped_name, swap_ms = self.solver.swap_cartridge(spec.cartridge)
        except Exception as exc:
            msg = f"Failed to hot-swap cartridge {spec.cartridge!r}: {exc}"
            self.output_fn(f"[Error] {msg}")
            return BridgeResult(spec=spec, report=None, swap_ms=None, narration=msg, error=msg)

        self.output_fn(f"Hot-swapped to cartridge={swapped_name} in {swap_ms:.2f} ms")
        if (
            spec.cartridge == "python_algo"
            and not isinstance(spec.io_spec, Mapping)
            and (spec.arg_types or spec.return_type)
        ):
            raw_io_json = json.dumps(
                {
                    "io_examples": spec.io_spec,
                    "arg_types": list(spec.arg_types),
                    "return_type": spec.return_type,
                }
            )
        else:
            raw_io_json = json.dumps(spec.io_spec)
        try:
            report = self.solver.solve(raw_io_json)
        except (ValueError, KeyError, TypeError) as exc:
            msg = f"Invalid spec: {exc}"
            self.output_fn(f"[Error] {msg}")
            return BridgeResult(spec=spec, report=None, swap_ms=swap_ms, narration=msg, error=msg)

        if report.solved and report.code:
            if spec.cartridge == "python_core":
                effective_arg = (
                    spec.arg_name
                    if (spec.arg_name and spec.arg_name.isidentifier())
                    else "nums"
                )
                renamed_code = _apply_requested_names(
                    report.code, fn_name=spec.fn_name, arg_name=effective_arg
                )
                report = SolveReport(
                    solved=report.solved,
                    code=renamed_code,
                    passed=report.passed,
                    total=report.total,
                    simulations=report.simulations,
                    latency_ms=report.latency_ms,
                    error=report.error,
                )
            elif spec.cartridge == "python_algo":
                resolved_args = _resolve_algo_arg_names(spec)
                renamed_code = _apply_requested_names(
                    report.code, fn_name=spec.fn_name, arg_names=resolved_args
                )
                report = SolveReport(
                    solved=report.solved,
                    code=renamed_code,
                    passed=report.passed,
                    total=report.total,
                    simulations=report.simulations,
                    latency_ms=report.latency_ms,
                    error=report.error,
                )

        self.output_fn(format_report(report))

        # Pass 3: Grounded Narration (plain text, NO json_mode)
        narration_msgs = build_narration_prompt(user_prompt, spec, report, swap_ms)
        try:
            narration = self._call_chat(narration_msgs, json_mode=False).strip()
        except Exception as exc:
            narration = f"(Narration unavailable: {exc})"
        self.output_fn(f"\nExplanation:\n{narration}")

        return BridgeResult(
            spec=spec,
            report=report,
            swap_ms=swap_ms,
            narration=narration,
        )


def run_chat_repl(
    bridge: OllamaBridge,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> None:
    output_fn(f"Quintessa + Ollama bridge (model={bridge.model}).\n{BRIDGE_HELP}")
    while True:
        try:
            line = input_fn("quintessa> ").strip()
        except (EOFError, KeyboardInterrupt):
            output_fn("")
            return
        if not line:
            continue
        if line in (":q", ":quit", "exit", "quit"):
            return
        if line in (":h", ":help"):
            output_fn(BRIDGE_HELP)
            continue
        if line == ":cartridges":
            for name in list_cartridges():
                m = get_manifest(name)
                output_fn(
                    f"- {m.name} v{m.version} (vocab={m.vocab_size}, rules={m.num_rules}): {m.description}"
                )
            continue
        bridge.run_prompt(line)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Local Ollama + Gemma 4 bridge for Quintessa")
    p.add_argument("--model", type=str, default="gemma4:e4b")
    p.add_argument("--ollama-url", type=str, default="http://localhost:11434")
    p.add_argument("--config", type=Path, default=Path("configs/v3_synthesis.yaml"))
    p.add_argument("--base-ckpt", type=Path, default=Path("checkpoints/v35_best.pt"))
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--amp-dtype", choices=("auto", "bf16", "fp16", "none"), default="bf16")
    p.add_argument("--simulations", type=int, default=128)
    p.add_argument(
        "--show-spec",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Print the extracted JSON spec before synthesis (default: on)",
    )
    p.add_argument("--prompt", type=str, default=None, help="Run a single prompt and exit")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    solver = LocalSolver(
        config_path=args.config,
        ckpt_path=args.base_ckpt,
        device=args.device,
        amp_dtype=args.amp_dtype,
        simulations=args.simulations,
        cartridge="python_core",
    )
    bridge = OllamaBridge(
        solver=solver,
        model=args.model,
        ollama_url=args.ollama_url,
        show_spec=args.show_spec,
    )
    if args.prompt:
        res = bridge.run_prompt(args.prompt)
        if res.error:
            return 1
        if res.rejected:
            return 0
        return 0 if (res.report is not None and res.report.solved) else 1

    run_chat_repl(bridge)
    return 0


if __name__ == "__main__":
    sys.exit(main())
