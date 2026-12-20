"""Local Ollama + Gemma 4 bridge for Quintessa with strict 3-pass separation of powers.

HTTP uses stdlib `urllib.request` only (zero extra pip dependencies).

Pass 1 (Spec Extraction):  Gemma 4 -> strict JSON {"cartridge", "io_spec", "fn_name", "arg_name"}
Pass 2 (Verified Synth):   LocalSolver hot-swap + MCTS + strict cartridge verifier
Pass 3 (Grounded Explain): Gemma 4 narrates ONLY the verified result (2-3 sentences)
"""

from __future__ import annotations

import argparse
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
    io_spec: list[Any]
    fn_name: str | None = None
    arg_name: str | None = None
    reason: str | None = None
    raw_response: str = ""


@dataclass(frozen=True)
class BridgeResult:
    spec: ExtractedSpec | None
    report: SolveReport | None
    swap_ms: float | None
    narration: str
    rejected: bool = False
    error: str | None = None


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
            "Respond with ONLY a single JSON object matching one of these two schemas:",
            '1) Supported task: {"cartridge": "<name>", "io_spec": [...], "fn_name": "<optional>", "arg_name": "<optional>"}',
            '2) Out-of-scope task: {"cartridge": "none", "reason": "<short reason>"}',
            "",
            "Strict spec-hygiene rules:",
            "- For python_core tasks, always provide a clean PEP-8 `arg_name` (e.g., `nums`, `items`, `values`)",
            "  rather than null, and a descriptive snake_case `fn_name`.",
            "- For list-returning python_core tasks, always include 4-5 diverse examples including [[], []],",
            "  and never put the min/max at index 0 in every example.",
            "- For python_core io_spec, each element is [input_list, expected_output], e.g.:",
            "  [[[1, 2, 3, 4], [2, 4]], [[-3, -2, 0, 5], [-2, 0]], [[-1, 3], []], [[], []]]",
            "- For intel_8080, provide 3-4 register I/O pairs using 8-bit unsigned values (0..255), e.g.:",
            '  [[{"A": 5, "B": 3}, {"A": 8}], [{"A": 10, "B": 2}, {"A": 12}], [{"A": 250, "B": 10}, {"A": 4}]]',
            "- If the request is outside the supported cartridges (e.g., SQL, HTML, English essay, floats, strings),",
            '  return {"cartridge": "none", "reason": "..."}.',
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


def extract_json_object(text: str) -> dict[str, Any]:
    """Recover a JSON object from raw LLM output (handles markdown fences & prose)."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("Empty LLM response")

    # 1. Direct parse
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # 2. Fenced ```json ... ``` block
    fence_match = _JSON_BLOCK_RE.search(stripped)
    if fence_match:
        try:
            obj = json.loads(fence_match.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    # 3. Balanced brace slice from first '{' to last '}'
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        candidate = stripped[start : end + 1]
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON object in LLM output: {exc}") from exc

    raise ValueError(f"No JSON object found in LLM output: {stripped[:120]!r}")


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
    if not isinstance(io_spec, list) or not io_spec:
        raise ValueError("'io_spec' must be a non-empty list of I/O pairs")

    fn_name = obj.get("fn_name")
    arg_name = obj.get("arg_name")
    return ExtractedSpec(
        cartridge=cart,
        io_spec=io_spec,
        fn_name=str(fn_name).strip() if isinstance(fn_name, str) and fn_name.strip() else None,
        arg_name=str(arg_name).strip() if isinstance(arg_name, str) and arg_name.strip() else None,
        raw_response=raw_text,
    )


def _apply_requested_names(code_str: str, fn_name: str | None, arg_name: str | None) -> str:
    """Deterministically map solve/VAR_0 to user-requested names when safe."""
    mapping: dict[str, str] = {}
    if fn_name and fn_name.isidentifier():
        mapping[fn_name] = "FUNC_0"
        code_str = code_str.replace("def solve(", "def FUNC_0(", 1)
    if arg_name and arg_name.isidentifier():
        mapping[arg_name] = "VAR_0"
    smap = SymbolMap.from_mapping(mapping) if mapping else None
    try:
        return apply_heuristic_renames(code_str, symbol_map=smap)
    except Exception:
        return code_str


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

    def _extract_spec(self, user_prompt: str, available: Sequence[str]) -> ExtractedSpec:
        sys_prompt = build_extraction_system_prompt(available)
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
        raw = self._chat_fn(messages)
        try:
            return parse_extracted_spec(raw, available)
        except ValueError as first_err:
            # One clean retry asking for strictly valid JSON only
            retry_messages = messages + [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": (
                        f"Your previous output could not be parsed ({first_err}). "
                        "Reply with ONLY a valid JSON object following the schema."
                    ),
                },
            ]
            raw_retry = self._chat_fn(retry_messages)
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
            self.output_fn(
                "Extracted spec:\n"
                + json.dumps(
                    {
                        "cartridge": spec.cartridge,
                        "io_spec": spec.io_spec,
                        "fn_name": spec.fn_name,
                        "arg_name": spec.arg_name,
                    },
                    indent=2,
                )
            )

        # Pass 2: Hot-Swap + Verified Synthesis
        try:
            swapped_name, swap_ms = self.solver.swap_cartridge(spec.cartridge)
        except Exception as exc:
            msg = f"Failed to hot-swap cartridge {spec.cartridge!r}: {exc}"
            self.output_fn(f"[Error] {msg}")
            return BridgeResult(spec=spec, report=None, swap_ms=None, narration=msg, error=msg)

        self.output_fn(f"Hot-swapped to cartridge={swapped_name} in {swap_ms:.2f} ms")
        raw_io_json = json.dumps(spec.io_spec)
        report = self.solver.solve(raw_io_json)

        if (
            report.solved
            and report.code
            and spec.cartridge == "python_core"
        ):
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

        self.output_fn(format_report(report))

        # Pass 3: Grounded Narration
        narration_msgs = build_narration_prompt(user_prompt, spec, report, swap_ms)
        try:
            narration = self._chat_fn(narration_msgs).strip()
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
