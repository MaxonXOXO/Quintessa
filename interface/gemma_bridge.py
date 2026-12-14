"""Gemma 4 tool-calling bridge to QuintessaSolver via Ollama /api/chat."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable, Sequence
import urllib.error
import urllib.request

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from interface.solver_api import QuintessaSolver, SolveResponse

HttpPostFn = Callable[[str, dict[str, Any]], dict[str, Any]]

DEFAULT_SYSTEM_PROMPT = (
    "You are an assistant paired with Quintessa, a strictly verified neuro-symbolic "
    "calculus engine. NEVER attempt symbolic integration yourself and NEVER guess an "
    "antiderivative. For ANY request involving an indefinite or iterated integral, you "
    "MUST call the `solve_integral` tool first using valid SymPy syntax (`**` for powers, "
    "`*` for explicit multiplication, `log` for natural log, and `variables` ordered "
    "inside-out). Once `solve_integral` returns, explain ONLY the verified antiderivative "
    "and the step-by-step proof trace returned in the tool output. If `solved` is false, "
    "honestly state that Quintessa could not verify a solution instead of guessing."
)

SOLVE_INTEGRAL_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "solve_integral",
        "description": (
            "Compute and strictly verify the symbolic antiderivative and step-by-step "
            "proof trace of an indefinite or iterated integral using Quintessa's MCTS + "
            "SymPy rule engine. Use valid SymPy syntax: '**' for powers, '*' for explicit "
            "multiplication (e.g. '2*x*cos(x**2)'), 'log' for natural log, and provide "
            "variables in inside-out integration order."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "integrand": {
                    "type": "string",
                    "description": (
                        "Integrand expression in SymPy syntax, e.g. 't**2 * exp(k*t)' or 'x * y'."
                    ),
                },
                "variables": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "List of integration variable names in inside-out order, "
                        "e.g. ['x'] or ['x', 'y']."
                    ),
                },
            },
            "required": ["integrand", "variables"],
        },
    },
}


def _default_http_post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Send a synchronous JSON POST request using Python stdlib urllib."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to contact Ollama at {url}: {exc}") from exc


class GemmaQuintessaBridge:
    """Two-way tool-calling bridge between Ollama Gemma 4 and QuintessaSolver."""

    def __init__(
        self,
        solver: QuintessaSolver,
        model: str = "gemma4:e4b",
        ollama_url: str = "http://localhost:11434/api/chat",
        http_post_fn: HttpPostFn | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_tool_rounds: int = 3,
    ) -> None:
        self.solver = solver
        self.model = model
        self.ollama_url = ollama_url
        self._http_post_fn: HttpPostFn = (
            http_post_fn if http_post_fn is not None else _default_http_post
        )
        self.system_prompt = system_prompt
        self.max_tool_rounds = max_tool_rounds

    def _execute_tool_call(
        self,
        tool_call: dict[str, Any],
        solve_responses: list[SolveResponse],
    ) -> tuple[str, str]:
        fn_block = tool_call.get("function", {})
        fn_name = str(fn_block.get("name", ""))
        raw_args = fn_block.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}

        if fn_name != "solve_integral":
            return fn_name, json.dumps({"error": f"Unknown tool: {fn_name}"})

        integrand = str(args.get("integrand", ""))
        raw_vars = args.get("variables")
        if isinstance(raw_vars, str):
            variables: list[str] | None = [raw_vars]
        elif isinstance(raw_vars, list):
            variables = [str(v) for v in raw_vars]
        else:
            variables = None

        result = self.solver.solve(integrand, variables=variables)
        solve_responses.append(result)
        return fn_name, result.to_json()

    def chat(
        self,
        user_message: str,
        history: list[dict[str, Any]] | None = None,
    ) -> tuple[str, list[dict[str, Any]], list[SolveResponse]]:
        """Run one user turn with up to 3 Ollama tool-call rounds."""
        if history:
            messages = [dict(msg) for msg in history]
            if messages[0].get("role") != "system":
                messages.insert(0, {"role": "system", "content": self.system_prompt})
        else:
            messages = [{"role": "system", "content": self.system_prompt}]

        messages.append({"role": "user", "content": user_message})
        solve_responses: list[SolveResponse] = []
        reply = ""

        for round_idx in range(self.max_tool_rounds + 1):
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "tools": [SOLVE_INTEGRAL_TOOL],
                "stream": False,
                "think": False,
            }
            response = self._http_post_fn(self.ollama_url, payload)
            assistant_msg = dict(response.get("message", {}))
            messages.append(assistant_msg)

            tool_calls = assistant_msg.get("tool_calls") or []
            if not tool_calls or round_idx >= self.max_tool_rounds:
                reply = str(assistant_msg.get("content", ""))
                break

            for tc in tool_calls:
                fn_name, tool_content = self._execute_tool_call(tc, solve_responses)
                messages.append(
                    {
                        "role": "tool",
                        "tool_name": fn_name,
                        "content": tool_content,
                    }
                )

        return reply, messages, solve_responses


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive Gemma 4 + Quintessa calculus assistant"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/v2_integration.yaml"))
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--model", type=str, default="gemma4:e4b")
    parser.add_argument(
        "--ollama-url", type=str, default="http://localhost:11434/api/chat"
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--simulations", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    solver = QuintessaSolver(
        config_path=args.config,
        ckpt_path=args.ckpt,
        device=args.device,
        num_simulations=args.simulations,
    )
    bridge = GemmaQuintessaBridge(
        solver=solver,
        model=args.model,
        ollama_url=args.ollama_url,
    )

    print(f"Quintessa + {args.model} ready. Type 'exit' or 'quit' to stop.")
    history: list[dict[str, Any]] | None = None
    while True:
        try:
            user_input = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            break

        try:
            reply, history, responses = bridge.chat(user_input, history=history)
        except Exception as exc:
            print(f"[Error] {exc}")
            continue

        for res in responses:
            status = "VERIFIED" if res.solved and res.verified else "UNSOLVED"
            print(
                f"[Quintessa:{status}] int({res.integrand}, {res.variables}) "
                f"-> {res.antiderivative} ({len(res.steps)} steps, {res.simulations_run} sims)"
            )
        print(f"\nGemma 4> {reply}")


if __name__ == "__main__":
    main()
