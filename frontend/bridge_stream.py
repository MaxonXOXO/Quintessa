"""Streaming Gemma 4 + Quintessa bridge with exposed thinking and brain telemetry."""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Iterator
from urllib.parse import urlparse
import urllib.error
import urllib.request

from frontend.inspector import inspect_quintessa_brain
from interface.gemma_bridge import DEFAULT_SYSTEM_PROMPT, SOLVE_INTEGRAL_TOOL
from interface.solver_api import QuintessaSolver, SolveResponse

HttpStreamFn = Callable[[str, dict[str, Any]], Iterator[dict[str, Any]]]


def _is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in ("localhost", "127.0.0.1", "::1")


def default_ollama_stream(url: str, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """POST JSON payload to Ollama /api/chat and yield parsed NDJSON stream chunks."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if _is_loopback_url(url)
        else urllib.request.build_opener()
    )
    try:
        with opener.open(req, timeout=180) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                yield json.loads(line)
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to contact Ollama at {url}: {exc}") from exc


def check_ollama_health(chat_url: str, model: str) -> dict[str, Any]:
    """Check whether Ollama is reachable and whether the requested model is present."""
    parsed = urlparse(chat_url)
    base = f"{parsed.scheme}://{parsed.netloc}"
    tags_url = f"{base}/api/tags"
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if _is_loopback_url(tags_url)
        else urllib.request.build_opener()
    )
    try:
        with opener.open(tags_url, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in data.get("models", []) if isinstance(m, dict)]
        return {
            "connected": True,
            "model_available": model in models,
            "installed_models": models,
            "url": chat_url,
        }
    except Exception as exc:
        return {
            "connected": False,
            "model_available": False,
            "installed_models": [],
            "url": chat_url,
            "error": str(exc),
        }


class StreamingGemmaQuintessaBridge:
    """Streaming Gemma 4 bridge exposing thinking deltas, tool calls, and Quintessa telemetry."""

    def __init__(
        self,
        solver: QuintessaSolver,
        model: str = "gemma4:e4b-it-qat",
        ollama_url: str = "http://localhost:11434/api/chat",
        http_stream_fn: HttpStreamFn | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_tool_rounds: int = 3,
    ) -> None:
        self.solver = solver
        self.model = model
        self.ollama_url = ollama_url
        self._http_stream_fn = (
            http_stream_fn if http_stream_fn is not None else default_ollama_stream
        )
        self.system_prompt = system_prompt
        self.max_tool_rounds = max_tool_rounds

    @staticmethod
    def _parse_tool_args(raw_args: Any) -> dict[str, Any]:
        if isinstance(raw_args, dict):
            return raw_args
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}

    def _execute_tool_with_inspection(
        self,
        tool_call: dict[str, Any],
    ) -> tuple[str, str, SolveResponse | None, dict[str, Any] | None]:
        fn_block = tool_call.get("function", {})
        fn_name = str(fn_block.get("name", ""))
        args = self._parse_tool_args(fn_block.get("arguments", {}))

        if fn_name != "solve_integral":
            return fn_name, json.dumps({"error": f"Unknown tool: {fn_name}"}), None, None

        integrand = str(args.get("integrand", ""))
        raw_vars = args.get("variables")
        if isinstance(raw_vars, str):
            variables: list[str] | None = [raw_vars]
        elif isinstance(raw_vars, list):
            variables = [str(v) for v in raw_vars]
        else:
            variables = None

        brain = inspect_quintessa_brain(self.solver, integrand, variables=variables)
        result = self.solver.solve(integrand, variables=variables)
        return fn_name, result.to_json(), result, brain.to_dict()

    def stream_chat(
        self,
        user_message: str,
        history: list[dict[str, Any]] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield structured events while running a multi-round Gemma 4 + Quintessa turn."""
        if history:
            messages = [dict(msg) for msg in history]
            if messages[0].get("role") != "system":
                messages.insert(0, {"role": "system", "content": self.system_prompt})
        else:
            messages = [{"role": "system", "content": self.system_prompt}]

        messages.append({"role": "user", "content": user_message})
        solve_responses: list[dict[str, Any]] = []
        brains: list[dict[str, Any]] = []
        full_reply = ""
        full_thinking_parts: list[str] = []
        total_eval_tokens = 0
        total_eval_ns = 0
        total_prompt_tokens = 0
        t_start = time.perf_counter()

        for round_idx in range(self.max_tool_rounds + 1):
            yield {"type": "round_start", "round": round_idx + 1}

            payload: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "tools": [SOLVE_INTEGRAL_TOOL],
                "stream": True,
                "think": True,
            }

            round_thinking: list[str] = []
            round_content: list[str] = []
            round_tool_calls: list[dict[str, Any]] = []

            for chunk in self._http_stream_fn(self.ollama_url, payload):
                msg = chunk.get("message") or {}
                think_delta = msg.get("thinking")
                if isinstance(think_delta, str) and think_delta:
                    round_thinking.append(think_delta)
                    full_thinking_parts.append(think_delta)
                    yield {
                        "type": "thinking",
                        "round": round_idx + 1,
                        "delta": think_delta,
                    }

                content_delta = msg.get("content")
                if isinstance(content_delta, str) and content_delta:
                    round_content.append(content_delta)
                    yield {
                        "type": "content",
                        "round": round_idx + 1,
                        "delta": content_delta,
                    }

                chunk_tcs = msg.get("tool_calls")
                if isinstance(chunk_tcs, list) and chunk_tcs:
                    round_tool_calls.extend(chunk_tcs)

                if chunk.get("done"):
                    total_eval_tokens += int(chunk.get("eval_count") or 0)
                    total_eval_ns += int(chunk.get("eval_duration") or 0)
                    total_prompt_tokens += int(chunk.get("prompt_eval_count") or 0)

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": "".join(round_content),
            }
            if round_thinking:
                assistant_msg["thinking"] = "".join(round_thinking)
            if round_tool_calls:
                assistant_msg["tool_calls"] = round_tool_calls
            messages.append(assistant_msg)

            if not round_tool_calls or round_idx >= self.max_tool_rounds:
                full_reply = assistant_msg["content"]
                break

            for tc in round_tool_calls:
                fn_block = tc.get("function", {})
                fn_name = str(fn_block.get("name", ""))
                args = self._parse_tool_args(fn_block.get("arguments", {}))
                yield {
                    "type": "tool_call",
                    "round": round_idx + 1,
                    "name": fn_name,
                    "arguments": args,
                }

                _, tool_json, solve_res, brain_dict = self._execute_tool_with_inspection(tc)
                if brain_dict is not None:
                    brains.append(brain_dict)
                    yield {
                        "type": "quintessa_brain",
                        "round": round_idx + 1,
                        "brain": brain_dict,
                    }
                if solve_res is not None:
                    res_dict = solve_res.to_dict()
                    solve_responses.append(res_dict)
                    yield {
                        "type": "tool_result",
                        "round": round_idx + 1,
                        "result": res_dict,
                    }

                messages.append(
                    {
                        "role": "tool",
                        "tool_name": fn_name,
                        "content": tool_json,
                    }
                )

        elapsed_s = time.perf_counter() - t_start
        tok_per_s = (
            (total_eval_tokens / (total_eval_ns / 1e9))
            if total_eval_ns > 0 and total_eval_tokens > 0
            else 0.0
        )
        yield {
            "type": "done",
            "reply": full_reply,
            "thinking": "".join(full_thinking_parts),
            "history": messages,
            "solve_responses": solve_responses,
            "brains": brains,
            "stats": {
                "elapsed_s": round(elapsed_s, 3),
                "prompt_tokens": total_prompt_tokens,
                "eval_tokens": total_eval_tokens,
                "tok_per_s": round(tok_per_s, 2),
            },
        }
