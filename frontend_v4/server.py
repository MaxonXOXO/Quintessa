"""Quintessa v4.2 Chatbot Web Server (stdlib HTTP + SSE, zero extra pip deps).

Wires the retro-cyberpunk Quintessa chatbot UI directly to:
  - Ollama /api/chat (streaming + exposed `think: true` reasoning deltas)
  - LocalSolver 3-cartridge hot-swap engine (python_core, python_algo, intel_8080)
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Iterator, Sequence
import urllib.error
import urllib.request
from urllib.parse import urlparse
import webbrowser

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cartridges.registry import get_manifest, list_cartridges
from scripts.ollama_bridge import (
    ExtractedSpec,
    _apply_requested_names,
    _resolve_algo_arg_names,
    build_compact_extraction_system_prompt,
    build_extraction_system_prompt,
    build_narration_prompt,
    build_retry_hint,
    format_session_context,
    parse_extracted_spec,
)
from scripts.solve_local import LocalSolver, SolveReport
from scripts.web_server import (
    ArduinoSessionStore,
    serialize_project_state,
    solve_arduino_session_turn,
)

_STATIC_DIR = Path(__file__).resolve().parent / "static"

HttpStreamFn = Callable[[str, dict[str, Any]], Iterator[dict[str, Any]]]


def _is_loopback(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in ("localhost", "127.0.0.1", "::1")


def _default_stream(chat_url: str, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if _is_loopback(chat_url)
        else urllib.request.build_opener()
    )

    def _open(req_payload: dict[str, Any]):
        body = json.dumps(req_payload).encode("utf-8")
        req = urllib.request.Request(
            chat_url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return opener.open(req, timeout=180)

    try:
        resp_ctx = _open(payload)
    except urllib.error.HTTPError as exc:
        if exc.code == 400 and payload.get("think"):
            fallback = dict(payload)
            fallback.pop("think", None)
            try:
                resp_ctx = _open(fallback)
            except urllib.error.URLError as exc2:
                raise RuntimeError(f"Failed to contact Ollama at {chat_url}: {exc2}") from exc2
        else:
            raise RuntimeError(f"Failed to contact Ollama at {chat_url}: {exc}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to contact Ollama at {chat_url}: {exc}") from exc

    with resp_ctx as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            yield json.loads(line)


def _check_ollama(base_url: str, model: str) -> dict[str, Any]:
    parsed = urlparse(base_url)
    tags_url = f"{parsed.scheme}://{parsed.netloc}/api/tags"
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if _is_loopback(tags_url)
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
        }
    except Exception as exc:
        return {
            "connected": False,
            "model_available": False,
            "installed_models": [],
            "error": str(exc),
        }


def _cartridge_inventory() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for name in list_cartridges():
        m = get_manifest(name)
        items.append(m.to_dict())
    return items


class QuintessaV4App:
    """Thread-safe runtime context for the v4.2 chatbot web server."""

    def __init__(
        self,
        solver: LocalSolver,
        model: str = "gemma4:e4b-it-qat",
        ollama_url: str = "http://localhost:11434",
        stream_fn: HttpStreamFn | None = None,
    ) -> None:
        self.solver = solver
        self.model = model
        self.ollama_url = ollama_url.rstrip("/")
        self.chat_url = (
            self.ollama_url
            if self.ollama_url.endswith("/api/chat")
            else self.ollama_url + "/api/chat"
        )
        self._stream_fn = stream_fn if stream_fn is not None else _default_stream
        self.sessions = ArduinoSessionStore()
        self.lock = threading.Lock()

    def _stream_llm_pass(
        self,
        messages: list[dict[str, str]],
        pass_num: int,
        emit_content: bool = False,
        json_mode: bool = False,
    ) -> Iterator[tuple[dict[str, Any], str | None]]:
        """Stream thinking (and optionally content) from Ollama, yielding (event, final_text)."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "think": True,
        }
        if json_mode:
            payload["format"] = "json"
        content_parts: list[str] = []
        for chunk in self._stream_fn(self.chat_url, payload):
            msg = chunk.get("message") or {}
            think_delta = msg.get("thinking")
            if isinstance(think_delta, str) and think_delta:
                yield ({"type": "thinking", "pass": pass_num, "delta": think_delta}, None)
            content_delta = msg.get("content")
            if isinstance(content_delta, str) and content_delta:
                content_parts.append(content_delta)
                if emit_content:
                    yield ({"type": "content", "pass": pass_num, "delta": content_delta}, None)
        yield ({"type": "pass_end", "pass": pass_num}, "".join(content_parts))

    def stream_prompt(
        self,
        user_prompt: str,
        *,
        session_id: str = "default",
        compile_check: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Execute 3-pass neuro-symbolic turn as structured SSE events."""
        t0 = time.perf_counter()
        available = list_cartridges()
        if "quintessa-router" in self.model.lower():
            sys_prompt = build_compact_extraction_system_prompt(available)
        else:
            sys_prompt = build_extraction_system_prompt(available)
        active_proj = self.sessions.get(session_id)
        routed_user_msg = (
            f"{format_session_context(active_proj)}\nUser: {user_prompt}"
            if active_proj is not None
            else user_prompt
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": routed_user_msg},
        ]

        yield {"type": "status", "text": f"{self.model} is extracting spec..."}

        # Pass 1: Spec Extraction with exposed thinking (+1 automatic retry on malformed JSON)
        raw_pass1 = ""
        for ev, final_txt in self._stream_llm_pass(
            messages, pass_num=1, emit_content=False, json_mode=True
        ):
            if ev["type"] == "pass_end":
                raw_pass1 = final_txt or ""
            else:
                yield ev

        spec: ExtractedSpec | None = None
        first_err: Exception | None = None
        try:
            spec = parse_extracted_spec(raw_pass1, available)
        except Exception as exc:
            first_err = exc

        if spec is None:
            yield {"type": "status", "text": "Retrying spec extraction..."}
            retry_msgs = messages + [
                {"role": "assistant", "content": raw_pass1},
                {
                    "role": "user",
                    "content": build_retry_hint(raw_pass1, first_err or ValueError("invalid JSON"), available),
                },
            ]
            raw_retry = ""
            for ev, final_txt in self._stream_llm_pass(
                retry_msgs, pass_num=1, emit_content=False, json_mode=True
            ):
                if ev["type"] == "pass_end":
                    raw_retry = final_txt or ""
                else:
                    yield ev
            try:
                spec = parse_extracted_spec(raw_retry, available)
            except Exception as exc:
                err_msg = f"Failed to extract valid JSON spec: {exc}"
                yield {"type": "error", "error": err_msg}
                yield {"type": "done", "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
                return

        if spec.cartridge == "none":
            reason = spec.reason or "Request is outside supported cartridges."
            yield {
                "type": "spec",
                "spec": {"cartridge": "none", "reason": reason},
            }
            yield {"type": "content", "pass": 3, "delta": reason}
            yield {
                "type": "done",
                "rejected": True,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            }
            return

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
        yield {"type": "spec", "spec": spec_view}

        # Pass 2: Hot-swap + MCTS verification
        yield {"type": "status", "text": f"Hot-swapping cartridge -> {spec.cartridge}..."}
        try:
            swapped_name, swap_ms = self.solver.swap_cartridge(spec.cartridge)
        except Exception as exc:
            yield {"type": "error", "error": f"Hot-swap failed: {exc}"}
            yield {"type": "done", "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
            return

        yield {
            "type": "swap",
            "cartridge": swapped_name,
            "swap_ms": round(swap_ms, 2),
        }
        yield {"type": "status", "text": f"Running MCTS verification on {swapped_name}..."}

        if spec.cartridge == "arduino_project":
            yield {"type": "status", "text": f"Running stateful arduino_project turn (session={session_id})..."}
            try:
                turn_res, _new_state = solve_arduino_session_turn(
                    self.solver,
                    self.sessions,
                    session_id,
                    spec.io_spec,
                    reset_project=spec.reset_project,
                    compile_check=compile_check,
                )
            except (ValueError, KeyError, TypeError) as exc:
                yield {"type": "error", "error": f"Invalid spec: {exc}"}
                yield {"type": "done", "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
                return

            yield {
                "type": "project_state",
                "project_state": turn_res["project_state"],
            }
            report = SolveReport(
                solved=bool(turn_res["solved"]),
                code=turn_res["code"],
                passed=int(turn_res["passed"]),
                total=int(turn_res["total"]),
                simulations=int(turn_res["sims"]),
                latency_ms=float(turn_res["latency_ms"]),
                error=turn_res["error"],
            )
            yield {
                "type": "result",
                "report": {
                    "cartridge": swapped_name,
                    "solved": report.solved,
                    "code": report.code,
                    "passed": report.passed,
                    "total": report.total,
                    "simulations": report.simulations,
                    "latency_ms": round(report.latency_ms, 1),
                    "swap_ms": round(swap_ms, 2),
                    "t_states": None,
                    "error": report.error,
                    "project_state": turn_res["project_state"],
                },
            }
            yield {"type": "status", "text": "Explaining verified result..."}
            narr_msgs = build_narration_prompt(user_prompt, spec, report, swap_ms)
            try:
                for ev, _ in self._stream_llm_pass(narr_msgs, pass_num=3, emit_content=True):
                    if ev["type"] != "pass_end":
                        yield ev
            except Exception as exc:
                yield {"type": "content", "pass": 3, "delta": f"(Narration unavailable: {exc})"}
            yield {
                "type": "done",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
            return

        if spec.cartridge == "python_algo" and (spec.arg_types or spec.return_type):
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
            err_msg = f"Invalid spec: {exc}"
            yield {"type": "error", "error": err_msg}
            yield {"type": "done", "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
            return

        if report.solved and report.code:
            if spec.cartridge == "python_core":
                eff_arg = spec.arg_name if (spec.arg_name and spec.arg_name.isidentifier()) else "nums"
                renamed = _apply_requested_names(report.code, fn_name=spec.fn_name, arg_name=eff_arg)
                report = SolveReport(
                    solved=report.solved,
                    code=renamed,
                    passed=report.passed,
                    total=report.total,
                    simulations=report.simulations,
                    latency_ms=report.latency_ms,
                    error=report.error,
                )
            elif spec.cartridge == "python_algo":
                resolved_args = _resolve_algo_arg_names(spec)
                renamed = _apply_requested_names(
                    report.code, fn_name=spec.fn_name, arg_names=resolved_args
                )
                report = SolveReport(
                    solved=report.solved,
                    code=renamed,
                    passed=report.passed,
                    total=report.total,
                    simulations=report.simulations,
                    latency_ms=report.latency_ms,
                    error=report.error,
                )

        t_states: str | None = None
        if report.code and "T-states" in report.code:
            for line in report.code.splitlines():
                if "T-states" in line:
                    t_states = line.strip().lstrip(";").strip()
                    break

        yield {
            "type": "result",
            "report": {
                "cartridge": swapped_name,
                "solved": report.solved,
                "code": report.code,
                "passed": report.passed,
                "total": report.total,
                "simulations": report.simulations,
                "latency_ms": round(report.latency_ms, 1),
                "swap_ms": round(swap_ms, 2),
                "t_states": t_states,
                "error": report.error,
            },
        }

        # Pass 3: Grounded Narration with exposed thinking
        yield {"type": "status", "text": "Gemma 4 is explaining the verified result..."}
        narr_msgs = build_narration_prompt(user_prompt, spec, report, swap_ms)
        try:
            for ev, _ in self._stream_llm_pass(narr_msgs, pass_num=3, emit_content=True):
                if ev["type"] != "pass_end":
                    yield ev
        except Exception as exc:
            yield {"type": "content", "pass": 3, "delta": f"(Narration unavailable: {exc})"}

        yield {
            "type": "done",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }


class _ReuseServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _make_handler(app: QuintessaV4App) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path) -> None:
            if not path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "File not found"})
                return
            ctype, _ = mimetypes.guess_type(str(path))
            if path.suffix == ".js":
                ctype = "application/javascript; charset=utf-8"
            elif path.suffix == ".css":
                ctype = "text/css; charset=utf-8"
            elif path.suffix == ".html":
                ctype = "text/html; charset=utf-8"
            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send_file(_STATIC_DIR / "index.html")
                return
            if path.startswith("/static/"):
                rel = path[len("/static/"):]
                candidate = (_STATIC_DIR / rel).resolve()
                try:
                    candidate.relative_to(_STATIC_DIR.resolve())
                except ValueError:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden"})
                    return
                self._send_file(candidate)
                return
            if path.startswith("/api/session/"):
                session_id = path[len("/api/session/"):].strip()
                if not session_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing session_id"})
                    return
                proj = app.sessions.get(session_id)
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True, "project_state": serialize_project_state(session_id, proj)},
                )
                return
            if path == "/api/status":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "version": "v5.1",
                        "model": app.model,
                        "ollama": _check_ollama(app.ollama_url, app.model),
                        "active_cartridge": app.solver.cartridge.manifest.name,
                        "cartridges": _cartridge_inventory(),
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/swap":
                try:
                    body = self._read_json()
                    target = str(body.get("cartridge", "")).strip()
                    with app.lock:
                        name, ms = app.solver.swap_cartridge(target)
                    self._send_json(
                        HTTPStatus.OK,
                        {"ok": True, "cartridge": name, "swap_ms": round(ms, 2)},
                    )
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/session/reset":
                try:
                    body = self._read_json()
                    session_id = str(body.get("session_id", "default")).strip() or "default"
                    existed = app.sessions.reset(session_id)
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "ok": True,
                            "session_id": session_id,
                            "reset": existed,
                            "project_state": serialize_project_state(session_id, None),
                        },
                    )
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/chat/stream":
                try:
                    body = self._read_json()
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                message = str(body.get("message", "")).strip()
                if not message:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Empty message"})
                    return
                session_id = str(body.get("session_id", "default")).strip() or "default"
                compile_check = bool(body.get("compile_check", False))

                self.close_connection = True
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def _emit(ev: dict[str, Any]) -> None:
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                try:
                    with app.lock:
                        for ev in app.stream_prompt(
                            message,
                            session_id=session_id,
                            compile_check=compile_check,
                        ):
                            _emit(ev)
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as exc:
                    try:
                        _emit({"type": "error", "error": str(exc)})
                    except (BrokenPipeError, ConnectionResetError):
                        return
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})

    return Handler


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Quintessa v5.1 Chatbot Web UI")
    p.add_argument("--config", type=Path, default=Path("configs/v3_synthesis.yaml"))
    p.add_argument("--base-ckpt", type=Path, default=Path("checkpoints/v35_best.pt"))
    p.add_argument("--adapter-prefix", type=str, default=None)
    p.add_argument("--adapter-dir", type=Path, default=None)
    p.add_argument("--ollama-model", "--model", dest="model", type=str, default="quintessa-router:1.5b")
    p.add_argument("--ollama-url", type=str, default="http://localhost:11434")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--amp-dtype", choices=("auto", "bf16", "fp16", "none"), default="bf16")
    p.add_argument("--simulations", type=int, default=128)
    p.add_argument("--prior-temp", type=float, default=2.0)
    p.add_argument("--min-prior-prob", type=float, default=0.0)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=7862)
    p.add_argument("--no-browser", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    solver = LocalSolver(
        config_path=args.config,
        ckpt_path=args.base_ckpt,
        device=args.device,
        amp_dtype=args.amp_dtype,
        simulations=args.simulations,
        prior_temp=args.prior_temp,
        min_prior_prob=args.min_prior_prob,
        cartridge="python_core",
        adapter_prefix=args.adapter_prefix,
        adapter_dir=args.adapter_dir,
    )
    app = QuintessaV4App(
        solver=solver,
        model=args.model,
        ollama_url=args.ollama_url,
    )
    server = _ReuseServer((args.host, args.port), _make_handler(app))
    url = f"http://{args.host}:{server.server_address[1]}"
    print(f"Quintessa v4.2 Web UI listening on {url}")
    print(f"Ollama model: {args.model} | Device: {args.device} | Cartridges: {', '.join(list_cartridges())}")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Quintessa v4.2 Web UI...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
