"""Lightweight local HTTP + SSE server for the Quintessa TUI web frontend."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import sys
import threading
from typing import Any, Sequence
from urllib.parse import urlparse
import webbrowser

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from frontend.bridge_stream import StreamingGemmaQuintessaBridge, check_ollama_health
from frontend.inspector import get_model_metadata, inspect_quintessa_brain
from interface.solver_api import QuintessaSolver

_STATIC_DIR = Path(__file__).resolve().parent / "static"


class QuintessaAppContext:
    """Shared thread-safe runtime state for the TUI HTTP server."""

    def __init__(
        self,
        solver: QuintessaSolver,
        bridge: StreamingGemmaQuintessaBridge,
        config_path: str | Path,
        ckpt_path: str | Path,
    ) -> None:
        self.solver = solver
        self.bridge = bridge
        self.config_path = str(config_path)
        self.ckpt_path = str(ckpt_path)
        self.lock = threading.Lock()


class _ReuseThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _make_handler(ctx: QuintessaAppContext) -> type[BaseHTTPRequestHandler]:
    class TUIRequestHandler(BaseHTTPRequestHandler):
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

        def _send_file(self, file_path: Path) -> None:
            if not file_path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "File not found"})
                return
            content_type, _ = mimetypes.guess_type(str(file_path))
            if file_path.suffix == ".js":
                content_type = "application/javascript"
            elif file_path.suffix == ".css":
                content_type = "text/css"
            elif file_path.suffix == ".html":
                content_type = "text/html"
            data = file_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header(
                "Content-Type", f"{content_type or 'application/octet-stream'}; charset=utf-8"
            )
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object")
            return parsed

        def do_GET(self) -> None:
            parsed_path = urlparse(self.path).path
            if parsed_path == "/" or parsed_path == "/index.html":
                self._send_file(_STATIC_DIR / "index.html")
                return

            if parsed_path.startswith("/static/"):
                rel = parsed_path[len("/static/"):]
                candidate = (_STATIC_DIR / rel).resolve()
                try:
                    candidate.relative_to(_STATIC_DIR.resolve())
                except ValueError:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden"})
                    return
                self._send_file(candidate)
                return

            if parsed_path == "/api/status":
                ollama = check_ollama_health(ctx.bridge.ollama_url, ctx.bridge.model)
                meta = get_model_metadata(ctx.solver)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "gemma_model": ctx.bridge.model,
                        "ollama": ollama,
                        "config_path": ctx.config_path,
                        "ckpt_path": ctx.ckpt_path,
                        "quintessa": meta,
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {parsed_path}"})

        def do_POST(self) -> None:
            parsed_path = urlparse(self.path).path

            if parsed_path == "/api/solve":
                try:
                    body = self._read_json_body()
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return

                integrand = str(body.get("integrand", ""))
                raw_vars = body.get("variables")
                if isinstance(raw_vars, str):
                    variables: list[str] | None = [v.strip() for v in raw_vars.split(",") if v.strip()]
                elif isinstance(raw_vars, list):
                    variables = [str(v).strip() for v in raw_vars if str(v).strip()]
                else:
                    variables = None

                with ctx.lock:
                    brain = inspect_quintessa_brain(ctx.solver, integrand, variables=variables)
                    result = ctx.solver.solve(integrand, variables=variables)

                self._send_json(
                    HTTPStatus.OK,
                    {"brain": brain.to_dict(), "result": result.to_dict()},
                )
                return

            if parsed_path == "/api/chat/stream":
                try:
                    body = self._read_json_body()
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return

                message = str(body.get("message", "")).strip()
                if not message:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "message must be non-empty"})
                    return
                history = body.get("history")
                if history is not None and not isinstance(history, list):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "history must be a list"})
                    return

                self.close_connection = True
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def _emit(event_obj: dict[str, Any]) -> None:
                    line = f"data: {json.dumps(event_obj)}\n\n".encode("utf-8")
                    self.wfile.write(line)
                    self.wfile.flush()

                try:
                    with ctx.lock:
                        for ev in ctx.bridge.stream_chat(message, history=history):
                            _emit(ev)
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as exc:
                    print(f"[Server Error] {exc}", file=sys.stderr, flush=True)
                    try:
                        _emit({"type": "error", "error": str(exc)})
                    except (BrokenPipeError, ConnectionResetError):
                        return
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {parsed_path}"})

    return TUIRequestHandler


def create_app_server(
    ctx: QuintessaAppContext,
    host: str = "127.0.0.1",
    port: int = 7860,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer bound to host:port."""
    handler_cls = _make_handler(ctx)
    return _ReuseThreadingHTTPServer((host, port), handler_cls)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quintessa + Gemma 4 TUI Web Console"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/v2_integration.yaml"))
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/v2_best.pt"))
    parser.add_argument("--model", type=str, default="gemma4:e4b-it-qat")
    parser.add_argument(
        "--ollama-url", type=str, default="http://localhost:11434/api/chat"
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--simulations", type=int, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    solver = QuintessaSolver(
        config_path=args.config,
        ckpt_path=args.ckpt,
        device=args.device,
        num_simulations=args.simulations,
    )
    bridge = StreamingGemmaQuintessaBridge(
        solver=solver,
        model=args.model,
        ollama_url=args.ollama_url,
    )
    ctx = QuintessaAppContext(
        solver=solver,
        bridge=bridge,
        config_path=args.config,
        ckpt_path=args.ckpt,
    )
    server = create_app_server(ctx, host=args.host, port=args.port)
    url = f"http://{args.host}:{server.server_address[1]}"
    print(f"Quintessa TUI Console listening on {url}")
    print(f"Model: {args.model} | Checkpoint: {args.ckpt} | Device: {args.device}")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Quintessa TUI Console...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
