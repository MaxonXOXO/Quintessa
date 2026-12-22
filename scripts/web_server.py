"""Lightweight stdlib HTTP API server for Quintessa v4.3 (4 cartridges + Ollama bridge).

Exposes:
  - GET  /api/cartridges   (auto-discovered manifests + active cartridge + adapter presence)
  - POST /api/swap         ({"cartridge": "<name>"} -> {"cartridge", "swap_ms"})
  - POST /api/solve        ({"prompt": "..."} OR {"cartridge": "...", "io_spec": ...})
  - Static file serving for frontend_v4/static/ with localhost CORS headers.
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
from typing import Any, Sequence
from urllib.parse import urlparse
import webbrowser

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cartridges.registry import get_manifest, list_cartridges
from scripts.ollama_bridge import OllamaBridge
from scripts.solve_local import LocalSolver

_FRONTEND_STATIC_DIR = _REPO_ROOT / "frontend_v4" / "static"


class WebServerState:
    """Thread-safe container holding one warm LocalSolver + OllamaBridge instance."""

    def __init__(self, solver: LocalSolver, bridge: OllamaBridge) -> None:
        self.solver = solver
        self.bridge = bridge
        self.lock = threading.Lock()


class _ReuseHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _build_cartridge_list(active_name: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for name in list_cartridges():
        m = get_manifest(name)
        adapter_path = m.default_adapter_path
        adapter_present = bool(adapter_path and Path(adapter_path).is_file())
        items.append(
            {
                "name": m.name,
                "version": m.version,
                "vocab_size": m.vocab_size,
                "num_rules": m.num_rules,
                "max_seq_len": m.max_seq_len,
                "description": m.description,
                "default_adapter_path": adapter_path,
                "adapter_present": adapter_present,
                "active": m.name == active_name,
            }
        )
    return items


def _make_handler(state: WebServerState) -> type[BaseHTTPRequestHandler]:
    class QuintessaAPIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _add_cors(self) -> None:
            origin = self.headers.get("Origin", "")
            if origin.startswith(("http://localhost", "http://127.0.0.1")):
                self.send_header("Access-Control-Allow-Origin", origin)
            else:
                self.send_header("Access-Control-Allow-Origin", "http://127.0.0.1")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self._add_cors()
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
            self._add_cors()
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            parsed = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("Request body must be a JSON object")
            return parsed

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._add_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send_file(_FRONTEND_STATIC_DIR / "index.html")
                return
            if path.startswith("/static/"):
                rel = path[len("/static/"):]
                candidate = (_FRONTEND_STATIC_DIR / rel).resolve()
                try:
                    candidate.relative_to(_FRONTEND_STATIC_DIR.resolve())
                except ValueError:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden"})
                    return
                self._send_file(candidate)
                return
            if path == "/api/cartridges":
                with state.lock:
                    active = state.solver.cartridge.manifest.name
                    cartridges = _build_cartridge_list(active)
                self._send_json(
                    HTTPStatus.OK,
                    {"active_cartridge": active, "cartridges": cartridges},
                )
                return
            if path == "/api/status":
                with state.lock:
                    active = state.solver.cartridge.manifest.name
                    cartridges = _build_cartridge_list(active)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "version": "v4.3",
                        "model": state.bridge.model,
                        "active_cartridge": active,
                        "cartridges": cartridges,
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
                    if not target:
                        raise ValueError("Missing 'cartridge' field")
                    with state.lock:
                        name, ms = state.solver.swap_cartridge(target)
                    self._send_json(
                        HTTPStatus.OK,
                        {"cartridge": name, "swap_ms": round(ms, 2)},
                    )
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/solve":
                try:
                    body = self._read_json()
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return

                # Mode 1: Natural-language prompt routed through OllamaBridge
                if "prompt" in body and str(body["prompt"]).strip():
                    prompt = str(body["prompt"]).strip()
                    with state.lock:
                        res = state.bridge.run_prompt(prompt)
                    if res.error:
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": res.error, "explanation": res.narration},
                        )
                        return
                    if res.rejected or res.spec is None:
                        self._send_json(
                            HTTPStatus.OK,
                            {
                                "cartridge": "none",
                                "extracted_spec": {"cartridge": "none", "reason": res.narration},
                                "swap_ms": None,
                                "code": None,
                                "verified": False,
                                "passed": 0,
                                "total": 0,
                                "sims": 0,
                                "latency_ms": 0.0,
                                "explanation": res.narration,
                            },
                        )
                        return
                    rep = res.report
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "cartridge": res.spec.cartridge,
                            "extracted_spec": {
                                "cartridge": res.spec.cartridge,
                                "io_spec": res.spec.io_spec,
                                "fn_name": res.spec.fn_name,
                                "arg_name": res.spec.arg_name,
                                "arg_names": list(res.spec.arg_names),
                                "arg_types": list(res.spec.arg_types),
                                "return_type": res.spec.return_type,
                            },
                            "swap_ms": round(res.swap_ms, 2) if res.swap_ms is not None else 0.0,
                            "code": rep.code if rep else None,
                            "verified": bool(rep.solved) if rep else False,
                            "passed": rep.passed if rep else 0,
                            "total": rep.total if rep else 0,
                            "sims": rep.simulations if rep else 0,
                            "latency_ms": round(rep.latency_ms, 1) if rep else 0.0,
                            "explanation": res.narration,
                        },
                    )
                    return

                # Mode 2: Direct spec routed through LocalSolver
                if "cartridge" in body and "io_spec" in body:
                    target = str(body["cartridge"]).strip()
                    io_spec = body["io_spec"]
                    raw_io = io_spec if isinstance(io_spec, str) else json.dumps(io_spec)
                    try:
                        with state.lock:
                            name, swap_ms = state.solver.swap_cartridge(target)
                            rep = state.solver.solve(raw_io)
                    except Exception as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                        return
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "cartridge": name,
                            "extracted_spec": {"cartridge": name, "io_spec": io_spec},
                            "swap_ms": round(swap_ms, 2),
                            "code": rep.code,
                            "verified": bool(rep.solved),
                            "passed": rep.passed,
                            "total": rep.total,
                            "sims": rep.simulations,
                            "latency_ms": round(rep.latency_ms, 1),
                            "explanation": (
                                f"Verified on {name} ({rep.passed}/{rep.total})."
                                if rep.solved
                                else (rep.error or "No verified solution found.")
                            ),
                        },
                    )
                    return

                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Provide either 'prompt' or ('cartridge' and 'io_spec')"},
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})

    return QuintessaAPIHandler


def create_web_server(
    state: WebServerState,
    host: str = "127.0.0.1",
    port: int = 7860,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer bound to host:port."""
    return _ReuseHTTPServer((host, port), _make_handler(state))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Quintessa v4.3 Local Web API Server")
    p.add_argument("--config", type=Path, default=Path("configs/v3_synthesis.yaml"))
    p.add_argument("--base-ckpt", type=Path, default=Path("checkpoints/v35_best.pt"))
    p.add_argument("--model", type=str, default="gemma4:e4b-it-qat")
    p.add_argument("--ollama-url", type=str, default="http://localhost:11434")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--amp-dtype", choices=("auto", "bf16", "fp16", "none"), default="bf16")
    p.add_argument("--simulations", type=int, default=128)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--no-browser", action="store_true")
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
        show_spec=False,
    )
    server = create_web_server(WebServerState(solver, bridge), host=args.host, port=args.port)
    url = f"http://{args.host}:{server.server_address[1]}"
    print(f"Quintessa v4.3 API & Web UI listening on {url}")
    print(f"Cartridges: {', '.join(list_cartridges())} | Model: {args.model}")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Quintessa Web Server...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
