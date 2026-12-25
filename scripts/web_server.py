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
from scripts.ollama_bridge import OllamaBridge, format_session_context
from scripts.solve_local import LocalSolver
from search.mcts import MCTS

_FRONTEND_STATIC_DIR = _REPO_ROOT / "frontend_v4" / "static"


class ArduinoSessionStore:
    """Thread-safe in-memory store mapping session_id -> ProjectState."""

    def __init__(self) -> None:
        self._sessions: dict[str, Any] = {}
        self._lock = threading.Lock()

    def get(self, session_id: str) -> Any | None:
        with self._lock:
            return self._sessions.get(session_id)

    def set(self, session_id: str, project_state: Any) -> None:
        with self._lock:
            self._sessions[session_id] = project_state

    def reset(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None


def serialize_project_state(
    session_id: str,
    project_state: Any | None,
    *,
    compiled: bool | None = None,
    compile_stderr: str | None = None,
) -> dict[str, Any]:
    """Serialize a ProjectState into the compact JSON payload for the Web UI."""
    if project_state is None:
        return {
            "session_id": session_id,
            "turn": 0,
            "board": "arduino:avr:uno",
            "occupied_pins": {},
            "includes": [],
            "compiled": compiled,
            "compile_stderr": compile_stderr,
        }
    return {
        "session_id": session_id,
        "turn": int(project_state.turn),
        "board": str(project_state.board),
        "occupied_pins": dict(project_state.occupied_map),
        "includes": list(project_state.includes),
        "compiled": compiled,
        "compile_stderr": compile_stderr,
    }


def solve_arduino_session_turn(
    solver: LocalSolver,
    sessions: ArduinoSessionStore,
    session_id: str,
    raw_spec: str | dict[str, Any],
    *,
    reset_project: bool = False,
    compile_check: bool = False,
) -> tuple[dict[str, Any], Any | None]:
    """Run one stateful arduino_project turn, updating session ONLY if verified."""
    from dataclasses import replace

    if reset_project:
        sessions.reset(session_id)

    prev_state = sessions.get(session_id)
    solver.swap_cartridge("arduino_project")
    cart = solver.cartridge
    raw_text = raw_spec if isinstance(raw_spec, str) else json.dumps(raw_spec)
    spec = cart.parse_spec(raw_text)

    if prev_state is not None:
        root = cart.next_turn(prev_state, spec)  # type: ignore[attr-defined]
    else:
        root = cart.initial_state(spec)

    cart_max_steps = int(getattr(cart, "max_steps", 0) or 0)
    effective_max_steps = max(solver.search_cfg.max_steps, cart_max_steps)
    if hasattr(root, "max_steps") and getattr(root, "max_steps") != effective_max_steps:
        root = replace(root, max_steps=effective_max_steps)
    active_cfg = (
        replace(solver.search_cfg, max_steps=effective_max_steps)
        if effective_max_steps != solver.search_cfg.max_steps
        else solver.search_cfg
    )

    import time

    t0 = time.perf_counter()
    searcher = MCTS(
        evaluator=solver.model.predict_state,
        config=active_cfg,
        seed=solver.seed,
        prior_temp=solver.prior_temp,
        min_prior_prob=solver.min_prior_prob,
        rollout_depth=solver.rollout_depth,
        rollout_temp=solver.rollout_temp,
    )
    res = searcher.search_batch(
        [root],
        num_simulations=solver.search_cfg.num_simulations,
        batch_predict_fn=solver._batch_predict,
        add_dirichlet_noise=solver.add_dirichlet_noise,
    )[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    # Check if pin_overrides already conflict with prior occupied pins
    conflict_err: str | None = None
    if prev_state is not None and getattr(spec, "pin_overrides", ()):
        from cartridges.arduino_project.boards import check_pin_allocation

        for role, pin in spec.pin_overrides:
            err = check_pin_allocation(prev_state.board, prev_state.occupied_map, pin, role)
            if err is not None:
                conflict_err = err
                break

    if conflict_err is not None:
        return (
            {
                "solved": False,
                "code": None,
                "passed": 0,
                "total": 1,
                "sims": res.simulations_run,
                "latency_ms": round(latency_ms, 1),
                "error": conflict_err,
                "project_state": serialize_project_state(session_id, prev_state),
            },
            prev_state,
        )

    if res.final_state is not None:
        v = cart.verify(res.final_state, spec, compile_check=compile_check)  # type: ignore[call-arg]
        compiled = getattr(v, "compiled", None)
        compile_stderr = getattr(v, "compile_stderr", None)
        if v.solved:
            sessions.set(session_id, res.final_state)
            return (
                {
                    "solved": True,
                    "code": cart.render(res.final_state),
                    "passed": v.passed,
                    "total": v.total,
                    "sims": res.simulations_run,
                    "latency_ms": round(latency_ms, 1),
                    "error": None,
                    "project_state": serialize_project_state(
                        session_id,
                        res.final_state,
                        compiled=compiled,
                        compile_stderr=compile_stderr,
                    ),
                },
                res.final_state,
            )
        return (
            {
                "solved": False,
                "code": cart.render(res.final_state),
                "passed": v.passed,
                "total": v.total,
                "sims": res.simulations_run,
                "latency_ms": round(latency_ms, 1),
                "error": v.error or "Verification failed; prior project state preserved.",
                "project_state": serialize_project_state(
                    session_id,
                    prev_state,
                    compiled=compiled,
                    compile_stderr=compile_stderr,
                ),
            },
            prev_state,
        )

    return (
        {
            "solved": False,
            "code": None,
            "passed": 0,
            "total": 1,
            "sims": res.simulations_run,
            "latency_ms": round(latency_ms, 1),
            "error": "No verified Arduino edit found within search budget; prior state preserved.",
            "project_state": serialize_project_state(session_id, prev_state),
        },
        prev_state,
    )


class WebServerState:
    """Thread-safe container holding one warm LocalSolver + OllamaBridge instance."""

    def __init__(self, solver: LocalSolver, bridge: OllamaBridge) -> None:
        self.solver = solver
        self.bridge = bridge
        self.sessions = ArduinoSessionStore()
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
            if path.startswith("/api/session/"):
                session_id = path[len("/api/session/"):].strip()
                if not session_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing session_id"})
                    return
                proj = state.sessions.get(session_id)
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True, "project_state": serialize_project_state(session_id, proj)},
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
                        "version": "v5.1",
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

            if path == "/api/session/reset":
                try:
                    body = self._read_json()
                    session_id = str(body.get("session_id", "default")).strip() or "default"
                    existed = state.sessions.reset(session_id)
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

            if path == "/api/solve":
                try:
                    body = self._read_json()
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return

                session_id = str(body.get("session_id", "default")).strip() or "default"
                compile_check = bool(body.get("compile_check", False))
                reset_project = bool(body.get("reset_project", False))

                # Mode 1: Natural-language prompt routed through OllamaBridge
                if "prompt" in body and str(body["prompt"]).strip():
                    prompt = str(body["prompt"]).strip()
                    active_proj = state.sessions.get(session_id)
                    routed_prompt = prompt
                    if active_proj is not None:
                        routed_prompt = f"{format_session_context(active_proj)}\nUser: {prompt}"
                    with state.lock:
                        res = state.bridge.run_prompt(routed_prompt)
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
                            if target == "arduino_project":
                                name, swap_ms = state.solver.swap_cartridge(target)
                                turn_res, _new_state = solve_arduino_session_turn(
                                    state.solver,
                                    state.sessions,
                                    session_id,
                                    io_spec,
                                    reset_project=reset_project,
                                    compile_check=compile_check,
                                )
                                self._send_json(
                                    HTTPStatus.OK,
                                    {
                                        "cartridge": name,
                                        "extracted_spec": {"cartridge": name, "io_spec": io_spec},
                                        "swap_ms": round(swap_ms, 2),
                                        "code": turn_res["code"],
                                        "verified": bool(turn_res["solved"]),
                                        "passed": turn_res["passed"],
                                        "total": turn_res["total"],
                                        "sims": turn_res["sims"],
                                        "latency_ms": turn_res["latency_ms"],
                                        "explanation": (
                                            f"Verified on {name} ({turn_res['passed']}/{turn_res['total']})."
                                            if turn_res["solved"]
                                            else (turn_res["error"] or "No verified solution found.")
                                        ),
                                        "project_state": turn_res["project_state"],
                                    },
                                )
                                return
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
    p = argparse.ArgumentParser(description="Quintessa v5.1 Local Web API Server")
    p.add_argument("--config", type=Path, default=Path("configs/v3_synthesis.yaml"))
    p.add_argument("--base-ckpt", type=Path, default=Path("checkpoints/v35_best.pt"))
    p.add_argument("--adapter-prefix", type=str, default=None)
    p.add_argument("--adapter-dir", type=Path, default=None)
    p.add_argument("--ollama-model", "--model", dest="model", type=str, default="quintessa-router:1.5b")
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
        adapter_prefix=args.adapter_prefix,
        adapter_dir=args.adapter_dir,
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
