"""Offline CPU unit tests for scripts/web_server.py."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest

from cartridges.registry import get_manifest
from scripts.ollama_bridge import OllamaBridge
from scripts.solve_local import SolveReport
from scripts.web_server import WebServerState, create_web_server


class _DummyCart:
    def __init__(self, name: str) -> None:
        self.manifest = get_manifest(name)


class _DummySolver:
    def __init__(self) -> None:
        self.cartridge = _DummyCart("python_core")
        self.swaps: list[str] = []

    def swap_cartridge(self, name: str, adapter_path=None) -> tuple[str, float]:
        self.cartridge = _DummyCart(name)
        self.swaps.append(name)
        return name, 1.5

    def solve(self, raw_io: str) -> SolveReport:
        if self.cartridge.manifest.name == "atmega328p":
            return SolveReport(
                True,
                "#include <avr/io.h>\n\nvoid avr_init(void) {\n    DDRB |= (1 << PB5);\n}",
                1,
                1,
                2,
                30.0,
            )
        return SolveReport(
            True,
            "def solve(VAR_0):\n    results = []\n    for item in VAR_0:\n        if item % 2 == 0:\n            results.append(item)\n    return results",
            2,
            2,
            18,
            40.0,
        )


def test_web_server_endpoints_and_cors() -> None:
    solver = _DummySolver()
    responses = iter(
        [
            json.dumps(
                {
                    "cartridge": "atmega328p",
                    "io_spec": {"registers": {"DDRB": 32}},
                }
            ),
            "Configured PB5 as output.",
        ]
    )
    bridge = OllamaBridge(
        solver=solver,  # type: ignore[arg-type]
        chat_fn=lambda _msgs: next(responses),
        output_fn=lambda _s: None,
    )
    srv = create_web_server(WebServerState(solver, bridge), host="127.0.0.1", port=0)  # type: ignore[arg-type]
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. GET /api/cartridges
        with opener.open(f"{base}/api/cartridges", timeout=5) as resp:
            assert resp.status == 200
            assert "Access-Control-Allow-Origin" in resp.headers
            data = json.loads(resp.read().decode("utf-8"))
            names = [c["name"] for c in data["cartridges"]]
            for expected in ("python_core", "python_algo", "intel_8080", "atmega328p"):
                assert expected in names
            assert data["active_cartridge"] == "python_core"

        # 2. POST /api/swap
        swap_req = urllib.request.Request(
            f"{base}/api/swap",
            data=json.dumps({"cartridge": "atmega328p"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(swap_req, timeout=5) as resp:
            sw = json.loads(resp.read().decode("utf-8"))
            assert sw["cartridge"] == "atmega328p"
            assert sw["swap_ms"] == pytest.approx(1.5)

        # 3. POST /api/solve (prompt mode -> OllamaBridge)
        solve_prompt_req = urllib.request.Request(
            f"{base}/api/solve",
            data=json.dumps({"prompt": "Set PB5 as output"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(solve_prompt_req, timeout=5) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            assert res["cartridge"] == "atmega328p"
            assert res["verified"] is True
            assert res["passed"] == 1 and res["total"] == 1
            assert "void avr_init(void)" in res["code"]
            assert res["explanation"] == "Configured PB5 as output."

        # 4. POST /api/solve (direct spec mode -> LocalSolver)
        solve_direct_req = urllib.request.Request(
            f"{base}/api/solve",
            data=json.dumps(
                {
                    "cartridge": "python_core",
                    "io_spec": [[[1, 2, 3], [2]], [[], []]],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(solve_direct_req, timeout=5) as resp:
            res2 = json.loads(resp.read().decode("utf-8"))
            assert res2["cartridge"] == "python_core"
            assert res2["verified"] is True
            assert res2["sims"] == 18

        # 5. Static index.html serving + path traversal guard
        with opener.open(f"{base}/", timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "QUINTESSA" in html
            assert "atmega328p" in html

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            opener.open(f"{base}/static/../server.py", timeout=5)
        assert exc_info.value.code == 403
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2)


def test_arduino_session_store_and_reset_endpoints() -> None:
    from cartridges.arduino_project.state import ProjectState
    from scripts.web_server import ArduinoSessionStore, serialize_project_state

    store = ArduinoSessionStore()
    assert store.get("s1") is None
    empty = serialize_project_state("s1", None)
    assert empty["turn"] == 0 and empty["occupied_pins"] == {} and empty["includes"] == []

    st = ProjectState(
        board="arduino:avr:uno",
        includes=("DHT.h",),
        occupied_pins=(("D13", "LED_OUT"), ("D2", "DHT_DATA")),
        turn=2,
    )
    store.set("s1", st)
    ser = serialize_project_state("s1", store.get("s1"), compiled=None)
    assert ser["turn"] == 2
    assert ser["occupied_pins"] == {"D13": "LED_OUT", "D2": "DHT_DATA"}
    assert ser["includes"] == ["DHT.h"]
    assert ser["compiled"] is None

    assert store.reset("s1") is True
    assert store.reset("s1") is False
    assert store.get("s1") is None


def test_v5_adapter_prefix_resolution_ignores_legacy_defaults(tmp_path: Path) -> None:
    from cartridges.registry import load_cartridge
    from model.adapter import CartridgeAdapter, save_adapter
    from scripts.solve_local import LocalSolver

    # Build a fake v5 adapter dir containing only v5_arduino_project.pt
    v5_dir = tmp_path / "adapters"
    v5_dir.mkdir()
    adapter = CartridgeAdapter(
        vocab_size=77, num_rules=16, d_model=32, n_layers=1, d_ff=64, rank=4, alpha=8.0, cartridge_name="arduino_project"
    )
    save_adapter(adapter, v5_dir / "v5_arduino_project.pt")

    dummy = object.__new__(LocalSolver)
    dummy.adapter_prefix = "v5_"
    dummy.adapter_dir = v5_dir
    dummy._is_adapter_cache = {}

    ard_cart = load_cartridge("arduino_project")
    resolved = LocalSolver._resolve_adapter_path(dummy, ard_cart)
    assert resolved == str(v5_dir / "v5_arduino_project.pt")

    # Cartridge without a v5_ file must return None (NOT fall back to legacy 30M default_adapter_path)
    avr_cart = load_cartridge("atmega328p")
    assert LocalSolver._resolve_adapter_path(dummy, avr_cart) is None
