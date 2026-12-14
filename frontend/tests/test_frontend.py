"""Offline CPU unit and HTTP/SSE tests for the Quintessa TUI frontend."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any, Iterator
import urllib.error
import urllib.request

import pytest
import torch
import yaml

from frontend.bridge_stream import StreamingGemmaQuintessaBridge
from frontend.inspector import inspect_quintessa_brain
from frontend.server import QuintessaAppContext, create_app_server
from interface.solver_api import QuintessaSolver
from model.heads import QuintessaSystemOne
from model.transformer import ModelConfig
from scripts.checkpoint import save_checkpoint_atomic


def _create_tiny_solver(tmp_path: Path) -> tuple[QuintessaSolver, Path, Path]:
    cfg_data = {
        "model": {
            "vocab_size": 43,
            "num_rules": 22,
            "d_model": 32,
            "n_heads": 2,
            "n_layers": 1,
            "d_ff": 64,
            "max_seq_len": 64,
            "max_depth": 16,
            "dropout": 0.0,
        },
        "search": {
            "num_simulations": 24,
            "c_puct": 1.5,
            "max_steps": 10,
        },
    }
    cfg_path = tmp_path / "v2_tiny.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    torch.manual_seed(0)
    model = QuintessaSystemOne(ModelConfig.from_yaml(cfg_path))
    ckpt_path = tmp_path / "tiny_v2.pt"
    save_checkpoint_atomic(ckpt_path, model=model, optimizer=None, epoch=0, global_step=0)
    solver = QuintessaSolver(config_path=cfg_path, ckpt_path=ckpt_path, device="cpu")
    return solver, cfg_path, ckpt_path


def test_inspect_quintessa_brain_ast_and_errors(tmp_path: Path) -> None:
    solver, _, _ = _create_tiny_solver(tmp_path)

    brain = inspect_quintessa_brain(solver, "t^2 * sin(k*t)", variables=["t"])
    assert brain.ok is True
    assert 0.0 <= brain.score_head <= 1.0
    assert brain.seq_len == len(brain.ast_nodes)
    assert brain.ast_nodes[0]["token"] == "<CLS>"
    assert any(m["original"] == "t" and m["canonical"] == "x" for m in brain.symbol_map)
    assert any(m["original"] == "k" and m["canonical"] == "p0" for m in brain.symbol_map)
    assert len(brain.rule_distribution) > 0
    assert len(brain.top_actions) > 0
    assert "\\sin" in brain.integrand_latex

    bad = inspect_quintessa_brain(solver, "", variables=["x"])
    assert bad.ok is False
    assert bad.error is not None


def test_streaming_bridge_emits_thinking_brain_and_tool_result(tmp_path: Path) -> None:
    solver, _, _ = _create_tiny_solver(tmp_path)
    seen_payloads: list[dict[str, Any]] = []

    def fake_stream(url: str, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        seen_payloads.append(payload)
        if len(seen_payloads) == 1:
            yield {"message": {"role": "assistant", "thinking": "Need solve_integral for "}}
            yield {"message": {"role": "assistant", "thinking": "2*t + 1 wrt t."}}
            yield {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "solve_integral",
                                "arguments": {"integrand": "2*t + 1", "variables": ["t"]},
                            }
                        }
                    ],
                },
                "done": True,
                "prompt_eval_count": 20,
                "eval_count": 12,
                "eval_duration": 100_000_000,
            }
        else:
            yield {"message": {"role": "assistant", "thinking": "Format LaTeX cleanly."}}
            yield {"message": {"role": "assistant", "content": "Result: $t^2 + t + C$"}}
            yield {
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "prompt_eval_count": 30,
                "eval_count": 10,
                "eval_duration": 100_000_000,
            }

    bridge = StreamingGemmaQuintessaBridge(
        solver=solver,
        model="gemma4:e4b-it-qat",
        http_stream_fn=fake_stream,
    )
    events = list(bridge.stream_chat("Integrate 2t + 1 wrt t"))

    assert seen_payloads[0]["think"] is True
    assert seen_payloads[0]["stream"] is True

    types = [e["type"] for e in events]
    assert "thinking" in types
    assert "tool_call" in types
    assert "quintessa_brain" in types
    assert "tool_result" in types
    assert types[-1] == "done"

    done_ev = events[-1]
    assert "t^2 + t + C" in done_ev["reply"]
    assert "Need solve_integral" in done_ev["thinking"]
    assert done_ev["solve_responses"][0]["solved"] is True
    assert done_ev["solve_responses"][0]["verified"] is True


def test_http_server_routes_and_sse_stream(tmp_path: Path) -> None:
    solver, cfg_path, ckpt_path = _create_tiny_solver(tmp_path)

    def fake_stream(url: str, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        yield {"message": {"role": "assistant", "thinking": "Direct reply."}}
        yield {"message": {"role": "assistant", "content": "Hello $$x^2$$"}, "done": True}

    bridge = StreamingGemmaQuintessaBridge(
        solver=solver,
        model="gemma4:e4b-it-qat",
        http_stream_fn=fake_stream,
    )
    ctx = QuintessaAppContext(
        solver=solver,
        bridge=bridge,
        config_path=cfg_path,
        ckpt_path=ckpt_path,
    )
    server = create_app_server(ctx, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. Static HTML / CSS / JS
        with opener.open(f"{base}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "QUINTESSA-4 CENTRAL" in html

        with opener.open(f"{base}/static/app.js") as resp:
            assert resp.status == 200

        # 2. Path traversal guard
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            opener.open(f"{base}/static/../server.py")
        assert exc_info.value.code == 403

        # 3. Direct /api/solve
        req = urllib.request.Request(
            f"{base}/api/solve",
            data=json.dumps({"integrand": "2*x + 1", "variables": ["x"]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            assert data["brain"]["ok"] is True
            assert data["result"]["solved"] is True
            assert data["result"]["verified"] is True

        # 4. SSE /api/chat/stream
        chat_req = urllib.request.Request(
            f"{base}/api/chat/stream",
            data=json.dumps({"message": "hi"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(chat_req, timeout=5) as resp:
            raw_sse = resp.read().decode("utf-8")
            assert '"type": "thinking"' in raw_sse
            assert '"type": "done"' in raw_sse
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
