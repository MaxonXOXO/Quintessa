"""Offline CPU tests for interface/solver_api.py and interface/gemma_bridge.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import sympy as sp
import torch
import yaml

from interface.gemma_bridge import GemmaQuintessaBridge, SOLVE_INTEGRAL_TOOL
from interface.solver_api import (
    ProofStep,
    QuintessaSolver,
    SolveResponse,
    main as solver_main,
)
from model.heads import QuintessaSystemOne
from model.transformer import ModelConfig
from scripts.checkpoint import save_checkpoint_atomic


def _create_tiny_solver_artifacts(tmp_path: Path) -> tuple[Path, Path]:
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
    return cfg_path, ckpt_path


def test_quintessa_solver_single_param_double_and_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path, ckpt_path = _create_tiny_solver_artifacts(tmp_path)
    solver = QuintessaSolver(config_path=cfg_path, ckpt_path=ckpt_path, device="cpu")

    # 1. Single-variable arbitrary symbol ("2*t + 1", ["t"])
    res_t = solver.solve("2*t + 1", variables=["t"])
    assert isinstance(res_t, SolveResponse)
    assert res_t.solved is True
    assert res_t.verified is True
    assert res_t.variables == ["t"]
    assert res_t.antiderivative is not None
    assert res_t.latex is not None
    assert res_t.error is None
    assert len(res_t.steps) >= 1
    assert all(isinstance(s, ProofStep) for s in res_t.steps)
    assert "t" in res_t.antiderivative
    assert sp.simplify(sp.diff(sp.sympify(res_t.antiderivative), sp.Symbol("t")) - (2 * sp.Symbol("t") + 1)) == 0

    # Serialization round-trip
    as_dict = res_t.to_dict()
    assert json.loads(res_t.to_json()) == as_dict

    # Syntax normalization (^ -> **, ln( -> log() and default variable ["x"]
    res_pow = solver.solve("x^2")
    assert res_pow.solved is True and res_pow.verified is True
    assert res_pow.variables == ["x"]
    assert sp.simplify(sp.sympify(res_pow.antiderivative) - sp.Symbol("x") ** 3 / 3) == 0

    # 2. Symbolic parameter ("k * t", ["t"])
    res_param = solver.solve("k * t", variables=["t"])
    assert res_param.solved is True
    assert res_param.verified is True
    assert res_param.antiderivative is not None
    t, k = sp.symbols("t k")
    assert sp.simplify(sp.diff(sp.sympify(res_param.antiderivative), t) - k * t) == 0
    assert any("k" in step.expr and "t" in step.expr for step in res_param.steps)

    # 3. Double integral ("x * y", ["x", "y"])
    res_dbl = solver.solve("x * y", variables=["x", "y"])
    assert res_dbl.solved is True
    assert res_dbl.verified is True
    assert res_dbl.variables == ["x", "y"]
    assert res_dbl.antiderivative is not None
    assert len(res_dbl.steps) >= 2
    x, y = sp.symbols("x y")
    assert sp.simplify(sp.diff(sp.sympify(res_dbl.antiderivative), y, x) - x * y) == 0

    # 4. Graceful failure on invalid syntax / empty / invalid var / too many params
    bad_syntax = solver.solve("2*t +", variables=["t"])
    assert bad_syntax.solved is False and bad_syntax.verified is False and bad_syntax.error is not None

    bad_empty = solver.solve("   ", variables=["x"])
    assert bad_empty.solved is False and bad_empty.error is not None

    bad_var = solver.solve("x", variables=["not-valid"])
    assert bad_var.solved is False and bad_var.error is not None

    too_many_params = solver.solve("a*x**2 + b*x + c", variables=["x"])
    assert too_many_params.solved is False and too_many_params.verified is False
    assert too_many_params.error is not None

    # 5. CLI smoke check
    solver_main(
        [
            "--config",
            str(cfg_path),
            "--ckpt",
            str(ckpt_path),
            "--integrand",
            "k * t",
            "--vars",
            "t",
        ]
    )
    out = capsys.readouterr().out
    assert "Antiderivative:" in out
    assert "Proof Trace:" in out


def test_gemma_quintessa_bridge_offline_tool_loop(tmp_path: Path) -> None:
    cfg_path, ckpt_path = _create_tiny_solver_artifacts(tmp_path)
    solver = QuintessaSolver(config_path=cfg_path, ckpt_path=ckpt_path, device="cpu")

    seen_requests: list[tuple[str, dict[str, Any]]] = []

    def _mock_http_post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
        # Deep-copy messages snapshot at call time to assert exact payload structure
        seen_requests.append((url, json.loads(json.dumps(payload))))
        if len(seen_requests) == 1:
            return {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "solve_integral",
                                "arguments": {"integrand": "k * t", "variables": ["t"]},
                            }
                        }
                    ],
                }
            }
        tool_payload = json.loads(payload["messages"][-1]["content"])
        return {
            "message": {
                "role": "assistant",
                "content": f"Verified antiderivative: {tool_payload['antiderivative']}",
            }
        }

    bridge = GemmaQuintessaBridge(
        solver=solver,
        model="gemma4:e4b",
        ollama_url="http://localhost:11434/api/chat",
        http_post_fn=_mock_http_post,
    )

    reply, history, solve_responses = bridge.chat("Integrate k*t with respect to t.")

    assert len(seen_requests) == 2
    assert len(solve_responses) == 1
    assert solve_responses[0].solved is True
    assert solve_responses[0].verified is True

    # Validate Ollama /api/chat payload schema on both requests
    for url, req_payload in seen_requests:
        assert url == "http://localhost:11434/api/chat"
        assert req_payload["model"] == "gemma4:e4b"
        assert req_payload["tools"] == [SOLVE_INTEGRAL_TOOL]
        assert req_payload["stream"] is False
        assert req_payload["think"] is False
        assert req_payload["messages"][0]["role"] == "system"

    # Turn 2 must include assistant tool_calls + role: "tool" message
    turn2_msgs = seen_requests[1][1]["messages"]
    assert turn2_msgs[-2]["role"] == "assistant"
    assert turn2_msgs[-1]["role"] == "tool"
    assert turn2_msgs[-1]["tool_name"] == "solve_integral"
    tool_json = json.loads(turn2_msgs[-1]["content"])
    assert tool_json["solved"] is True
    assert tool_json["verified"] is True
    assert tool_json["variables"] == ["t"]

    assert "Verified antiderivative:" in reply
    assert history[-1]["role"] == "assistant"
