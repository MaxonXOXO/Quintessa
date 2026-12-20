"""Smoke tests for scripts/solve_local.py."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from env_code.rules import CodeRuleID
from env_code.tokenizer import CODE_VOCAB
from model.heads import QuintessaSystemOne
from model.transformer import ModelConfig
from scripts.checkpoint import save_checkpoint_atomic
from scripts.solve_local import (
    LocalSolver,
    SolveReport,
    format_report,
    main as solve_main,
    parse_args,
    parse_io_json,
    parse_io_string,
    run_repl,
)


def _tiny_artifacts(tmp_path: Path) -> tuple[Path, Path]:
    cfg = {
        "model": {
            "vocab_size": len(CODE_VOCAB),
            "num_rules": len(CodeRuleID),
            "d_model": 32,
            "n_heads": 2,
            "n_layers": 1,
            "d_ff": 64,
            "max_seq_len": 256,
            "max_depth": 16,
            "dropout": 0.0,
        },
        "search": {"num_simulations": 8, "c_puct": 1.5, "max_steps": 16},
    }
    cfg_path = tmp_path / "tiny.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    torch.manual_seed(0)
    model = QuintessaSystemOne(ModelConfig.from_yaml(cfg_path))
    ckpt = tmp_path / "tiny.pt"
    save_checkpoint_atomic(ckpt, model=model, optimizer=None, epoch=0, global_step=0)
    return cfg_path, ckpt


def test_parse_io_string_and_json() -> None:
    ex = parse_io_string("[[1,2,3], 6]; [[-2,0,4], 2]")
    assert ex == [(([1, 2, 3],), 6), (([-2, 0, 4],), 2)]
    assert parse_io_json('[[[1,2],3], {"input": [4], "output": 4}]') == [
        (([1, 2],), 3),
        (([4],), 4),
    ]
    with pytest.raises(ValueError):
        parse_io_string("not json")
    with pytest.raises(ValueError):
        parse_io_string("[1, 2, 3]")
    with pytest.raises(ValueError):
        parse_io_json("{}")


def test_one_shot_cli_prints_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path, ckpt = _tiny_artifacts(tmp_path)
    rc = solve_main(
        [
            "--config", str(cfg_path), "--ckpt", str(ckpt),
            "--device", "cpu", "--amp-dtype", "none",
            "--io", "[[1,2,3], 6]; [[-2,0,4], 2]; [[5], 5]",
            "--simulations", "16", "--rollout-depth", "4",
        ]
    )
    out = capsys.readouterr().out
    assert rc in (0, 1)
    assert "Startup:" in out and "device=cpu" in out and "amp_dtype=none" in out
    assert "Verification :" in out
    assert "MCTS sims" in out
    assert "Latency" in out and "ms" in out
    if rc == 0:
        assert "def solve(VAR_0):" in out
        assert "PASSED (3/3" in out


def test_repl_handles_commands_and_errors() -> None:
    inputs = iter(["", ":help", "garbage", "[[1,2], 3]", ":quit"])
    outputs: list[str] = []
    calls: list[list] = []

    def fake_solve(ex):
        calls.append(ex)
        return SolveReport(True, "def solve(VAR_0):\n    return 0", 1, 1, 5, 1.5)

    run_repl(fake_solve, input_fn=lambda _p: next(inputs), output_fn=outputs.append)
    joined = "\n".join(outputs)
    assert "[Error]" in joined
    assert "PASSED (1/1" in joined
    assert calls == [[(([1, 2],), 3)]]


def test_format_report_failed() -> None:
    text = format_report(SolveReport(False, None, 0, 2, 384, 12.3, "budget"))
    assert "FAILED (0/2" in text and "12.3 ms" in text and "budget" in text


def test_eval_parity_defaults_and_banner(tmp_path: Path) -> None:
    cfg_path, ckpt = _tiny_artifacts(tmp_path)
    solver = LocalSolver(
        config_path=cfg_path, ckpt_path=ckpt, device="cpu", amp_dtype="none"
    )
    assert solver.search_cfg.num_simulations == 128
    assert solver.search_cfg.c_puct == pytest.approx(1.5)
    assert solver.prior_temp == pytest.approx(1.0)
    assert solver.min_prior_prob == pytest.approx(0.0)
    assert solver.rollout_depth == 0
    assert solver.rollout_temp == pytest.approx(0.0)
    assert solver.add_dirichlet_noise is False
    banner = solver.startup_banner()
    assert "device=cpu" in banner
    assert "amp_dtype=none" in banner
    assert "simulations=128" in banner
    assert "c_puct=1.5" in banner
    assert "prior_temp=1" in banner
    assert "min_prior_prob=0" in banner
    assert "rollout_depth=0" in banner
    assert "add_dirichlet_noise=False" in banner


def test_cli_search_flags_default_and_overridable() -> None:
    defaults = parse_args([])
    assert defaults.simulations == 128
    assert defaults.c_puct == pytest.approx(1.5)
    assert defaults.prior_temp == pytest.approx(1.0)
    assert defaults.min_prior_prob == pytest.approx(0.0)
    assert defaults.rollout_depth == 0
    assert defaults.rollout_temp == pytest.approx(0.0)
    assert defaults.add_dirichlet_noise is False

    overridden = parse_args(
        [
            "--simulations", "384",
            "--c-puct", "2.5",
            "--prior-temp", "1.5",
            "--min-prior-prob", "0.03",
            "--rollout-depth", "8",
            "--rollout-temp", "1.1",
            "--add-dirichlet-noise",
        ]
    )
    assert overridden.simulations == 384
    assert overridden.c_puct == pytest.approx(2.5)
    assert overridden.prior_temp == pytest.approx(1.5)
    assert overridden.min_prior_prob == pytest.approx(0.03)
    assert overridden.rollout_depth == 8
    assert overridden.rollout_temp == pytest.approx(1.1)
    assert overridden.add_dirichlet_noise is True
