"""Fast CPU integration tests for scripts/train_selfplay.py and scripts/eval_bench.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from data.replay_buffer import ReplayBuffer
from model.heads import QuintessaSystemOne
from model.transformer import ModelConfig
from scripts.checkpoint import load_checkpoint
from scripts.eval_bench import evaluate_benchmark, main as eval_main
from scripts.train_selfplay import main as selfplay_main, run_selfplay


def _write_tiny_config(path: Path) -> Path:
    cfg = {
        "model": {
            "vocab_size": 39,
            "num_rules": 18,
            "d_model": 32,
            "n_heads": 2,
            "n_layers": 1,
            "d_ff": 64,
            "max_seq_len": 64,
            "max_depth": 16,
            "dropout": 0.0,
        },
        "training": {
            "batch_size": 4,
            "lr": 1.0e-3,
            "weight_decay": 1.0e-2,
            "score_loss_weight": 1.0,
            "value_discount": 0.9,
            "grad_clip": 1.0,
        },
        "search": {
            "num_simulations": 8,
            "c_puct": 1.5,
            "max_steps": 6,
        },
        "curriculum": {
            "tiers": [1],
            "bfs_max_depth": 4,
            "bfs_max_expansions": 30,
        },
    }
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_selfplay_iteration_atomic_and_resume_and_eval_bench(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = _write_tiny_config(tmp_path / "tiny.yaml")
    ckpt_dir = tmp_path / "ckpts"
    buf_dir = tmp_path / "buffers"

    # Iteration 1 on 2 Tier-1 problems
    res1 = run_selfplay(
        config_path=cfg_path,
        ckpt_dir=ckpt_dir,
        buffer_dir=buf_dir,
        iterations=1,
        problems_per_tier=2,
        train_epochs_per_iter=1,
        batch_size=4,
        num_workers=1,
        seed=100,
        device="cpu",
        resume=False,
    )
    assert res1["final_iteration"] == 1
    assert (buf_dir / "replay_buffer.jsonl").exists()
    assert (ckpt_dir / "latest.pt").exists()
    assert (ckpt_dir / "best.pt").exists()
    assert not list(ckpt_dir.glob("*.tmp"))
    assert not list(buf_dir.glob("*.tmp"))

    buf1 = ReplayBuffer.load_jsonl(buf_dir / "replay_buffer.jsonl")
    assert len(buf1) == res1["buffer_size"]

    # Resume via CLI to run iteration 2
    selfplay_main(
        [
            "--config",
            str(cfg_path),
            "--ckpt-dir",
            str(ckpt_dir),
            "--buffer-dir",
            str(buf_dir),
            "--iterations",
            "2",
            "--problems-per-tier",
            "2",
            "--train-epochs-per-iter",
            "1",
            "--batch-size",
            "4",
            "--num-workers",
            "1",
            "--seed",
            "100",
            "--device",
            "cpu",
            "--resume",
        ]
    )

    assert not list(ckpt_dir.glob("*.tmp"))
    assert not list(buf_dir.glob("*.tmp"))

    model = QuintessaSystemOne(ModelConfig.from_yaml(cfg_path))
    meta = load_checkpoint(ckpt_dir / "latest.pt", model, map_location="cpu")
    assert meta["epoch"] == 2
    assert meta["metrics"]["iteration"] == 2

    # End-to-end eval_bench on 2 Tier-1 problems using the saved checkpoint
    out_json = tmp_path / "eval_report.json"
    report = evaluate_benchmark(
        config_path=cfg_path,
        ckpt_path=ckpt_dir / "latest.pt",
        eval_seed=999999,
        problems_per_tier=2,
        tiers=[1],
        device="cpu",
        out_json=out_json,
    )
    captured = capsys.readouterr()
    assert "| Evaluator |" in captured.out
    assert out_json.exists()
    assert not out_json.with_suffix(".json.tmp").exists()

    parsed_json = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed_json == report

    for key in ("uniform", "quintessa"):
        assert key in report
        overall = report[key]["overall"]
        assert overall["num_problems"] == 2
        assert 0.0 <= overall["solve_rate"] <= 1.0
        assert overall["avg_simulations"] > 0.0
        assert overall["avg_nodes_expanded"] >= 0.0
        assert "1" in report[key]["per_tier"]

    # Smoke-check CLI entry point for eval_bench
    eval_main(
        [
            "--config",
            str(cfg_path),
            "--ckpt",
            str(ckpt_dir / "latest.pt"),
            "--eval-seed",
            "999999",
            "--problems-per-tier",
            "2",
            "--tiers",
            "1",
            "--simulations",
            "8",
            "--device",
            "cpu",
        ]
    )
