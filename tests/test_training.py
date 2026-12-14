"""Unit tests for scripts/checkpoint.py and scripts/train_supervised.py."""

from __future__ import annotations

from pathlib import Path

import pytest
import sympy as sp
import torch
import yaml

from data.generator import solve_with_bfs
from data.replay_buffer import ReplayBuffer
from model.heads import QuintessaSystemOne
from model.transformer import ModelConfig
from scripts.checkpoint import load_checkpoint, save_checkpoint_atomic
from scripts.train_supervised import (
    TrajectoryStepDataset,
    compute_supervised_loss,
    main as train_main,
    make_collate_fn,
    train_supervised,
)

X = sp.Symbol("x")


def _tiny_model_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=43,
        num_rules=22,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        max_seq_len=64,
        max_depth=16,
        dropout=0.0,
    )


def test_save_and_load_checkpoint_atomic_round_trip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = _tiny_model_config()
    model = QuintessaSystemOne(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Run 1 optimizer step so AdamW moment buffers are populated
    tok = torch.tensor([[1, 15, 27, 25]], dtype=torch.long)
    dep = torch.tensor([[0, 1, 2, 2]], dtype=torch.long)
    par = torch.tensor([[-1, 0, 1, 1]], dtype=torch.long)
    mask = torch.ones_like(tok, dtype=torch.bool)
    out = model(tok, dep, par, mask)
    loss = out.choice_logits.sum() + out.score.sum()
    loss.backward()
    optimizer.step()

    ckpt_path = tmp_path / "ckpts" / "latest.pt"
    save_checkpoint_atomic(
        ckpt_path,
        model=model,
        optimizer=optimizer,
        epoch=4,
        global_step=19,
        metrics={"loss": 0.42},
        extra={"best_loss": 0.40},
    )

    assert ckpt_path.exists()
    assert not ckpt_path.with_suffix(".pt.tmp").exists()

    restored_model = QuintessaSystemOne(cfg)
    restored_opt = torch.optim.AdamW(restored_model.parameters(), lr=1e-3)
    meta = load_checkpoint(ckpt_path, restored_model, optimizer=restored_opt, map_location="cpu")

    assert meta["epoch"] == 4
    assert meta["global_step"] == 19
    assert meta["metrics"] == {"loss": 0.42}
    assert meta["extra"] == {"best_loss": 0.40}

    for key, tensor in model.state_dict().items():
        assert torch.equal(tensor, restored_model.state_dict()[key])

    orig_state = optimizer.state_dict()["state"]
    rest_state = restored_opt.state_dict()["state"]
    assert orig_state.keys() == rest_state.keys()
    for param_id in orig_state:
        for field_name, val in orig_state[param_id].items():
            assert torch.equal(val, rest_state[param_id][field_name])


def test_trajectory_step_dataset_collate_and_loss() -> None:
    buf = ReplayBuffer()
    for tier, expr in [(1, X**2), (2, (X + 1) ** 2), (3, X * sp.exp(X))]:
        solved = solve_with_bfs(expr, max_depth=5, max_expansions=60, var=X)
        assert solved is not None
        assert buf.add_solved_state(solved, tier=tier, source="bfs") is True

    cfg = _tiny_model_config()
    dataset = TrajectoryStepDataset(
        buf.records,
        max_seq_len=cfg.max_seq_len,
        num_rules=cfg.num_rules,
        value_discount=0.9,
    )
    assert len(dataset) >= 3

    for idx in range(len(dataset)):
        sample = dataset[idx]
        target_idx = sample["target_action_idx"]
        assert sample["legal_mask"].reshape(-1)[target_idx].item() is True
        assert 0.0 < sample["score_target"] <= 1.0

    collate_fn = make_collate_fn(cfg.max_seq_len, cfg.num_rules)
    batch = collate_fn([dataset[i] for i in range(len(dataset))])
    bsz, max_len = batch["token_ids"].shape
    assert bsz == len(dataset)
    assert batch["depths"].shape == (bsz, max_len)
    assert batch["parent_indices"].shape == (bsz, max_len)
    assert batch["attention_mask"].shape == (bsz, max_len)
    assert batch["legal_mask"].shape == (bsz, max_len, cfg.num_rules)
    assert batch["target_action_idx"].shape == (bsz,)
    assert batch["score_target"].shape == (bsz,)

    # Padding slots must have all-False legal_mask
    pad_positions = ~batch["attention_mask"]
    assert not batch["legal_mask"][pad_positions].any()

    model = QuintessaSystemOne(cfg)
    out = model(
        batch["token_ids"],
        batch["depths"],
        batch["parent_indices"],
        batch["attention_mask"],
        legal_mask=batch["legal_mask"],
    )
    total_loss, choice_loss, score_loss, top1_acc = compute_supervised_loss(
        out,
        batch["target_action_idx"],
        batch["legal_mask"],
        batch["score_target"],
        score_loss_weight=1.0,
    )
    assert torch.isfinite(total_loss)
    assert torch.isfinite(choice_loss)
    assert torch.isfinite(score_loss)
    assert 0.0 <= float(top1_acc.item()) <= 1.0


def test_train_supervised_cpu_smoke_and_cli_resume(tmp_path: Path) -> None:
    cfg_path = tmp_path / "smoke.yaml"
    cfg_data = {
        "model": {
            "vocab_size": 43,
            "num_rules": 22,
            "d_model": 32,
            "n_heads": 4,
            "n_layers": 2,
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
        "curriculum": {
            "tiers": [1],
            "bfs_max_depth": 5,
            "bfs_max_expansions": 40,
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    ckpt_dir = tmp_path / "ckpts"
    buf_path = tmp_path / "buf.jsonl"

    summary = train_supervised(
        config_path=cfg_path,
        ckpt_dir=ckpt_dir,
        buffer_path=buf_path,
        problems_per_tier=2,
        epochs=2,
        batch_size=4,
        seed=100,
        device="cpu",
        resume=False,
    )
    assert summary["final_epoch"] == 2
    assert summary["num_samples"] >= 2
    assert len(summary["history"]) == 2
    assert all(torch.isfinite(torch.tensor(h["total_loss"])) for h in summary["history"])
    assert (ckpt_dir / "latest.pt").exists()
    assert (ckpt_dir / "best.pt").exists()
    assert buf_path.exists()
    assert not (ckpt_dir / "latest.pt.tmp").exists()

    # Resume via CLI entry point for 1 more epoch (epoch 2 -> epoch 3)
    train_main(
        [
            "--config",
            str(cfg_path),
            "--ckpt-dir",
            str(ckpt_dir),
            "--buffer-path",
            str(buf_path),
            "--problems-per-tier",
            "2",
            "--epochs",
            "3",
            "--batch-size",
            "4",
            "--seed",
            "100",
            "--device",
            "cpu",
            "--resume",
        ]
    )

    dummy_model = QuintessaSystemOne(_tiny_model_config())
    meta = load_checkpoint(ckpt_dir / "latest.pt", dummy_model, map_location="cpu")
    assert meta["epoch"] == 3
    assert meta["global_step"] > summary["global_step"]
    assert not (ckpt_dir / "latest.pt.tmp").exists()
