"""Fast CPU unit tests for scripts/train_adapter_rlvr.py."""

from __future__ import annotations

from pathlib import Path
import random

import torch
import yaml

from cartridges.registry import load_cartridge
from model.adapter import CartridgeAdapter, save_adapter
from model.heads import QuintessaSystemOne
from model.transformer import ModelConfig
from scripts.checkpoint import save_checkpoint_atomic
from scripts.train_adapter_rlvr import (
    _compute_masked_policy_and_score_loss,
    _sample_discovery_spec,
    _tensor_checksum,
    train_adapter_rlvr,
)


def test_discovery_tasks_never_receive_teacher_labels() -> None:
    cart = load_cartridge("python_algo")
    rng = random.Random(7)
    for task in ("has_pair_with_sum", "filter_greater_than_k", "filter_k"):
        spec = _sample_discovery_spec(cart, task, rng)
        assert getattr(spec, "reference_actions", ()) == ()
        assert getattr(spec, "reference_code", None) is None
        assert len(spec.io_examples) >= 2


def test_negative_samples_mask_out_policy_loss() -> None:
    logits = torch.randn((2, 6, 4), requires_grad=True)
    score = torch.tensor([0.8, 0.2], requires_grad=True)
    legal_mask = torch.ones((2, 6, 4), dtype=torch.bool)
    target_idx = torch.tensor([3, 0], dtype=torch.long)
    score_targets = torch.tensor([1.0, 0.1], dtype=torch.float32)

    # Row 0 = positive, Row 1 = negative/value-only
    policy_mask = torch.tensor([True, False], dtype=torch.bool)
    total, p_loss, s_loss = _compute_masked_policy_and_score_loss(
        logits, score, legal_mask, target_idx, score_targets, policy_mask, label_smoothing=0.05
    )
    assert float(p_loss.item()) > 0.0
    assert float(s_loss.item()) > 0.0
    total.backward()
    assert logits.grad is not None
    # Zero policy gradient on negative sample row 1!
    assert torch.all(logits.grad[1] == 0.0)
    assert torch.any(logits.grad[0] != 0.0)

    # All-negative batch -> zero policy loss, finite score loss
    logits2 = torch.randn((2, 6, 4), requires_grad=True)
    score2 = torch.tensor([0.5, 0.5], requires_grad=True)
    total2, p_loss2, s_loss2 = _compute_masked_policy_and_score_loss(
        logits2, score2, legal_mask, target_idx, score_targets, torch.tensor([False, False])
    )
    assert float(p_loss2.item()) == 0.0
    assert float(s_loss2.item()) > 0.0
    total2.backward()
    assert logits2.grad is not None and torch.all(logits2.grad == 0.0)


def test_rlvr_frozen_backbone_atomic_save_and_resume(tmp_path: Path) -> None:
    cfg_path = tmp_path / "tiny.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "vocab_size": 93,
                    "num_rules": 71,
                    "d_model": 32,
                    "n_heads": 2,
                    "n_layers": 1,
                    "d_ff": 64,
                    "max_seq_len": 384,
                    "max_depth": 32,
                    "dropout": 0.0,
                },
                "search": {
                    "num_simulations": 4,
                    "c_puct": 1.5,
                    "max_steps": 8,
                },
            }
        ),
        encoding="utf-8",
    )

    model_cfg = ModelConfig.from_yaml(cfg_path)
    base_model = QuintessaSystemOne(model_cfg)
    base_ckpt = tmp_path / "tiny_core.pt"
    save_checkpoint_atomic(base_ckpt, base_model, optimizer=None, epoch=1, global_step=1)
    init_backbone_sha = _tensor_checksum(base_model.backbone.encoder.layers[0].linear1.weight)

    init_adapter_path = tmp_path / "init_adapter.pt"
    adapter = CartridgeAdapter(
        vocab_size=93,
        num_rules=71,
        d_model=32,
        n_layers=1,
        d_ff=64,
        rank=4,
        alpha=8.0,
        cartridge_name="python_algo",
    )
    save_adapter(adapter, init_adapter_path)

    out_adapter = tmp_path / "out_rlvr.pt"
    work_dir = tmp_path / "rlvr_work"

    # Iteration 1
    res1 = train_adapter_rlvr(
        config_path=cfg_path,
        base_ckpt=base_ckpt,
        cartridge_name="python_algo",
        init_adapter_path=init_adapter_path,
        out_adapter_path=out_adapter,
        work_dir=work_dir,
        iterations=1,
        problems_per_iter=2,
        simulations=2,
        mcts_batch_size=2,
        rollout_depth=1,
        train_epochs_per_iter=1,
        batch_size=4,
        discovery_tasks=("has_pair_with_sum",),
        teacher_warmup_problems=1,
        device_str="cpu",
        amp_dtype_str="none",
        seed=11,
    )
    assert res1["backbone_checksum"] == init_backbone_sha
    assert (work_dir / "latest.pt").is_file()
    assert (work_dir / "best.pt").is_file()
    assert (work_dir / "replay_buffer.jsonl").is_file()
    assert out_adapter.is_file()
    assert not list(tmp_path.rglob("*.tmp"))

    # Iteration 2 via --resume
    res2 = train_adapter_rlvr(
        config_path=cfg_path,
        base_ckpt=base_ckpt,
        cartridge_name="python_algo",
        init_adapter_path=init_adapter_path,
        out_adapter_path=out_adapter,
        work_dir=work_dir,
        iterations=2,
        problems_per_iter=2,
        simulations=2,
        mcts_batch_size=2,
        rollout_depth=1,
        train_epochs_per_iter=1,
        batch_size=4,
        discovery_tasks=("has_pair_with_sum",),
        teacher_warmup_problems=1,
        device_str="cpu",
        amp_dtype_str="none",
        resume=True,
        seed=11,
    )
    assert res2["backbone_checksum"] == init_backbone_sha
    ckpt2 = torch.load(work_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert int(ckpt2["iteration"]) == 2
    assert not list(tmp_path.rglob("*.tmp"))
