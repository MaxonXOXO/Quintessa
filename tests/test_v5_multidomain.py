"""Fast CPU unit and end-to-end smoke tests for Quintessa v5.0 multi-domain pretraining."""

from __future__ import annotations

import json
from pathlib import Path
import random
import subprocess
import sys

import pytest
import torch
import yaml

from cartridges.registry import load_cartridge
from model.transformer import ModelConfig, TreeAwarePrefixTransformer
from scripts.generate_multidomain_data import DEFAULT_CARTRIDGES, generate_multidomain_dataset
from scripts.solve_local import LocalSolver
from scripts.train_multidomain_core import train_multidomain_core


def test_v5_multidomain_config_param_budget_meta() -> None:
    cfg = ModelConfig.from_yaml("configs/v5_multidomain.yaml")
    assert cfg.d_model == 768
    assert cfg.d_ff == 3072
    assert cfg.n_layers == 14
    assert cfg.n_heads == 12
    assert cfg.max_seq_len == 1024

    with torch.device("meta"):
        backbone = TreeAwarePrefixTransformer(cfg)
    total = sum(p.numel() for p in backbone.parameters())
    shared_no_tok = total - backbone.token_emb.weight.numel()

    assert 95_000_000 <= shared_no_tok <= 110_000_000
    assert 95_000_000 <= total <= 110_000_000

    # Ensure v3_synthesis.yaml remains untouched and loadable
    v3_cfg = ModelConfig.from_yaml("configs/v3_synthesis.yaml")
    assert v3_cfg.max_seq_len == 384
    assert v3_cfg.d_model == 512


def test_generate_multidomain_data_is_torch_free() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import scripts.generate_multidomain_data; "
                "assert 'torch' not in sys.modules, 'torch must not be imported!'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


def test_v5_multidomain_end_to_end_cpu_smoke_and_hotswap(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "ckpt"
    tiny_cfg_path = tmp_path / "tiny_v5.yaml"
    tiny_cfg_path.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "vocab_size": 72,
                    "num_rules": 28,
                    "d_model": 32,
                    "n_heads": 2,
                    "n_layers": 1,
                    "d_ff": 64,
                    "max_seq_len": 384,
                    "max_depth": 32,
                    "dropout": 0.0,
                },
                "training": {
                    "batch_size": 4,
                    "lr": 1e-3,
                    "min_lr": 1e-4,
                    "weight_decay": 0.01,
                    "warmup_ratio": 0.1,
                    "grad_clip": 1.0,
                },
                "search": {
                    "num_simulations": 4,
                    "c_puct": 1.5,
                    "max_steps": 12,
                },
            }
        ),
        encoding="utf-8",
    )

    # 1. Generate small shards across all 5 cartridges
    manifest = generate_multidomain_dataset(
        data_dir,
        problems_per_cartridge=3,
        seed=7,
        max_seq_len=384,
    )
    assert set(manifest["cartridges"].keys()) == set(DEFAULT_CARTRIDGES)
    assert manifest["total_steps"] > 0
    for name in DEFAULT_CARTRIDGES:
        shard = data_dir / f"{name}.jsonl"
        assert shard.is_file()
        assert manifest["cartridges"][name]["problems_kept"] >= 1
    assert not list(data_dir.rglob("*.tmp"))

    # 2. Epoch 1 training
    res1 = train_multidomain_core(
        config_path=tiny_cfg_path,
        data_dir=data_dir,
        ckpt_dir=ckpt_dir,
        epochs=1,
        batch_size=4,
        grad_accum_steps=1,
        device_str="cpu",
        amp_dtype_str="none",
        seed=7,
    )
    assert res1["global_step"] > 0
    assert (ckpt_dir / "latest.pt").is_file()
    assert (ckpt_dir / "best.pt").is_file()
    assert (ckpt_dir / "v5_core.pt").is_file()
    for name in DEFAULT_CARTRIDGES:
        assert (ckpt_dir / "adapters" / f"v5_{name}.pt").is_file()
    assert not list(ckpt_dir.rglob("*.tmp"))

    latest_ep1 = torch.load(ckpt_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert int(latest_ep1["epoch"]) == 1

    # 3. Resume for epoch 2
    res2 = train_multidomain_core(
        config_path=tiny_cfg_path,
        data_dir=data_dir,
        ckpt_dir=ckpt_dir,
        epochs=2,
        batch_size=4,
        grad_accum_steps=1,
        device_str="cpu",
        amp_dtype_str="none",
        resume_path=ckpt_dir / "latest.pt",
        seed=7,
    )
    assert res2["global_step"] > res1["global_step"]
    latest_ep2 = torch.load(ckpt_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert int(latest_ep2["epoch"]) == 2
    assert not list(ckpt_dir.rglob("*.tmp"))

    # 4. Load v5_core.pt into LocalSolver and hot-swap across all 5 cartridges
    solver = LocalSolver(
        config_path=tiny_cfg_path,
        ckpt_path=ckpt_dir / "v5_core.pt",
        cartridge="python_core",
        adapter_path=ckpt_dir / "adapters" / "v5_python_core.pt",
        device="cpu",
        amp_dtype="none",
        simulations=2,
    )
    rng = random.Random(99)
    for name in DEFAULT_CARTRIDGES:
        adapter_file = ckpt_dir / "adapters" / f"v5_{name}.pt"
        solver.swap_cartridge(name, adapter_path=adapter_file)
        cart = load_cartridge(name)
        spec = cart.generate_problem(rng, tier=1)
        state = cart.initial_state(spec)
        probs, score = solver.model.predict_state(state)
        assert isinstance(probs, dict) and len(probs) > 0
        assert 0.0 <= score <= 1.0
