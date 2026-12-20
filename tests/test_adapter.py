"""Unit tests for Quintessa v4.1a Hot-Swap Cartridge Adapter Layer."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from model.adapter import (
    CartridgeAdapter,
    LoRALinear,
    attach_adapter,
    detach_adapter,
    is_adapter_checkpoint,
    load_adapter,
    save_adapter,
)
from model.heads import QuintessaSystemOne
from model.transformer import ModelConfig
from scripts.checkpoint import save_checkpoint_atomic
from scripts.solve_local import LocalSolver, SolveReport, parse_args, run_repl
from scripts.train_adapter import train_adapter


def _make_tiny_model(vocab_size: int = 72, num_rules: int = 28) -> QuintessaSystemOne:
    cfg = ModelConfig(
        vocab_size=vocab_size,
        num_rules=num_rules,
        d_model=32,
        n_heads=2,
        n_layers=2,
        d_ff=64,
        max_seq_len=64,
        max_depth=16,
        dropout=0.0,
    )
    torch.manual_seed(0)
    return QuintessaSystemOne(cfg)


def test_lora_linear_zero_init_is_exact_identity() -> None:
    torch.manual_seed(123)
    base = nn.Linear(16, 24)
    lora = LoRALinear(16, 24, rank=4, alpha=8.0, dropout=0.0, base=base)
    x = torch.randn(3, 5, 16)
    with torch.no_grad():
        assert torch.equal(base(x), lora(x))


def test_base_backbone_bit_for_bit_unchanged_after_adapter_training_step() -> None:
    model = _make_tiny_model(vocab_size=72, num_rules=28)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}

    adapter = CartridgeAdapter.from_model(
        model, vocab_size=72, num_rules=28, rank=8, alpha=16.0, dropout=0.0
    )
    attach_adapter(model, adapter)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=1e-2)

    token_ids = torch.randint(0, 72, (2, 10))
    depths = torch.randint(0, 5, (2, 10))
    parents = torch.full((2, 10), -1, dtype=torch.long)
    attn_mask = torch.ones((2, 10), dtype=torch.bool)
    legal_mask = torch.zeros((2, 10, 28), dtype=torch.bool)
    legal_mask[:, 3, :5] = True

    out = model(token_ids, depths, parents, attn_mask, legal_mask=legal_mask)
    loss = F.cross_entropy(
        out.choice_logits.reshape(2, -1).masked_fill(~legal_mask.reshape(2, -1), -1e9),
        torch.tensor([3 * 28 + 1, 3 * 28 + 2]),
    ) + F.mse_loss(out.score, torch.tensor([1.0, 0.5]))
    loss.backward()

    # Check gradients flow into adapter LoRA A/B weights
    assert adapter.lora_modules["layer_0_out_proj"].lora_B.grad is not None
    assert adapter.lora_modules["layer_0_linear1"].lora_B.grad is not None
    assert adapter.lora_modules["layer_0_linear2"].lora_B.grad is not None

    optimizer.step()
    detach_adapter(model)

    # Every single base tensor must be bit-for-bit identical after detach
    after = model.state_dict()
    assert set(snapshot.keys()) == set(after.keys())
    for key, orig_tensor in snapshot.items():
        assert torch.equal(orig_tensor, after[key]), f"Base weight changed: {key}"


def test_hot_swap_different_vocab_and_num_rules_on_same_backbone() -> None:
    model = _make_tiny_model(vocab_size=72, num_rules=28)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    adapter_a = CartridgeAdapter.from_model(
        model, vocab_size=72, num_rules=28, rank=4, alpha=8.0, dropout=0.0, cartridge_name="cart_a"
    )
    adapter_b = CartridgeAdapter.from_model(
        model, vocab_size=45, num_rules=19, rank=4, alpha=8.0, dropout=0.0, cartridge_name="cart_b"
    )

    depths = torch.zeros((2, 8), dtype=torch.long)
    parents = torch.full((2, 8), -1, dtype=torch.long)
    attn_mask = torch.ones((2, 8), dtype=torch.bool)

    attach_adapter(model, adapter_a)
    assert model.config.vocab_size == 72 and model.config.num_rules == 28
    legal_a = torch.zeros((2, 8, 28), dtype=torch.bool)
    legal_a[:, 2, 0:4] = True
    out_a = model(torch.randint(0, 72, (2, 8)), depths, parents, attn_mask, legal_mask=legal_a)
    assert out_a.choice_logits.shape == (2, 8, 28)
    assert out_a.choice_probs.shape == (2, 8 * 28)
    assert torch.allclose(out_a.choice_probs.sum(dim=-1), torch.ones(2), atol=1e-5)

    attach_adapter(model, adapter_b)
    assert model.config.vocab_size == 45 and model.config.num_rules == 19
    legal_b = torch.zeros((2, 8, 19), dtype=torch.bool)
    legal_b[:, 4, 10:15] = True
    out_b = model(torch.randint(0, 45, (2, 8)), depths, parents, attn_mask, legal_mask=legal_b)
    assert out_b.choice_logits.shape == (2, 8, 19)
    assert out_b.choice_probs.shape == (2, 8 * 19)
    assert torch.allclose(out_b.choice_probs.sum(dim=-1), torch.ones(2), atol=1e-5)

    detach_adapter(model)
    assert model.config.vocab_size == 72 and model.config.num_rules == 28


def test_save_and_load_adapter_round_trip_and_compact(tmp_path: Path) -> None:
    model = _make_tiny_model(vocab_size=72, num_rules=28)
    adapter = CartridgeAdapter.from_model(
        model, vocab_size=45, num_rules=19, rank=4, alpha=8.0, dropout=0.05, cartridge_name="mini"
    )
    meta = {"note": "round_trip", "epochs": 2}
    adapter_path = save_adapter(adapter, tmp_path / "mini_adapter.pt", metadata=meta)
    assert is_adapter_checkpoint(adapter_path)

    full_ckpt = tmp_path / "full_base.pt"
    save_checkpoint_atomic(full_ckpt, model=model, optimizer=None, epoch=0, global_step=0)
    assert not is_adapter_checkpoint(full_ckpt)

    loaded, loaded_meta = load_adapter(adapter_path, device="cpu")
    assert loaded_meta == meta
    assert loaded.vocab_size == 45
    assert loaded.num_rules == 19
    assert loaded.cartridge_name == "mini"

    src_sd = adapter.state_dict()
    dst_sd = loaded.state_dict()
    assert set(src_sd.keys()) == set(dst_sd.keys())
    for k in src_sd:
        assert torch.equal(src_sd[k], dst_sd[k]), f"Mismatch in {k}"


def test_train_adapter_blank_core_smoke(tmp_path: Path) -> None:
    cfg = {
        "model": {
            "vocab_size": 72,
            "num_rules": 28,
            "d_model": 32,
            "n_heads": 2,
            "n_layers": 1,
            "d_ff": 64,
            "max_seq_len": 256,
            "max_depth": 16,
            "dropout": 0.0,
        }
    }
    cfg_path = tmp_path / "tiny.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out_adapter = tmp_path / "python_core_adapter.pt"

    meta = train_adapter(
        config_path=cfg_path,
        cartridge_name="python_core",
        out_adapter=out_adapter,
        blank_core=True,
        num_problems=4,
        epochs=1,
        batch_size=8,
        rank=4,
        alpha=8.0,
        device_str="cpu",
        amp_dtype_str="none",
        seed=0,
    )
    assert out_adapter.is_file()
    assert is_adapter_checkpoint(out_adapter)
    assert meta["blank_core"] is True
    assert meta["trainable_params"] > 0


def test_solve_local_adapter_flag_and_repl_cartridge_swap(tmp_path: Path) -> None:
    defaults = parse_args([])
    assert defaults.adapter is None
    parsed = parse_args(["--adapter", "checkpoints/adapters/python_core.pt"])
    assert parsed.adapter == Path("checkpoints/adapters/python_core.pt")

    # Test REPL :cartridge command formatting and error handling
    inputs = iter([":cartridge", ":cartridge python_core", ":cartridge python_core foo.pt", ":quit"])
    outputs: list[str] = []
    swaps: list[tuple[str, str | None]] = []

    def fake_swap(name: str, adapter_path: str | None) -> tuple[str, float]:
        swaps.append((name, adapter_path))
        return name, 3.25

    run_repl(
        lambda _ex: SolveReport(False, None, 0, 1, 1, 1.0),
        input_fn=lambda _p: next(inputs),
        output_fn=outputs.append,
        swap_fn=fake_swap,
    )
    joined = "\n".join(outputs)
    assert "Usage: :cartridge" in joined
    assert "Swapped to cartridge=python_core in 3.25 ms" in joined
    assert swaps == [("python_core", None), ("python_core", "foo.pt")]

    # Test real LocalSolver.swap_cartridge on a tiny backbone + saved adapter
    cfg = {
        "model": {
            "vocab_size": 72,
            "num_rules": 28,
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
    base_model = QuintessaSystemOne(ModelConfig.from_yaml(cfg_path))
    ckpt = tmp_path / "tiny.pt"
    save_checkpoint_atomic(ckpt, model=base_model, optimizer=None, epoch=0, global_step=0)
    adapter = CartridgeAdapter.from_model(
        base_model, vocab_size=72, num_rules=28, rank=4, alpha=8.0, cartridge_name="python_core"
    )
    adapter_path = save_adapter(adapter, tmp_path / "py_adapter.pt")

    solver = LocalSolver(config_path=cfg_path, ckpt_path=ckpt, device="cpu", amp_dtype="none")
    assert solver.active_adapter_path is None
    swapped_name, ms = solver.swap_cartridge("python_core", adapter_path=adapter_path)
    assert swapped_name == "python_core"
    assert solver.active_adapter_path == str(adapter_path)
    assert ms >= 0.0
    assert "adapter=" in solver.startup_banner()

    # Swapping back without adapter path detaches cleanly to base weights
    solver.swap_cartridge("python_core", adapter_path=None)
    assert solver.active_adapter_path is None


def test_local_solver_adapter_cache_hit_and_noop_swap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = {
        "model": {
            "vocab_size": 72,
            "num_rules": 28,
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
    base_model = QuintessaSystemOne(ModelConfig.from_yaml(cfg_path))
    ckpt = tmp_path / "tiny.pt"
    save_checkpoint_atomic(ckpt, model=base_model, optimizer=None, epoch=0, global_step=0)
    adapter = CartridgeAdapter.from_model(
        base_model, vocab_size=72, num_rules=28, rank=4, alpha=8.0, cartridge_name="python_core"
    )
    adapter_path = save_adapter(adapter, tmp_path / "py_adapter.pt")

    import scripts.solve_local as solve_mod

    load_calls = {"n": 0}
    orig_load = solve_mod.load_adapter

    def _counting_load(path, device="cpu"):
        load_calls["n"] += 1
        return orig_load(path, device=device)

    monkeypatch.setattr(solve_mod, "load_adapter", _counting_load)

    solver = LocalSolver(config_path=cfg_path, ckpt_path=ckpt, device="cpu", amp_dtype="none")
    # Repeat swap on already-active base python_core short-circuits as 0.0 ms no-op
    name, ms = solver.swap_cartridge("python_core", adapter_path=None)
    assert name == "python_core" and ms == 0.0
    assert load_calls["n"] == 0

    # First mount loads from disk and populates cache
    solver.swap_cartridge("python_core", adapter_path=adapter_path)
    assert load_calls["n"] == 1

    # Repeating the exact same (cartridge, adapter_path) is a 0.0 ms no-op
    name2, ms2 = solver.swap_cartridge("python_core", adapter_path=adapter_path)
    assert name2 == "python_core" and ms2 == 0.0
    assert load_calls["n"] == 1

    # Detach and re-mount same adapter: hits in-memory cache (no second disk load!)
    solver.swap_cartridge("python_core", adapter_path=None)
    solver.swap_cartridge("python_core", adapter_path=adapter_path)
    assert load_calls["n"] == 1
