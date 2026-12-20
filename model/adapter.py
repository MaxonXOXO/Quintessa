"""Hot-swappable LoRA + domain head/embedding adapter layer for Quintessa v4.1a."""

from __future__ import annotations

from dataclasses import replace
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.heads import ChoiceHead, QuintessaSystemOne, ScoreHead

ADAPTER_FORMAT_TAG = "quintessa_cartridge_adapter_v1"


class LoRALinear(nn.Module):
    """Lightweight LoRA wrapper over a frozen nn.Linear projection.

    `lora_B` is zero-initialized so an untrained adapter is an exact identity
    transform (`base(x) + 0 == base(x)`). Base weights are never mutated.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
        base: nn.Linear | None = None,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"LoRA rank must be >= 1, got {rank}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.dropout_p = float(dropout)
        self.scaling = self.alpha / self.rank

        self.dropout = nn.Dropout(self.dropout_p) if self.dropout_p > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(self.rank, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        # Kept outside registered parameters/state_dict so base weights are never saved
        # inside adapter checkpoints or overwritten by adapter optimizers.
        object.__setattr__(self, "_base_linear", base)

    @property
    def base(self) -> nn.Linear | None:
        return getattr(self, "_base_linear", None)

    @property
    def weight(self) -> torch.Tensor:
        if self.base is None:
            raise AttributeError("LoRALinear has no attached base nn.Linear")
        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        if self.base is None:
            raise AttributeError("LoRALinear has no attached base nn.Linear")
        return self.base.bias

    def bind_base(self, base: nn.Linear | None) -> None:
        object.__setattr__(self, "_base_linear", base)

    def delta(self, x: torch.Tensor) -> torch.Tensor:
        """Compute only the low-rank residual update B(A(dropout(x))) * scaling."""
        dropped = self.dropout(x)
        # Keep A/B matmul in parameter dtype safely under autocast
        a_out = F.linear(dropped, self.lora_A)
        b_out = F.linear(a_out, self.lora_B)
        return b_out * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.base is None:
            return self.delta(x)
        return self.base(x) + self.delta(x)


def _lora_key(layer_idx: int, proj_name: str) -> str:
    return f"layer_{layer_idx}_{proj_name}"


class CartridgeAdapter(nn.Module):
    """Domain-specific adapter holding embedding, LoRA projections, and typed heads."""

    def __init__(
        self,
        vocab_size: int,
        num_rules: int,
        d_model: int,
        n_layers: int,
        d_ff: int,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
        cartridge_name: str | None = None,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.num_rules = int(num_rules)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.d_ff = int(d_ff)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.dropout = float(dropout)
        self.cartridge_name = cartridge_name

        self.token_embedding = nn.Embedding(self.vocab_size, self.d_model)
        self.choice_head = ChoiceHead(self.d_model, self.num_rules)
        self.score_head = ScoreHead(self.d_model)

        lora_modules: dict[str, LoRALinear] = {}
        for i in range(self.n_layers):
            lora_modules[_lora_key(i, "out_proj")] = LoRALinear(
                self.d_model, self.d_model, rank=self.rank, alpha=self.alpha, dropout=self.dropout
            )
            lora_modules[_lora_key(i, "linear1")] = LoRALinear(
                self.d_model, self.d_ff, rank=self.rank, alpha=self.alpha, dropout=self.dropout
            )
            lora_modules[_lora_key(i, "linear2")] = LoRALinear(
                self.d_ff, self.d_model, rank=self.rank, alpha=self.alpha, dropout=self.dropout
            )
        self.lora_modules = nn.ModuleDict(lora_modules)

    @property
    def lora_state(self) -> dict[str, torch.Tensor]:
        """Return a dict containing only LoRA A/B parameter tensors."""
        state: dict[str, torch.Tensor] = {}
        for name, mod in self.lora_modules.items():
            if isinstance(mod, LoRALinear):
                state[f"{name}.lora_A"] = mod.lora_A
                state[f"{name}.lora_B"] = mod.lora_B
        return state

    def adapter_config(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "num_rules": self.num_rules,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "d_ff": self.d_ff,
            "rank": self.rank,
            "alpha": self.alpha,
            "dropout": self.dropout,
            "cartridge_name": self.cartridge_name,
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @classmethod
    def from_model(
        cls,
        model: QuintessaSystemOne,
        vocab_size: int,
        num_rules: int,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
        cartridge_name: str | None = None,
    ) -> CartridgeAdapter:
        """Create a fresh CartridgeAdapter sized to match a base backbone model."""
        cfg = model.config
        return cls(
            vocab_size=vocab_size,
            num_rules=num_rules,
            d_model=cfg.d_model,
            n_layers=cfg.n_layers,
            d_ff=cfg.d_ff,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            cartridge_name=cartridge_name,
        )


def attach_adapter(model: QuintessaSystemOne, adapter: CartridgeAdapter) -> None:
    """Attach (or hot-swap) a CartridgeAdapter onto a QuintessaSystemOne backbone.

    If another adapter is already attached, it is detached cleanly first so base
    backbone weights remain untouched.
    """
    if getattr(model, "_attached_adapter", None) is not None:
        detach_adapter(model)

    base_cfg = model.config
    if adapter.d_model != base_cfg.d_model:
        raise ValueError(
            f"Adapter d_model ({adapter.d_model}) != model d_model ({base_cfg.d_model})"
        )
    if adapter.n_layers != base_cfg.n_layers:
        raise ValueError(
            f"Adapter n_layers ({adapter.n_layers}) != model n_layers ({base_cfg.n_layers})"
        )
    if adapter.d_ff != base_cfg.d_ff:
        raise ValueError(
            f"Adapter d_ff ({adapter.d_ff}) != model d_ff ({base_cfg.d_ff})"
        )

    device = next(model.backbone.parameters()).device
    adapter.to(device)

    model._adapter_backup = {  # type: ignore[attr-defined]
        "token_emb": model.backbone.token_emb,
        "choice_head": model.choice_head,
        "score_head": model.score_head,
        "config": base_cfg,
    }

    model.backbone.token_emb = adapter.token_embedding
    model.choice_head = adapter.choice_head
    model.score_head = adapter.score_head
    model.config = replace(
        base_cfg,
        vocab_size=adapter.vocab_size,
        num_rules=adapter.num_rules,
    )

    handles: list[Any] = []
    wrapped_linears: list[tuple[Any, str, nn.Linear, LoRALinear]] = []

    for i, layer in enumerate(model.backbone.encoder.layers):
        # Attention out_proj is read directly as a weight tensor inside
        # F.multi_head_attention_forward, so inject LoRA via a forward hook.
        attn_lora: LoRALinear = adapter.lora_modules[_lora_key(i, "out_proj")]  # type: ignore[assignment]

        def _make_attn_hook(lora_mod: LoRALinear):
            def _hook(_mod: nn.Module, _inputs: Any, output: Any) -> Any:
                if isinstance(output, tuple):
                    attn_out, attn_weights = output[0], output[1:]
                    return (attn_out + lora_mod.delta(attn_out),) + attn_weights
                return output + lora_mod.delta(output)

            return _hook

        handles.append(layer.self_attn.register_forward_hook(_make_attn_hook(attn_lora)))

        # MLP linear1 & linear2 are called via nn.Module.__call__, so wrap directly.
        for proj_name in ("linear1", "linear2"):
            orig_linear: nn.Linear = getattr(layer, proj_name)
            lora_mod = adapter.lora_modules[_lora_key(i, proj_name)]
            assert isinstance(lora_mod, LoRALinear)
            lora_mod.bind_base(orig_linear)
            setattr(layer, proj_name, lora_mod)
            wrapped_linears.append((layer, proj_name, orig_linear, lora_mod))

    model._adapter_handles = handles  # type: ignore[attr-defined]
    model._adapter_wrapped_linears = wrapped_linears  # type: ignore[attr-defined]
    model._attached_adapter = adapter  # type: ignore[attr-defined]


def detach_adapter(model: QuintessaSystemOne) -> CartridgeAdapter | None:
    """Detach the currently attached CartridgeAdapter and restore the base model."""
    adapter: CartridgeAdapter | None = getattr(model, "_attached_adapter", None)
    if adapter is None:
        return None

    for handle in getattr(model, "_adapter_handles", ()):
        handle.remove()

    for layer, proj_name, orig_linear, lora_mod in getattr(
        model, "_adapter_wrapped_linears", ()
    ):
        setattr(layer, proj_name, orig_linear)
        lora_mod.bind_base(None)

    backup = getattr(model, "_adapter_backup", None)
    if backup is not None:
        model.backbone.token_emb = backup["token_emb"]
        model.choice_head = backup["choice_head"]
        model.score_head = backup["score_head"]
        model.config = backup["config"]

    for attr in (
        "_adapter_handles",
        "_adapter_wrapped_linears",
        "_adapter_backup",
        "_attached_adapter",
    ):
        if hasattr(model, attr):
            delattr(model, attr)

    return adapter


def save_adapter(
    adapter: CartridgeAdapter,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Atomically save only the compact CartridgeAdapter weights and metadata."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    payload = {
        "format": ADAPTER_FORMAT_TAG,
        "config": adapter.adapter_config(),
        "state_dict": {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
        "metadata": dict(metadata) if metadata is not None else {},
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, out_path)
    return out_path


def load_adapter(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[CartridgeAdapter, dict[str, Any]]:
    """Load a saved CartridgeAdapter checkpoint and return (adapter, metadata)."""
    p = Path(path)
    payload = torch.load(p, map_location=device, weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != ADAPTER_FORMAT_TAG:
        raise ValueError(
            f"File {p} is not a valid CartridgeAdapter checkpoint "
            f"(expected format={ADAPTER_FORMAT_TAG!r})"
        )
    cfg = payload["config"]
    adapter = CartridgeAdapter(
        vocab_size=int(cfg["vocab_size"]),
        num_rules=int(cfg["num_rules"]),
        d_model=int(cfg["d_model"]),
        n_layers=int(cfg["n_layers"]),
        d_ff=int(cfg["d_ff"]),
        rank=int(cfg.get("rank", 16)),
        alpha=float(cfg.get("alpha", 32.0)),
        dropout=float(cfg.get("dropout", 0.05)),
        cartridge_name=cfg.get("cartridge_name"),
    )
    adapter.load_state_dict(payload["state_dict"], strict=True)
    adapter.to(device)
    metadata = payload.get("metadata") or {}
    return adapter, dict(metadata)


def is_adapter_checkpoint(path: str | Path) -> bool:
    """Return True if path exists and looks like a saved CartridgeAdapter checkpoint."""
    p = Path(path)
    if not p.is_file():
        return False
    try:
        payload = torch.load(p, map_location="cpu", weights_only=False)
        return isinstance(payload, dict) and payload.get("format") == ADAPTER_FORMAT_TAG
    except Exception:
        return False
