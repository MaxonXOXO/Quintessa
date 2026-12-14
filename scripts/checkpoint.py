"""Colab-safe atomic checkpoint saving and loading utilities."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def save_checkpoint_atomic(
    path: Path | str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    global_step: int,
    metrics: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Atomically save model/optimizer state and metadata via *.tmp + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")

    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": (
            optimizer.state_dict() if optimizer is not None else None
        ),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "metrics": dict(metrics) if metrics is not None else {},
        "extra": dict(extra) if extra is not None else {},
    }

    with tmp_path.open("wb") as fh:
        torch.save(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())

    os.replace(tmp_path, target)
    return target


def load_checkpoint(
    path: Path | str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load model/optimizer state from path and return checkpoint metadata."""
    target = Path(path)
    payload = torch.load(target, map_location=map_location, weights_only=False)

    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])

    return {
        "epoch": int(payload.get("epoch", 0)),
        "global_step": int(payload.get("global_step", 0)),
        "metrics": dict(payload.get("metrics", {})),
        "extra": dict(payload.get("extra", {})),
    }
