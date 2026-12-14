"""Tree-aware prefix Transformer backbone for Quintessa System 1."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import yaml


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters for the Tree-Aware Prefix Transformer and typed heads."""

    vocab_size: int = 39
    num_rules: int = 18
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int = 1024
    max_seq_len: int = 128
    max_depth: int = 32
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.vocab_size < 1 or self.num_rules < 1:
            raise ValueError("vocab_size and num_rules must be >= 1")
        if self.max_seq_len < 1 or self.max_depth < 1:
            raise ValueError("max_seq_len and max_depth must be >= 1")

    @classmethod
    def from_yaml(cls, path: str | Path) -> ModelConfig:
        """Load ModelConfig from a YAML file (reads top-level 'model' section if present)."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        section = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        return cls(
            vocab_size=int(section["vocab_size"]),
            num_rules=int(section["num_rules"]),
            d_model=int(section["d_model"]),
            n_heads=int(section["n_heads"]),
            n_layers=int(section["n_layers"]),
            d_ff=int(section["d_ff"]),
            max_seq_len=int(section["max_seq_len"]),
            max_depth=int(section["max_depth"]),
            dropout=float(section["dropout"]),
        )


class TreeAwarePrefixTransformer(nn.Module):
    """Pre-LN Transformer Encoder with token, position, depth, and parent-offset embeddings."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.depth_emb = nn.Embedding(config.max_depth, config.d_model)
        self.parent_offset_emb = nn.Embedding(config.max_seq_len, config.d_model)

        self.emb_norm = nn.LayerNorm(config.d_model)
        self.emb_dropout = nn.Dropout(config.dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.d_ff,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.n_layers,
            enable_nested_tensor=False,
        )

    def forward(
        self,
        token_ids: torch.Tensor,
        depths: torch.Tensor,
        parent_indices: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of prefix AST sequences.

        Returns (hidden_states, cls_repr) with shapes (B, L, d_model) and (B, d_model).
        """
        batch_size, seq_len = token_ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.config.max_seq_len}"
            )

        mask_bool = attention_mask.to(dtype=torch.bool)
        device = token_ids.device

        positions = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(
            batch_size, seq_len
        )
        clamped_depths = torch.where(
            mask_bool,
            depths.clamp(0, self.config.max_depth - 1),
            torch.zeros_like(depths),
        )

        valid_parent = mask_bool & (parent_indices >= 0)
        raw_offset = positions - parent_indices
        parent_offset = torch.where(
            valid_parent,
            raw_offset,
            torch.zeros_like(raw_offset),
        ).clamp(0, self.config.max_seq_len - 1)

        safe_token_ids = torch.where(mask_bool, token_ids, torch.zeros_like(token_ids))

        x = (
            self.token_emb(safe_token_ids)
            + self.pos_emb(positions)
            + self.depth_emb(clamped_depths)
            + self.parent_offset_emb(parent_offset)
        )
        x = self.emb_dropout(self.emb_norm(x))
        x = x * mask_bool.unsqueeze(-1).to(dtype=x.dtype)

        hidden_states = self.encoder(x, src_key_padding_mask=~mask_bool)
        cls_repr = hidden_states[:, 0, :]
        return hidden_states, cls_repr
