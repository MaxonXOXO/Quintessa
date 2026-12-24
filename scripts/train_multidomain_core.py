"""Multi-domain pretraining script for Quintessa v5.0 (~100M shared backbone).

Co-trains ONE shared TreeAwarePrefixTransformer backbone paired with isolated
per-cartridge head packs (token_embedding, ChoiceHead, ScoreHead) so domains
with different vocabularies and rule counts share structural reasoning with
zero vocabulary bleed.

Exports:
  - <ckpt-dir>/latest.pt                 (full training state for --resume)
  - <ckpt-dir>/best.pt                   (best epoch full state)
  - <ckpt-dir>/v5_core.pt                (clean frozen-ready QuintessaSystemOne ckpt)
  - <ckpt-dir>/adapters/v5_<name>.pt     (CartridgeAdapter head/emb packs for LocalSolver)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from model.adapter import CartridgeAdapter, save_adapter
from model.heads import ChoiceHead, QuintessaSystemOne, ScoreHead
from model.transformer import ModelConfig, TreeAwarePrefixTransformer
from scripts.checkpoint import load_checkpoint, save_checkpoint_atomic
from scripts.train_supervised import resolve_device
from training.code_dataset import resolve_amp_dtype


@dataclass(frozen=True)
class StepRecord:
    token_ids: tuple[int, ...]
    depths: tuple[int, ...]
    parent_indices: tuple[int, ...]
    legal_positions: tuple[tuple[int, int], ...]
    target_pos: int
    target_rule: int
    score_target: float


class CartridgeHeadPack(nn.Module):
    """Isolated per-cartridge vocabulary embedding and typed Choice/Score heads."""

    def __init__(self, vocab_size: int, num_rules: int, d_model: int) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.num_rules = int(num_rules)
        self.d_model = int(d_model)
        self.token_embedding = nn.Embedding(self.vocab_size, self.d_model)
        self.choice_head = ChoiceHead(self.d_model, self.num_rules)
        self.score_head = ScoreHead(self.d_model)


class MultiDomainCore(nn.Module):
    """One shared TreeAwarePrefixTransformer + nn.ModuleDict of isolated head packs."""

    def __init__(
        self,
        config: ModelConfig,
        cartridge_specs: Mapping[str, tuple[int, int]],
    ) -> None:
        super().__init__()
        self.config = config
        self.cartridge_specs: dict[str, tuple[int, int]] = {
            name: (int(v), int(r)) for name, (v, r) in cartridge_specs.items()
        }
        self.backbone = TreeAwarePrefixTransformer(config)
        self.heads = nn.ModuleDict(
            {
                name: CartridgeHeadPack(vocab_size, num_rules, config.d_model)
                for name, (vocab_size, num_rules) in self.cartridge_specs.items()
            }
        )

    def forward_cartridge(
        self,
        cartridge_name: str,
        token_ids: torch.Tensor,
        depths: torch.Tensor,
        parent_indices: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run shared backbone with cartridge_name's isolated embedding and heads."""
        head: CartridgeHeadPack = self.heads[cartridge_name]  # type: ignore[assignment]
        orig_emb = self.backbone.token_emb
        self.backbone.token_emb = head.token_embedding
        try:
            hidden_states, cls_repr = self.backbone(
                token_ids=token_ids,
                depths=depths,
                parent_indices=parent_indices,
                attention_mask=attention_mask,
            )
        finally:
            self.backbone.token_emb = orig_emb
        return head.choice_head(hidden_states), head.score_head(cls_repr)

    def count_backbone_parameters(self, include_token_emb: bool = False) -> int:
        total = sum(p.numel() for p in self.backbone.parameters())
        if not include_token_emb:
            total -= self.backbone.token_emb.weight.numel()
        return total

    def export_core_and_adapters(
        self,
        ckpt_dir: Path,
        *,
        epoch: int,
        global_step: int,
        metrics: dict[str, Any] | None = None,
        adapter_rank: int = 16,
        adapter_alpha: float = 32.0,
    ) -> tuple[Path, list[Path]]:
        """Atomically export v5_core.pt and per-cartridge v5_<name>.pt adapter files."""
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        adapters_dir = ckpt_dir / "adapters"
        adapters_dir.mkdir(parents=True, exist_ok=True)

        default_name = (
            "python_core"
            if "python_core" in self.cartridge_specs
            else next(iter(self.cartridge_specs))
        )
        default_vocab, default_rules = self.cartridge_specs[default_name]
        base_cfg = ModelConfig(
            vocab_size=default_vocab,
            num_rules=default_rules,
            d_model=self.config.d_model,
            n_heads=self.config.n_heads,
            n_layers=self.config.n_layers,
            d_ff=self.config.d_ff,
            max_seq_len=self.config.max_seq_len,
            max_depth=self.config.max_depth,
            dropout=self.config.dropout,
        )
        export_model = QuintessaSystemOne(base_cfg)
        export_model.backbone.load_state_dict(self.backbone.state_dict())
        default_head: CartridgeHeadPack = self.heads[default_name]  # type: ignore[assignment]
        export_model.backbone.token_emb.load_state_dict(
            default_head.token_embedding.state_dict()
        )
        export_model.choice_head.load_state_dict(default_head.choice_head.state_dict())
        export_model.score_head.load_state_dict(default_head.score_head.state_dict())

        core_path = ckpt_dir / "v5_core.pt"
        save_checkpoint_atomic(
            core_path,
            export_model,
            optimizer=None,
            epoch=epoch,
            global_step=global_step,
            metrics=metrics,
            extra={
                "format": "quintessa_v5_core",
                "default_cartridge": default_name,
                "cartridges": sorted(self.cartridge_specs.keys()),
            },
        )

        adapter_paths: list[Path] = []
        for name, (vocab_size, num_rules) in self.cartridge_specs.items():
            head: CartridgeHeadPack = self.heads[name]  # type: ignore[assignment]
            adapter = CartridgeAdapter(
                vocab_size=vocab_size,
                num_rules=num_rules,
                d_model=self.config.d_model,
                n_layers=self.config.n_layers,
                d_ff=self.config.d_ff,
                rank=adapter_rank,
                alpha=adapter_alpha,
                dropout=0.0,
                cartridge_name=name,
            )
            adapter.token_embedding.load_state_dict(head.token_embedding.state_dict())
            adapter.choice_head.load_state_dict(head.choice_head.state_dict())
            adapter.score_head.load_state_dict(head.score_head.state_dict())
            adapter_path = adapters_dir / f"v5_{name}.pt"
            save_adapter(adapter, adapter_path, metadata={"epoch": epoch, "version": "v5.0"})
            adapter_paths.append(adapter_path)

        return core_path, adapter_paths


def load_multidomain_shards(
    data_dir: Path,
    max_seq_len: int,
) -> tuple[dict[str, tuple[int, int]], dict[str, list[StepRecord]]]:
    """Load JSONL shards and cartridge dimensions from data_dir/manifest.json."""
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing dataset manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    cartridge_specs: dict[str, tuple[int, int]] = {}
    datasets: dict[str, list[StepRecord]] = {}

    for name, info in manifest["cartridges"].items():
        shard_path = data_dir / info["shard"]
        records: list[StepRecord] = []
        with shard_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if len(row["token_ids"]) > max_seq_len:
                    continue
                records.append(
                    StepRecord(
                        token_ids=tuple(int(x) for x in row["token_ids"]),
                        depths=tuple(int(x) for x in row["depths"]),
                        parent_indices=tuple(int(x) for x in row["parent_indices"]),
                        legal_positions=tuple(
                            (int(p), int(r)) for p, r in row["legal_positions"]
                        ),
                        target_pos=int(row["target_pos"]),
                        target_rule=int(row["target_rule"]),
                        score_target=float(row["score_target"]),
                    )
                )
        if not records:
            raise ValueError(f"No usable records found in shard {shard_path}")
        cartridge_specs[name] = (int(info["vocab_size"]), int(info["num_rules"]))
        datasets[name] = records

    return cartridge_specs, datasets


def collate_step_batch(
    batch: Sequence[StepRecord],
    num_rules: int,
    device: torch.device,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    bsz = len(batch)
    max_len = max(len(ex.token_ids) for ex in batch)

    token_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    depths = torch.zeros((bsz, max_len), dtype=torch.long)
    parent_indices = torch.zeros((bsz, max_len), dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    legal_mask = torch.zeros((bsz, max_len, num_rules), dtype=torch.bool)
    target_indices = torch.zeros((bsz,), dtype=torch.long)
    score_targets = torch.zeros((bsz,), dtype=torch.float32)

    for i, ex in enumerate(batch):
        length = len(ex.token_ids)
        token_ids[i, :length] = torch.tensor(ex.token_ids, dtype=torch.long)
        depths[i, :length] = torch.tensor(ex.depths, dtype=torch.long)
        parent_indices[i, :length] = torch.tensor(ex.parent_indices, dtype=torch.long)
        attention_mask[i, :length] = True
        for pos, rid in ex.legal_positions:
            legal_mask[i, pos, rid] = True
        target_indices[i] = ex.target_pos * num_rules + ex.target_rule
        score_targets[i] = ex.score_target

    return (
        token_ids.to(device),
        depths.to(device),
        parent_indices.to(device),
        attention_mask.to(device),
        legal_mask.to(device),
        target_indices.to(device),
        score_targets.to(device),
    )


def _compute_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float,
) -> float:
    if total_steps <= 1:
        return peak_lr
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak_lr - min_lr) * cosine


def _build_round_robin_schedule(
    datasets: Mapping[str, Sequence[StepRecord]],
    batch_size: int,
    rng: random.Random,
) -> list[tuple[str, list[StepRecord]]]:
    """Build interleaved per-cartridge batches so every domain updates steadily."""
    per_cart_batches: dict[str, list[list[StepRecord]]] = {}
    for name, records in datasets.items():
        idxs = list(range(len(records)))
        rng.shuffle(idxs)
        batches: list[list[StepRecord]] = []
        for start in range(0, len(idxs), batch_size):
            batches.append([records[i] for i in idxs[start : start + batch_size]])
        per_cart_batches[name] = batches

    schedule: list[tuple[str, list[StepRecord]]] = []
    max_rounds = max(len(b) for b in per_cart_batches.values())
    cart_names = list(per_cart_batches.keys())
    for r in range(max_rounds):
        order = list(cart_names)
        rng.shuffle(order)
        for name in order:
            batches = per_cart_batches[name]
            if r < len(batches):
                schedule.append((name, batches[r]))
    return schedule


def _read_yaml_training_defaults(config_path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("training"), dict):
        return dict(raw["training"])
    return {}


def train_multidomain_core(
    *,
    config_path: Path,
    data_dir: Path,
    ckpt_dir: Path,
    epochs: int,
    batch_size: int,
    grad_accum_steps: int = 1,
    lr: float | None = None,
    min_lr: float | None = None,
    weight_decay: float | None = None,
    device_str: str = "auto",
    amp_dtype_str: str = "auto",
    resume_path: Path | None = None,
    seed: int = 42,
    adapter_rank: int = 16,
    adapter_alpha: float = 32.0,
) -> dict[str, Any]:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model_cfg = ModelConfig.from_yaml(config_path)
    t_defaults = _read_yaml_training_defaults(config_path)

    peak_lr = float(lr if lr is not None else t_defaults.get("lr", 3e-4))
    floor_lr = float(min_lr if min_lr is not None else t_defaults.get("min_lr", peak_lr * 0.1))
    wd = float(weight_decay if weight_decay is not None else t_defaults.get("weight_decay", 0.1))
    beta1 = float(t_defaults.get("beta1", 0.9))
    beta2 = float(t_defaults.get("beta2", 0.95))
    warmup_ratio = float(t_defaults.get("warmup_ratio", 0.05))
    score_w = float(t_defaults.get("score_loss_weight", 1.0))
    grad_clip = float(t_defaults.get("grad_clip", 1.0))

    device = resolve_device(device_str)
    amp_dtype = resolve_amp_dtype(amp_dtype_str, device)
    use_amp = amp_dtype is not None and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    cartridge_specs, datasets = load_multidomain_shards(data_dir, model_cfg.max_seq_len)
    model = MultiDomainCore(model_cfg, cartridge_specs).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=peak_lr, betas=(beta1, beta2), weight_decay=wd
    )

    start_epoch = 1
    global_step = 0
    best_loss = float("inf")
    if resume_path is not None and resume_path.is_file():
        meta = load_checkpoint(resume_path, model, optimizer=optimizer, map_location=device)
        start_epoch = meta["epoch"] + 1
        global_step = meta["global_step"]
        best_loss = float(meta["metrics"].get("loss", float("inf")))
        print(f"Resumed from {resume_path} (epoch={meta['epoch']}, step={global_step})")

    total_batches_per_epoch = sum(
        math.ceil(len(recs) / batch_size) for recs in datasets.values()
    )
    opt_steps_per_epoch = math.ceil(total_batches_per_epoch / max(1, grad_accum_steps))
    total_opt_steps = max(1, epochs * opt_steps_per_epoch)
    warmup_steps = int(total_opt_steps * warmup_ratio)

    history: list[dict[str, Any]] = []
    rng = random.Random(seed)
    t_start = time.perf_counter()

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        schedule = _build_round_robin_schedule(datasets, batch_size, rng)
        optimizer.zero_grad(set_to_none=True)

        per_cart_stats: dict[str, dict[str, float]] = {
            name: {"policy": 0.0, "score": 0.0, "correct": 0.0, "count": 0.0}
            for name in cartridge_specs
        }

        for micro_idx, (cart_name, batch) in enumerate(schedule):
            _v, num_rules = cartridge_specs[cart_name]
            (
                token_ids,
                depths,
                parent_indices,
                attention_mask,
                legal_mask,
                target_indices,
                score_targets,
            ) = collate_step_batch(batch, num_rules, device)

            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=use_amp,
            ):
                logits, score = model.forward_cartridge(
                    cart_name, token_ids, depths, parent_indices, attention_mask
                )
                bsz, seq_len, r_cnt = logits.shape
                flat_logits = logits.float().reshape(bsz, seq_len * r_cnt)
                flat_legal = legal_mask.reshape(bsz, seq_len * r_cnt)
                masked_logits = flat_logits.masked_fill(~flat_legal, -1e9)
                policy_loss = F.cross_entropy(masked_logits, target_indices)
                score_loss = F.mse_loss(score.float(), score_targets)
                loss = (policy_loss + score_w * score_loss) / max(1, grad_accum_steps)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            with torch.no_grad():
                preds = masked_logits.argmax(dim=-1)
                correct = float((preds == target_indices).sum().item())
                st = per_cart_stats[cart_name]
                st["policy"] += float(policy_loss.item()) * bsz
                st["score"] += float(score_loss.item()) * bsz
                st["correct"] += correct
                st["count"] += float(bsz)

            is_update = (
                (micro_idx + 1) % grad_accum_steps == 0
                or (micro_idx + 1) == len(schedule)
            )
            if is_update:
                cur_lr = _compute_lr(
                    global_step, total_opt_steps, warmup_steps, peak_lr, floor_lr
                )
                for group in optimizer.param_groups:
                    group["lr"] = cur_lr
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

        total_n = sum(st["count"] for st in per_cart_stats.values())
        avg_policy = sum(st["policy"] for st in per_cart_stats.values()) / max(1.0, total_n)
        avg_score = sum(st["score"] for st in per_cart_stats.values()) / max(1.0, total_n)
        avg_loss = avg_policy + score_w * avg_score
        avg_acc = sum(st["correct"] for st in per_cart_stats.values()) / max(1.0, total_n)

        cart_metrics: dict[str, dict[str, float]] = {}
        for name, st in per_cart_stats.items():
            cnt = max(1.0, st["count"])
            cart_metrics[name] = {
                "policy_loss": st["policy"] / cnt,
                "score_loss": st["score"] / cnt,
                "top1_acc": st["correct"] / cnt,
            }

        epoch_metrics: dict[str, Any] = {
            "epoch": epoch,
            "global_step": global_step,
            "loss": avg_loss,
            "policy_loss": avg_policy,
            "score_loss": avg_score,
            "top1_acc": avg_acc,
            "per_cartridge": cart_metrics,
        }
        history.append(epoch_metrics)

        summary = " | ".join(
            f"{n}: p={m['policy_loss']:.3f} s={m['score_loss']:.3f} acc={m['top1_acc']:.2%}"
            for n, m in cart_metrics.items()
        )
        print(
            f"epoch={epoch}/{epochs} loss={avg_loss:.4f} acc={avg_acc:.2%} "
            f"step={global_step} | {summary}"
        )

        save_checkpoint_atomic(
            ckpt_dir / "latest.pt",
            model,
            optimizer=optimizer,
            epoch=epoch,
            global_step=global_step,
            metrics=epoch_metrics,
            extra={"cartridge_specs": cartridge_specs},
        )
        if avg_loss <= best_loss:
            best_loss = avg_loss
            save_checkpoint_atomic(
                ckpt_dir / "best.pt",
                model,
                optimizer=optimizer,
                epoch=epoch,
                global_step=global_step,
                metrics=epoch_metrics,
                extra={"cartridge_specs": cartridge_specs},
            )
            model.export_core_and_adapters(
                ckpt_dir,
                epoch=epoch,
                global_step=global_step,
                metrics=epoch_metrics,
                adapter_rank=adapter_rank,
                adapter_alpha=adapter_alpha,
            )

    # Ensure clean exports exist even if resuming past best epoch
    if not (ckpt_dir / "v5_core.pt").is_file():
        model.export_core_and_adapters(
            ckpt_dir,
            epoch=max(start_epoch - 1, epochs),
            global_step=global_step,
            metrics=(history[-1] if history else {}),
            adapter_rank=adapter_rank,
            adapter_alpha=adapter_alpha,
        )

    return {
        "epochs_completed": epochs,
        "global_step": global_step,
        "best_loss": best_loss,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "history": history,
        "backbone_params_no_tok": model.count_backbone_parameters(include_token_emb=False),
        "backbone_params_total": model.count_backbone_parameters(include_token_emb=True),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Co-train Quintessa v5.0 shared backbone with isolated per-cartridge heads."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/v5_multidomain.yaml"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--min-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--amp-dtype",
        type=str,
        default="auto",
        choices=("auto", "bf16", "fp16", "none"),
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    result = train_multidomain_core(
        config_path=args.config,
        data_dir=args.data_dir,
        ckpt_dir=args.ckpt_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        device_str=args.device,
        amp_dtype_str=args.amp_dtype,
        resume_path=args.resume,
        seed=args.seed,
        adapter_rank=args.lora_rank,
        adapter_alpha=args.lora_alpha,
    )
    print(
        f"Done in {result['elapsed_s']}s | best_loss={result['best_loss']:.4f} "
        f"| backbone_params={result['backbone_params_no_tok']:,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
