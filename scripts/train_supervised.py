"""Supervised warm-start training script for Quintessa System 1."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import sympy as sp
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import yaml

from data.generator import ProblemGenerator, solve_with_bfs
from data.replay_buffer import ReplayBuffer, TrajectoryRecord
from env.rules import get_legal_actions
from env.state import IntegralState
from env.tokenizer import DEFAULT_VOCAB, encode_expr
from model.heads import QuintessaSystemOne, SystemOneOutput
from model.transformer import ModelConfig
from scripts.checkpoint import load_checkpoint, save_checkpoint_atomic


@dataclass(frozen=True)
class TrainingConfig:
    """Training hyperparameters loaded from the 'training' YAML section."""

    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 1e-2
    score_loss_weight: float = 1.0
    value_discount: float = 0.9
    grad_clip: float = 1.0

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainingConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        section = raw.get("training", {}) if isinstance(raw, dict) else {}
        return cls(
            batch_size=int(section.get("batch_size", 64)),
            lr=float(section.get("lr", 3e-4)),
            weight_decay=float(section.get("weight_decay", 1e-2)),
            score_loss_weight=float(section.get("score_loss_weight", 1.0)),
            value_discount=float(section.get("value_discount", 0.9)),
            grad_clip=float(section.get("grad_clip", 1.0)),
        )


class TrajectoryStepDataset(Dataset):
    """Converts ReplayBuffer TrajectoryRecords into supervised (state -> action, score) steps."""

    def __init__(
        self,
        records: Sequence[TrajectoryRecord],
        max_seq_len: int = 128,
        num_rules: int = 18,
        value_discount: float = 0.9,
    ) -> None:
        self.max_seq_len = max_seq_len
        self.num_rules = num_rules
        self.samples: list[dict[str, Any]] = []

        for record in records:
            target_integrand = sp.sympify(record.integrand_srepr)
            for step in record.steps:
                expr = sp.sympify(step["expr_srepr"])
                tok = encode_expr(expr, add_cls=True)
                seq_len = len(tok)
                if seq_len > max_seq_len:
                    continue

                path_to_pos: dict[tuple[int, ...], int] = {}
                for pos, ref in enumerate(tok.node_refs):
                    if ref is not None:
                        path_to_pos[ref.ast_path] = pos

                target_path = tuple(int(i) for i in step["ast_path"])
                rule_id = int(step["rule_id"])
                target_pos = path_to_pos.get(target_path)
                if target_pos is None or not (0 <= rule_id < num_rules):
                    continue

                legal_mask = torch.zeros((seq_len, num_rules), dtype=torch.bool)
                state = IntegralState(expr=expr, target_integrand=target_integrand)
                for ast_path, rid in get_legal_actions(state):
                    pos = path_to_pos.get(ast_path)
                    if pos is not None and 0 <= int(rid) < num_rules:
                        legal_mask[pos, int(rid)] = True
                # Fallback guarantee so the ground-truth action is always legal.
                legal_mask[target_pos, rule_id] = True

                steps_remaining = max(0, int(step["steps_remaining"]))
                score_target = float(value_discount**steps_remaining)
                target_action_idx = target_pos * num_rules + rule_id

                self.samples.append(
                    {
                        "token_ids": torch.tensor(tok.token_ids, dtype=torch.long),
                        "depths": torch.tensor(tok.depths, dtype=torch.long),
                        "parent_indices": torch.tensor(tok.parent_indices, dtype=torch.long),
                        "legal_mask": legal_mask,
                        "target_action_idx": target_action_idx,
                        "score_target": score_target,
                    }
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


def make_collate_fn(max_seq_len: int, num_rules: int):
    """Create a collate_fn capping batch sequence length at max_seq_len."""

    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch_size = len(batch)
        max_len = min(max(len(item["token_ids"]) for item in batch), max_seq_len)

        token_ids = torch.full(
            (batch_size, max_len), DEFAULT_VOCAB.pad_id, dtype=torch.long
        )
        depths = torch.zeros((batch_size, max_len), dtype=torch.long)
        parent_indices = torch.full((batch_size, max_len), -1, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
        legal_mask = torch.zeros((batch_size, max_len, num_rules), dtype=torch.bool)
        target_action_idx = torch.zeros(batch_size, dtype=torch.long)
        score_target = torch.zeros(batch_size, dtype=torch.float32)

        for b, item in enumerate(batch):
            seq_len = min(len(item["token_ids"]), max_len)
            token_ids[b, :seq_len] = item["token_ids"][:seq_len]
            depths[b, :seq_len] = item["depths"][:seq_len]
            parent_indices[b, :seq_len] = item["parent_indices"][:seq_len]
            attention_mask[b, :seq_len] = True
            legal_mask[b, :seq_len] = item["legal_mask"][:seq_len]
            target_action_idx[b] = int(item["target_action_idx"])
            score_target[b] = float(item["score_target"])

        return {
            "token_ids": token_ids,
            "depths": depths,
            "parent_indices": parent_indices,
            "attention_mask": attention_mask,
            "legal_mask": legal_mask,
            "target_action_idx": target_action_idx,
            "score_target": score_target,
        }

    return collate_fn


def compute_supervised_loss(
    output: SystemOneOutput,
    target_action_idx: torch.Tensor,
    legal_mask: torch.Tensor,
    score_target: torch.Tensor,
    score_loss_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute masked Choice cross-entropy + Score MSE loss and top-1 accuracy."""
    batch_size, seq_len, num_rules = output.choice_logits.shape
    flat_logits = output.choice_logits.reshape(batch_size, seq_len * num_rules)
    flat_mask = legal_mask.to(dtype=torch.bool, device=flat_logits.device).reshape(
        batch_size, seq_len * num_rules
    )
    masked_logits = flat_logits.masked_fill(~flat_mask, -1e9)

    choice_loss = F.cross_entropy(masked_logits, target_action_idx)
    score_loss = F.mse_loss(
        output.score,
        score_target.to(dtype=output.score.dtype, device=output.score.device),
    )
    total_loss = choice_loss + score_loss_weight * score_loss

    with torch.no_grad():
        preds = masked_logits.argmax(dim=-1)
        top1_acc = (preds == target_action_idx).float().mean()

    return total_loss, choice_loss, score_loss, top1_acc


def resolve_device(device_arg: str) -> torch.device:
    """Resolve 'auto', 'cpu', or 'cuda' into a torch.device."""
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def build_or_load_buffer(
    buffer_path: Path,
    problems_per_tier: int,
    tiers: Sequence[int],
    bfs_max_depth: int,
    bfs_max_expansions: int,
    seed: int,
) -> ReplayBuffer:
    """Load existing JSONL replay buffer or generate & solve a fresh BFS buffer."""
    if buffer_path.exists():
        return ReplayBuffer.load_jsonl(buffer_path)

    gen = ProblemGenerator(seed=seed)
    buf = ReplayBuffer()
    for tier in tiers:
        for prob in gen.generate_batch(problems_per_tier, tier=int(tier)):
            solved = solve_with_bfs(
                prob.integrand,
                max_depth=bfs_max_depth,
                max_expansions=bfs_max_expansions,
                var=gen.var,
            )
            if solved is not None:
                buf.add_solved_state(solved, tier=int(tier), source="bfs")

    buf.save_jsonl(buffer_path)
    return buf


def train_supervised(
    config_path: Path,
    ckpt_dir: Path,
    buffer_path: Path,
    problems_per_tier: int = 100,
    epochs: int = 10,
    batch_size: int | None = None,
    seed: int = 42,
    device: str = "auto",
    resume: bool = False,
) -> dict[str, Any]:
    """Run supervised warm-start training and save latest/best checkpoints atomically."""
    torch.manual_seed(seed)
    raw_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_cfg = ModelConfig.from_yaml(config_path)
    train_cfg = TrainingConfig.from_yaml(config_path)
    curr_cfg = raw_cfg.get("curriculum", {}) if isinstance(raw_cfg, dict) else {}

    effective_bs = int(batch_size) if batch_size is not None else train_cfg.batch_size
    tiers = tuple(int(t) for t in curr_cfg.get("tiers", (1, 2, 3)))
    bfs_depth = int(curr_cfg.get("bfs_max_depth", 5))
    bfs_exp = int(curr_cfg.get("bfs_max_expansions", 120))

    buf = build_or_load_buffer(
        buffer_path=buffer_path,
        problems_per_tier=problems_per_tier,
        tiers=tiers,
        bfs_max_depth=bfs_depth,
        bfs_max_expansions=bfs_exp,
        seed=seed,
    )
    dataset = TrajectoryStepDataset(
        buf.records,
        max_seq_len=model_cfg.max_seq_len,
        num_rules=model_cfg.num_rules,
        value_discount=train_cfg.value_discount,
    )
    if len(dataset) == 0:
        raise RuntimeError("TrajectoryStepDataset is empty; no solved steps to train on")

    torch_device = resolve_device(device)
    model = QuintessaSystemOne(model_cfg).to(torch_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs)
    )

    start_epoch = 1
    global_step = 0
    best_loss = float("inf")
    latest_path = ckpt_dir / "latest.pt"
    best_path = ckpt_dir / "best.pt"

    if resume:
        if not latest_path.exists():
            raise FileNotFoundError(f"Cannot resume: {latest_path} does not exist")
        meta = load_checkpoint(latest_path, model, optimizer=optimizer, map_location=torch_device)
        start_epoch = int(meta["epoch"]) + 1
        global_step = int(meta["global_step"])
        best_loss = float(meta["extra"].get("best_loss", float("inf")))
        sched_state = meta["extra"].get("scheduler_state_dict")
        if sched_state is not None:
            scheduler.load_state_dict(sched_state)

    loader = DataLoader(
        dataset,
        batch_size=effective_bs,
        shuffle=True,
        collate_fn=make_collate_fn(model_cfg.max_seq_len, model_cfg.num_rules),
    )

    history: list[dict[str, float]] = []
    final_epoch = start_epoch - 1

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        total_loss_sum = 0.0
        choice_loss_sum = 0.0
        score_loss_sum = 0.0
        acc_sum = 0.0
        num_items = 0

        for batch in loader:
            token_ids = batch["token_ids"].to(torch_device)
            depths = batch["depths"].to(torch_device)
            parent_indices = batch["parent_indices"].to(torch_device)
            attention_mask = batch["attention_mask"].to(torch_device)
            legal_mask = batch["legal_mask"].to(torch_device)
            target_action_idx = batch["target_action_idx"].to(torch_device)
            score_target = batch["score_target"].to(torch_device)

            optimizer.zero_grad(set_to_none=True)
            out = model(
                token_ids=token_ids,
                depths=depths,
                parent_indices=parent_indices,
                attention_mask=attention_mask,
                legal_mask=legal_mask,
            )
            total_loss, choice_loss, score_loss, top1_acc = compute_supervised_loss(
                output=out,
                target_action_idx=target_action_idx,
                legal_mask=legal_mask,
                score_target=score_target,
                score_loss_weight=train_cfg.score_loss_weight,
            )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            optimizer.step()
            global_step += 1

            bs = token_ids.shape[0]
            total_loss_sum += float(total_loss.item()) * bs
            choice_loss_sum += float(choice_loss.item()) * bs
            score_loss_sum += float(score_loss.item()) * bs
            acc_sum += float(top1_acc.item()) * bs
            num_items += bs

        scheduler.step()
        avg_total = total_loss_sum / num_items
        avg_choice = choice_loss_sum / num_items
        avg_score = score_loss_sum / num_items
        avg_acc = acc_sum / num_items
        cur_lr = float(optimizer.param_groups[0]["lr"])

        metrics = {
            "epoch": float(epoch),
            "total_loss": avg_total,
            "choice_loss": avg_choice,
            "score_loss": avg_score,
            "top1_acc": avg_acc,
            "lr": cur_lr,
        }
        history.append(metrics)
        final_epoch = epoch

        print(
            f"[Epoch {epoch}/{epochs}] "
            f"loss={avg_total:.4f} (choice={avg_choice:.4f}, score={avg_score:.4f}) "
            f"top1_acc={avg_acc:.3f} lr={cur_lr:.2e}"
        )

        if avg_total < best_loss:
            best_loss = avg_total
            save_checkpoint_atomic(
                best_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                global_step=global_step,
                metrics=metrics,
                extra={
                    "best_loss": best_loss,
                    "scheduler_state_dict": scheduler.state_dict(),
                },
            )

        save_checkpoint_atomic(
            latest_path,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            global_step=global_step,
            metrics=metrics,
            extra={
                "best_loss": best_loss,
                "scheduler_state_dict": scheduler.state_dict(),
            },
        )

    return {
        "final_epoch": final_epoch,
        "global_step": global_step,
        "best_loss": best_loss,
        "num_samples": len(dataset),
        "history": history,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Supervised warm-start training for Quintessa System 1"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/v1_integration.yaml"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/supervised"))
    parser.add_argument(
        "--buffer-path", type=Path, default=Path("replay_buffers/bfs_warmstart.jsonl")
    )
    parser.add_argument("--problems-per-tier", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    train_supervised(
        config_path=args.config,
        ckpt_dir=args.ckpt_dir,
        buffer_path=args.buffer_path,
        problems_per_tier=args.problems_per_tier,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
