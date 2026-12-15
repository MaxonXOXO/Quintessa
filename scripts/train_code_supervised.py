"""AMP-enabled supervised warm-start training for Quintessa v3 program synthesis."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
from torch.utils.data import DataLoader

from model.heads import QuintessaSystemOne
from model.transformer import ModelConfig
from scripts.checkpoint import load_checkpoint, save_checkpoint_atomic
from scripts.train_supervised import TrainingConfig, resolve_device
from search.mcts import SearchConfig
from training.code_dataset import (
    CodeStepDataset,
    compute_code_loss,
    load_code_trajectories,
    make_code_collate_fn,
    resolve_amp_dtype,
)


def train_code_supervised(
    config_path: Path,
    ckpt_dir: Path,
    buffer_path: Path,
    epochs: int = 25,
    batch_size: int = 64,
    device: str = "auto",
    amp_dtype: str = "auto",
    seed: int = 42,
    resume: bool = False,
    label_smoothing: float = 0.05,
) -> dict[str, Any]:
    """Run AMP-accelerated supervised training on CodeTrajectoryRecords."""
    if not buffer_path.exists():
        raise FileNotFoundError(f"Supervised buffer not found: {buffer_path}")

    torch.manual_seed(seed)
    model_cfg = ModelConfig.from_yaml(config_path)
    train_cfg = TrainingConfig.from_yaml(config_path)
    search_cfg = SearchConfig.from_yaml(config_path)

    records = load_code_trajectories(buffer_path)
    dataset = CodeStepDataset(
        records=records,
        max_seq_len=model_cfg.max_seq_len,
        num_rules=model_cfg.num_rules,
        value_discount=train_cfg.value_discount,
        max_steps=search_cfg.max_steps,
    )
    if len(dataset) == 0:
        raise RuntimeError("CodeStepDataset is empty; no steps to train on")

    torch_device = resolve_device(device)
    resolved_amp = resolve_amp_dtype(amp_dtype, torch_device)
    use_autocast = resolved_amp is not None and torch_device.type == "cuda"
    use_scaler = use_autocast and resolved_amp == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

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
        meta = load_checkpoint(
            latest_path, model, optimizer=optimizer, map_location=torch_device
        )
        start_epoch = int(meta["epoch"]) + 1
        global_step = int(meta["global_step"])
        best_loss = float(meta["extra"].get("best_loss", float("inf")))
        sched_state = meta["extra"].get("scheduler_state_dict")
        if sched_state is not None:
            scheduler.load_state_dict(sched_state)

    effective_bs = int(batch_size) if batch_size > 0 else train_cfg.batch_size
    loader = DataLoader(
        dataset,
        batch_size=effective_bs,
        shuffle=True,
        collate_fn=make_code_collate_fn(model_cfg.max_seq_len, model_cfg.num_rules),
    )

    history: list[dict[str, float]] = []
    final_epoch = start_epoch - 1

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        total_loss_sum = 0.0
        choice_loss_sum = 0.0
        score_loss_sum = 0.0
        acc_sum = 0.0
        choice_items = 0
        total_items = 0

        for batch in loader:
            token_ids = batch["token_ids"].to(torch_device)
            depths = batch["depths"].to(torch_device)
            parent_indices = batch["parent_indices"].to(torch_device)
            attention_mask = batch["attention_mask"].to(torch_device)
            legal_mask = batch["legal_mask"].to(torch_device)
            target_action_idx = batch["target_action_idx"].to(torch_device)
            target_score = batch["target_score"].to(torch_device)

            optimizer.zero_grad(set_to_none=True)
            if use_autocast:
                with torch.amp.autocast(device_type="cuda", dtype=resolved_amp):
                    out = model(
                        token_ids=token_ids,
                        depths=depths,
                        parent_indices=parent_indices,
                        attention_mask=attention_mask,
                        legal_mask=legal_mask,
                    )
                    total_loss, choice_loss, score_loss, top1_acc = compute_code_loss(
                        output=out,
                        target_action_idx=target_action_idx,
                        legal_mask=legal_mask,
                        target_score=target_score,
                        score_loss_weight=train_cfg.score_loss_weight,
                        label_smoothing=label_smoothing,
                    )
            else:
                out = model(
                    token_ids=token_ids,
                    depths=depths,
                    parent_indices=parent_indices,
                    attention_mask=attention_mask,
                    legal_mask=legal_mask,
                )
                total_loss, choice_loss, score_loss, top1_acc = compute_code_loss(
                    output=out,
                    target_action_idx=target_action_idx,
                    legal_mask=legal_mask,
                    target_score=target_score,
                    score_loss_weight=train_cfg.score_loss_weight,
                    label_smoothing=label_smoothing,
                )

            if use_scaler:
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
                optimizer.step()

            global_step += 1
            bs = int(token_ids.shape[0])
            valid_cnt = int((target_action_idx >= 0).sum().item())
            total_loss_sum += float(total_loss.item()) * bs
            choice_loss_sum += float(choice_loss.item()) * max(1, valid_cnt)
            score_loss_sum += float(score_loss.item()) * bs
            acc_sum += float(top1_acc.item()) * valid_cnt
            total_items += bs
            choice_items += valid_cnt

        scheduler.step()
        avg_total = total_loss_sum / max(1, total_items)
        avg_choice = choice_loss_sum / max(1, choice_items) if choice_items > 0 else 0.0
        avg_score = score_loss_sum / max(1, total_items)
        avg_acc = acc_sum / max(1, choice_items) if choice_items > 0 else 0.0
        cur_lr = float(optimizer.param_groups[0]["lr"])

        metrics = {
            "loss": avg_total,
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
            f"top1_acc={avg_acc:.4f} lr={cur_lr:.2e}"
        )

        extra = {
            "best_loss": min(best_loss, avg_total),
            "scheduler_state_dict": scheduler.state_dict(),
        }
        if avg_total < best_loss:
            best_loss = avg_total
            save_checkpoint_atomic(
                best_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                global_step=global_step,
                metrics=metrics,
                extra=extra,
            )

        save_checkpoint_atomic(
            latest_path,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            global_step=global_step,
            metrics=metrics,
            extra=extra,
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
        description="Supervised warm-start training for Quintessa v3 program synthesis"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/v3_synthesis.yaml"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/code_supervised"))
    parser.add_argument("--buffer-path", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--amp-dtype", choices=("auto", "bf16", "fp16", "none"), default="auto"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    train_code_supervised(
        config_path=args.config,
        ckpt_dir=args.ckpt_dir,
        buffer_path=args.buffer_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=args.device,
        amp_dtype=args.amp_dtype,
        seed=args.seed,
        resume=args.resume,
        label_smoothing=args.label_smoothing,
    )


if __name__ == "__main__":
    main()
