"""Train a compact CartridgeAdapter (LoRA + embedding + typed heads) on a frozen backbone.

Supports both transfer learning from a pretrained base checkpoint (--base-ckpt)
and blank-brain ablation (--blank-core) with AdamW and mixed precision.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn.functional as F

from cartridges.base import Cartridge
from cartridges.registry import load_cartridge
from model.adapter import (
    CartridgeAdapter,
    attach_adapter,
    load_adapter,
    save_adapter,
)
from model.heads import QuintessaSystemOne
from model.transformer import ModelConfig
from scripts.checkpoint import load_checkpoint
from scripts.train_supervised import resolve_device
from training.code_dataset import resolve_amp_dtype


@dataclass(frozen=True)
class AdapterStepExample:
    token_ids: tuple[int, ...]
    depths: tuple[int, ...]
    parent_indices: tuple[int, ...]
    legal_positions: tuple[tuple[int, int], ...]
    target_pos: int
    target_rule: int
    score_target: float


def _state_encoding_and_pos_map(
    cartridge: Cartridge,
    state: Any,
    max_seq_len: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], dict[Any, int]]:
    if hasattr(state, "to_tensors_with_paths"):
        tids, deps, parents, path_to_pos = state.to_tensors_with_paths(
            max_seq_len=max_seq_len
        )
        return (
            tuple(int(x) for x in tids),
            tuple(int(x) for x in deps),
            tuple(int(x) for x in parents),
            path_to_pos,
        )
    enc = cartridge.encode(state)
    if len(enc.tokens) > max_seq_len:
        raise ValueError(
            f"Encoded state length {len(enc.tokens)} exceeds max_seq_len {max_seq_len}"
        )
    return enc.tokens, enc.depths, enc.parent_indices, {}


def _resolve_pos(node_ref: Any, path_to_pos: dict[Any, int]) -> int | None:
    if node_ref in path_to_pos:
        return path_to_pos[node_ref]
    if isinstance(node_ref, int):
        return node_ref
    return None


def build_adapter_dataset(
    cartridge: Cartridge,
    num_problems: int,
    max_seq_len: int,
    seed: int = 42,
    tiers: Sequence[int] = (1, 2, 3),
    value_discount: float = 0.92,
    exclude_tasks: set[str] | None = None,
) -> list[AdapterStepExample]:
    """Generate supervised (state, action, value) examples via cartridge.generate_problem."""
    rng = random.Random(seed)
    examples: list[AdapterStepExample] = []
    num_rules = cartridge.manifest.num_rules
    excluded = {t.strip() for t in (exclude_tasks or set()) if t.strip()}

    algo_gen = None
    proc_algo_gen = None
    allowed_algo_tasks: dict[int, list[str]] = {}
    if cartridge.manifest.name == "python_algo" and excluded:
        from cartridges.python_algo.generator import (
            AlgoProblemGenerator,
            ProceduralAlgoGenerator,
        )

        algo_gen = AlgoProblemGenerator(seed=seed, randomize_io=True)
        proc_algo_gen = ProceduralAlgoGenerator(seed=seed + 1, randomize_io=True)
        for t in tiers:
            allowed_algo_tasks[int(t)] = [
                name for name in algo_gen.list_tasks(tier=int(t)) if name not in excluded
            ]

    for idx in range(num_problems):
        tier = int(tiers[idx % len(tiers)])
        spec = None
        if algo_gen is not None and proc_algo_gen is not None:
            tier_allowed = allowed_algo_tasks.get(tier, [])
            if tier_allowed and rng.random() < 0.6:
                spec = algo_gen.generate_problem(task_name=rng.choice(tier_allowed), rng=rng)
            else:
                cands = proc_algo_gen.generate(count=1, exclude_tasks=excluded, max_attempts=250)
                if cands:
                    spec = cands[0]
                elif tier_allowed:
                    spec = algo_gen.generate_problem(task_name=rng.choice(tier_allowed), rng=rng)
        else:
            for _ in range(10):
                cand = cartridge.generate_problem(rng, tier=tier)
                if not excluded or cand.task_name not in excluded:
                    spec = cand
                    break

        if spec is None or not spec.reference_actions:
            continue

        state = cartridge.initial_state(spec)
        total_steps = len(spec.reference_actions)

        for step_idx, target_action in enumerate(spec.reference_actions):
            if cartridge.is_terminal(state):
                break
            try:
                tids, deps, parents, path_to_pos = _state_encoding_and_pos_map(
                    cartridge, state, max_seq_len=max_seq_len
                )
            except ValueError:
                break

            target_node, raw_rule = target_action
            target_rule = int(raw_rule)
            target_pos = _resolve_pos(target_node, path_to_pos)
            if (
                target_pos is None
                or not (0 <= target_pos < len(tids))
                or not (0 <= target_rule < num_rules)
            ):
                break

            legal_positions: list[tuple[int, int]] = []
            for l_node, l_rule in cartridge.legal_actions(state):
                l_pos = _resolve_pos(l_node, path_to_pos)
                l_rid = int(l_rule)
                if (
                    l_pos is not None
                    and 0 <= l_pos < len(tids)
                    and 0 <= l_rid < num_rules
                ):
                    legal_positions.append((l_pos, l_rid))

            if (target_pos, target_rule) not in legal_positions:
                legal_positions.append((target_pos, target_rule))

            dist = max(0, total_steps - step_idx - 1)
            score_target = float(value_discount ** dist)
            examples.append(
                AdapterStepExample(
                    token_ids=tids,
                    depths=deps,
                    parent_indices=parents,
                    legal_positions=tuple(legal_positions),
                    target_pos=target_pos,
                    target_rule=target_rule,
                    score_target=score_target,
                )
            )
            state = cartridge.step(state, target_action)

    return examples


def _collate_batch(
    batch: Sequence[AdapterStepExample],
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
    parent_indices = torch.full((bsz, max_len), -1, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    legal_mask = torch.zeros((bsz, max_len, num_rules), dtype=torch.bool)
    target_indices = torch.zeros(bsz, dtype=torch.long)
    score_targets = torch.zeros(bsz, dtype=torch.float32)

    for b, ex in enumerate(batch):
        seq_len = len(ex.token_ids)
        token_ids[b, :seq_len] = torch.tensor(ex.token_ids, dtype=torch.long)
        depths[b, :seq_len] = torch.tensor(ex.depths, dtype=torch.long)
        parent_indices[b, :seq_len] = torch.tensor(ex.parent_indices, dtype=torch.long)
        attention_mask[b, :seq_len] = True
        for pos, rid in ex.legal_positions:
            legal_mask[b, pos, rid] = True
        target_indices[b] = ex.target_pos * num_rules + ex.target_rule
        score_targets[b] = ex.score_target

    return (
        token_ids.to(device),
        depths.to(device),
        parent_indices.to(device),
        attention_mask.to(device),
        legal_mask.to(device),
        target_indices.to(device),
        score_targets.to(device),
    )


def train_adapter(
    config_path: Path,
    cartridge_name: str,
    out_adapter: Path,
    base_ckpt: Path | None = None,
    blank_core: bool = False,
    resume_path: Path | None = None,
    num_problems: int = 200,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    device_str: str = "auto",
    amp_dtype_str: str = "auto",
    seed: int = 42,
    exclude_tasks: set[str] | None = None,
) -> dict[str, Any]:
    """Train and save a CartridgeAdapter on a frozen QuintessaSystemOne backbone."""
    torch.manual_seed(seed)
    rng = random.Random(seed)

    device = resolve_device(device_str)
    amp_dtype = resolve_amp_dtype(amp_dtype_str, device)

    cartridge = load_cartridge(cartridge_name)
    manifest = cartridge.manifest

    model_cfg = ModelConfig.from_yaml(config_path)
    model = QuintessaSystemOne(model_cfg).to(device)
    if not blank_core:
        if base_ckpt is None:
            raise ValueError("--base-ckpt is required unless --blank-core is set")
        load_checkpoint(base_ckpt, model, optimizer=None, map_location=device)

    # Freeze all shared base backbone and original head parameters.
    for p in model.parameters():
        p.requires_grad = False

    if resume_path is not None:
        adapter, _ = load_adapter(resume_path, device=device)
    else:
        adapter = CartridgeAdapter.from_model(
            model,
            vocab_size=manifest.vocab_size,
            num_rules=manifest.num_rules,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            cartridge_name=manifest.name,
        )

    attach_adapter(model, adapter)
    for p in adapter.parameters():
        p.requires_grad = True

    trainable_params = adapter.count_parameters()
    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=lr, weight_decay=weight_decay
    )

    examples = build_adapter_dataset(
        cartridge=cartridge,
        num_problems=num_problems,
        max_seq_len=model_cfg.max_seq_len,
        seed=seed,
        exclude_tasks=exclude_tasks,
    )
    if not examples:
        raise RuntimeError(
            f"Cartridge {cartridge_name!r} generated zero trainable step examples"
        )

    t0 = time.perf_counter()
    last_loss = 0.0
    last_policy_loss = 0.0
    last_score_loss = 0.0
    model.train()

    for epoch in range(epochs):
        rng.shuffle(examples)
        epoch_loss = 0.0
        epoch_policy = 0.0
        epoch_score = 0.0
        num_batches = 0

        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            (
                token_ids,
                depths,
                parent_indices,
                attention_mask,
                legal_mask,
                target_indices,
                score_targets,
            ) = _collate_batch(batch, num_rules=manifest.num_rules, device=device)

            optimizer.zero_grad(set_to_none=True)

            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    out = model(
                        token_ids=token_ids,
                        depths=depths,
                        parent_indices=parent_indices,
                        attention_mask=attention_mask,
                        legal_mask=legal_mask,
                    )
            else:
                out = model(
                    token_ids=token_ids,
                    depths=depths,
                    parent_indices=parent_indices,
                    attention_mask=attention_mask,
                    legal_mask=legal_mask,
                )

            flat_logits = out.choice_logits.float().reshape(len(batch), -1)
            flat_mask = legal_mask.reshape(len(batch), -1)
            masked_logits = flat_logits.masked_fill(~flat_mask, -1e9)
            policy_loss = F.cross_entropy(masked_logits, target_indices)
            score_loss = F.mse_loss(out.score.float(), score_targets)
            loss = policy_loss + score_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += float(loss.item())
            epoch_policy += float(policy_loss.item())
            epoch_score += float(score_loss.item())
            num_batches += 1

        last_loss = epoch_loss / max(1, num_batches)
        last_policy_loss = epoch_policy / max(1, num_batches)
        last_score_loss = epoch_score / max(1, num_batches)
        print(
            f"epoch={epoch + 1}/{epochs} "
            f"loss={last_loss:.4f} policy={last_policy_loss:.4f} score={last_score_loss:.4f}"
        )

    elapsed_s = time.perf_counter() - t0
    metadata = {
        "cartridge": manifest.name,
        "cartridge_version": manifest.version,
        "blank_core": bool(blank_core),
        "base_ckpt": None if blank_core else str(base_ckpt),
        "trainable_params": trainable_params,
        "num_problems": num_problems,
        "num_examples": len(examples),
        "epochs": epochs,
        "final_loss": last_loss,
        "final_policy_loss": last_policy_loss,
        "final_score_loss": last_score_loss,
        "elapsed_s": elapsed_s,
    }
    save_adapter(adapter, out_adapter, metadata=metadata)
    print(
        f"Saved adapter to {out_adapter} "
        f"(trainable_params={trainable_params:,}, examples={len(examples)}, time={elapsed_s:.2f}s)"
    )
    return metadata


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a hot-swappable Quintessa CartridgeAdapter")
    p.add_argument("--config", type=Path, default=Path("configs/v3_synthesis.yaml"))
    p.add_argument("--base-ckpt", type=Path, default=Path("checkpoints/v35_best.pt"))
    p.add_argument(
        "--blank-core",
        action="store_true",
        help="Use a randomly initialized frozen backbone instead of loading --base-ckpt",
    )
    p.add_argument("--cartridge", type=str, default="python_core")
    p.add_argument("--out-adapter", type=Path, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--num-problems", type=int, default=200)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--amp-dtype", choices=("auto", "bf16", "fp16", "none"), default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--exclude-tasks",
        type=str,
        default="",
        help="Comma-separated benchmark task names to exclude for OOD evaluation",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_path = (
        args.out_adapter
        if args.out_adapter is not None
        else Path("checkpoints/adapters") / f"{args.cartridge}.pt"
    )
    excluded = {t.strip() for t in args.exclude_tasks.split(",") if t.strip()}
    train_adapter(
        config_path=args.config,
        cartridge_name=args.cartridge,
        out_adapter=out_path,
        base_ckpt=args.base_ckpt,
        blank_core=args.blank_core,
        resume_path=args.resume,
        num_problems=args.num_problems,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        rank=args.rank,
        alpha=args.alpha,
        dropout=args.dropout,
        device_str=args.device,
        amp_dtype_str=args.amp_dtype,
        seed=args.seed,
        exclude_tasks=excluded or None,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
