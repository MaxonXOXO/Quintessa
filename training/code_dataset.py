"""PyTorch dataset, JSONL serialization, collation, and loss for Quintessa v3."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from env_code.state import CodeSynthesisState
from env_code.tokenizer import CODE_VOCAB
from model.heads import SystemOneOutput


@dataclass(frozen=True)
class CodeTrajectoryRecord:
    """Serialized program synthesis trajectory for supervised and self-play training."""

    problem_id: str
    tier: int
    task_name: str
    io_examples: list[tuple[tuple, object]]
    actions: list[tuple[list[int], int]]
    solved: bool
    final_pass_ratio: float
    soft_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize record into JSON-compatible dictionary."""
        effective_soft = (
            float(self.soft_score)
            if self.soft_score is not None
            else float(self.final_pass_ratio)
        )
        return {
            "problem_id": str(self.problem_id),
            "tier": int(self.tier),
            "task_name": str(self.task_name),
            "io_examples": [[list(inp), out] for inp, out in self.io_examples],
            "actions": [
                [[int(i) for i in path], int(rid)] for path, rid in self.actions
            ],
            "solved": bool(self.solved),
            "final_pass_ratio": float(self.final_pass_ratio),
            "soft_score": effective_soft,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CodeTrajectoryRecord:
        """Deserialize record from a parsed JSON object."""
        io_examples = [
            (tuple(pair[0]), pair[1]) for pair in raw.get("io_examples", [])
        ]
        actions = [
            ([int(i) for i in act[0]], int(act[1])) for act in raw.get("actions", [])
        ]
        pass_ratio = float(
            raw.get("final_pass_ratio", 1.0 if raw["solved"] else 0.0)
        )
        raw_soft = raw.get("soft_score")
        soft_val = float(raw_soft) if raw_soft is not None else pass_ratio
        return cls(
            problem_id=str(raw["problem_id"]),
            tier=int(raw["tier"]),
            task_name=str(raw["task_name"]),
            io_examples=io_examples,
            actions=actions,
            solved=bool(raw["solved"]),
            final_pass_ratio=pass_ratio,
            soft_score=soft_val,
        )


def save_code_trajectories(
    path: Path | str,
    records: Sequence[CodeTrajectoryRecord],
) -> Path:
    """Atomically write CodeTrajectoryRecords to JSONL via *.tmp + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp")

    with tmp_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), separators=(",", ":")) + "\n")
        fh.flush()
        os.fsync(fh.fileno())

    os.replace(tmp_path, target)
    return target


def load_code_trajectories(path: Path | str) -> list[CodeTrajectoryRecord]:
    """Load CodeTrajectoryRecords from a JSONL file."""
    target = Path(path)
    records: list[CodeTrajectoryRecord] = []
    with target.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(CodeTrajectoryRecord.from_dict(json.loads(stripped)))
    return records


class CodeStepDataset(Dataset):
    """Replays CodeTrajectoryRecords into per-step (AST state -> action, score) samples."""

    def __init__(
        self,
        records: Sequence[CodeTrajectoryRecord],
        max_seq_len: int = 384,
        num_rules: int = 28,
        value_discount: float = 0.92,
        max_steps: int = 24,
        max_depth: int = 12,
    ) -> None:
        self.max_seq_len = int(max_seq_len)
        self.num_rules = int(num_rules)
        self.value_discount = float(value_discount)
        self.samples: list[dict[str, Any]] = []

        for rec in records:
            state = CodeSynthesisState.from_problem(
                rec.io_examples,
                max_steps=max(int(max_steps), len(rec.actions) + 1),
                max_depth=max_depth,
            )
            total_steps = len(rec.actions)

            partial_val = (
                float(rec.soft_score)
                if rec.soft_score is not None
                else float(rec.final_pass_ratio)
            )
            if total_steps == 0 and not rec.solved:
                self._append_sample(
                    state=state,
                    target_path=None,
                    target_rule_id=None,
                    target_score=partial_val * 0.5,
                )
                continue

            for step_idx, (raw_path, raw_rid) in enumerate(rec.actions):
                target_path = tuple(int(i) for i in raw_path)
                rule_id = int(raw_rid)
                if rec.solved:
                    steps_remaining = max(1, total_steps - step_idx)
                    target_score = float(self.value_discount**steps_remaining)
                    self._append_sample(
                        state=state,
                        target_path=target_path,
                        target_rule_id=rule_id,
                        target_score=target_score,
                    )
                else:
                    target_score = partial_val * 0.5
                    self._append_sample(
                        state=state,
                        target_path=None,
                        target_rule_id=None,
                        target_score=target_score,
                    )

                try:
                    state = state.apply_action((target_path, rule_id))
                except Exception:
                    break

    def _append_sample(
        self,
        state: CodeSynthesisState,
        target_path: tuple[int, ...] | None,
        target_rule_id: int | None,
        target_score: float,
    ) -> None:
        try:
            tids, depths, parents, path_to_pos = state.to_tensors_with_paths(
                max_seq_len=self.max_seq_len
            )
        except ValueError:
            return

        seq_len = len(tids)
        legal_node_indices: list[int] = []
        legal_rule_ids: list[int] = []
        for ast_path, rid in state.get_legal_actions():
            pos = path_to_pos.get(ast_path)
            rid_int = int(rid)
            if pos is not None and 0 <= rid_int < self.num_rules:
                legal_node_indices.append(pos)
                legal_rule_ids.append(rid_int)

        if target_path is not None and target_rule_id is not None:
            target_pos = path_to_pos.get(target_path)
            if target_pos is None or not (0 <= target_rule_id < self.num_rules):
                return
            if not any(
                n == target_pos and r == target_rule_id
                for n, r in zip(legal_node_indices, legal_rule_ids)
            ):
                legal_node_indices.append(target_pos)
                legal_rule_ids.append(target_rule_id)
            target_action_idx = target_pos * self.num_rules + target_rule_id
        else:
            target_action_idx = -1

        self.samples.append(
            {
                "token_ids": torch.tensor(tids, dtype=torch.long),
                "depths": torch.tensor(depths, dtype=torch.long),
                "parent_indices": torch.tensor(parents, dtype=torch.long),
                "legal_node_indices": legal_node_indices,
                "legal_rule_ids": legal_rule_ids,
                "seq_len": seq_len,
                "target_action_idx": int(target_action_idx),
                "target_score": float(max(0.0, min(1.0, target_score))),
            }
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


def collate_code_batch(
    batch: list[dict[str, Any]],
    max_seq_len: int = 384,
    num_rules: int = 28,
) -> dict[str, torch.Tensor]:
    """Pad variable-length CodeStepDataset samples into a single batch dict."""
    batch_size = len(batch)
    max_len = min(max(len(item["token_ids"]) for item in batch), max_seq_len)

    token_ids = torch.full((batch_size, max_len), CODE_VOCAB.pad_id, dtype=torch.long)
    depths = torch.zeros((batch_size, max_len), dtype=torch.long)
    parent_indices = torch.full((batch_size, max_len), -1, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
    legal_mask = torch.zeros((batch_size, max_len, num_rules), dtype=torch.bool)
    target_action_idx = torch.full((batch_size,), -1, dtype=torch.long)
    target_score = torch.zeros((batch_size,), dtype=torch.float32)

    for b, item in enumerate(batch):
        seq_len = min(len(item["token_ids"]), max_len)
        token_ids[b, :seq_len] = item["token_ids"][:seq_len]
        depths[b, :seq_len] = item["depths"][:seq_len]
        parent_indices[b, :seq_len] = item["parent_indices"][:seq_len]
        attention_mask[b, :seq_len] = True

        for n_idx, r_id in zip(item["legal_node_indices"], item["legal_rule_ids"]):
            if 0 <= n_idx < seq_len and 0 <= r_id < num_rules:
                legal_mask[b, n_idx, r_id] = True

        tgt = int(item["target_action_idx"])
        if tgt >= 0:
            tgt_pos = tgt // num_rules
            target_action_idx[b] = tgt if tgt_pos < seq_len else -1
        else:
            target_action_idx[b] = -1
        target_score[b] = float(item["target_score"])

    return {
        "token_ids": token_ids,
        "depths": depths,
        "parent_indices": parent_indices,
        "attention_mask": attention_mask,
        "legal_mask": legal_mask,
        "target_action_idx": target_action_idx,
        "target_score": target_score,
    }


def make_code_collate_fn(max_seq_len: int, num_rules: int):
    """Bind max_seq_len and num_rules into a DataLoader collate_fn."""

    def _collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        return collate_code_batch(batch, max_seq_len=max_seq_len, num_rules=num_rules)

    return _collate


def compute_code_loss(
    output: SystemOneOutput,
    target_action_idx: torch.Tensor,
    legal_mask: torch.Tensor,
    target_score: torch.Tensor,
    score_loss_weight: float = 1.0,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute masked Choice cross-entropy (ignoring target_action_idx == -1) + Score MSE."""
    eps = float(label_smoothing)
    if not (0.0 <= eps <= 1.0):
        raise ValueError(f"label_smoothing must be in [0, 1], got {label_smoothing}")

    batch_size, seq_len, num_rules = output.choice_logits.shape
    flat_logits = output.choice_logits.float().reshape(batch_size, seq_len * num_rules)
    flat_mask = legal_mask.to(dtype=torch.bool, device=flat_logits.device).reshape(
        batch_size, seq_len * num_rules
    )
    masked_logits = flat_logits.masked_fill(~flat_mask, -1e9)

    valid_choice = target_action_idx >= 0
    if bool(valid_choice.any().item()):
        valid_logits = masked_logits[valid_choice]
        valid_targets = target_action_idx[valid_choice]
        valid_mask = flat_mask[valid_choice]

        log_probs = F.log_softmax(valid_logits, dim=-1)
        row_idx = torch.arange(valid_targets.shape[0], device=log_probs.device)
        nll = -log_probs[row_idx, valid_targets]

        if eps > 0.0:
            safe_log_probs = torch.where(
                valid_mask, log_probs, torch.zeros_like(log_probs)
            )
            smooth_loss = -safe_log_probs.sum(dim=-1) / valid_mask.sum(dim=-1).clamp(
                min=1
            )
            per_sample_loss = (1.0 - eps) * nll + eps * smooth_loss
        else:
            per_sample_loss = nll

        choice_loss = per_sample_loss.mean()
        with torch.no_grad():
            preds = valid_logits.argmax(dim=-1)
            top1_acc = (preds == valid_targets).float().mean()
    else:
        choice_loss = flat_logits.sum() * 0.0
        top1_acc = torch.tensor(0.0, device=flat_logits.device)

    score_loss = F.mse_loss(
        output.score.float(),
        target_score.to(dtype=torch.float32, device=output.score.device),
    )
    total_loss = choice_loss + score_loss_weight * score_loss
    return total_loss, choice_loss, score_loss, top1_acc


def resolve_amp_dtype(amp_arg: str, device: torch.device) -> torch.dtype | None:
    """Resolve CLI --amp-dtype ('auto'/'bf16'/'fp16'/'none') for target device."""
    norm = str(amp_arg).strip().lower()
    if norm == "auto":
        return torch.bfloat16 if device.type == "cuda" else None
    if norm == "bf16":
        return torch.bfloat16 if device.type == "cuda" else None
    if norm == "fp16":
        return torch.float16 if device.type == "cuda" else None
    if norm == "none":
        return None
    raise ValueError(f"Unsupported --amp-dtype: {amp_arg!r}")
