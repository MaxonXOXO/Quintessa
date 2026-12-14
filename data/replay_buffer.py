"""Trajectory replay buffer and atomic JSONL serialization for sym-reasoner.

Pure Python/SymPy/NumPy only (zero PyTorch imports).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp

from env.rules import apply_rule
from env.state import IntegralState


@dataclass(frozen=True)
class TrajectoryRecord:
    """Recorded solved trajectory for supervised warm-start and RLVR training."""

    integrand_srepr: str
    tier: int
    steps: list[dict[str, Any]]
    source: str


def _dedup_key(
    integrand_srepr: str, steps: list[dict[str, Any]]
) -> tuple[str, tuple[tuple[tuple[int, ...], int], ...]]:
    """Build hashable deduplication key from integrand and action sequence."""
    actions = tuple(
        (tuple(int(idx) for idx in step["ast_path"]), int(step["rule_id"]))
        for step in steps
    )
    return (integrand_srepr, actions)


class ReplayBuffer:
    """In-memory and JSONL-backed replay buffer of verified solved trajectories."""

    def __init__(self) -> None:
        self._records: list[TrajectoryRecord] = []
        self._seen: set[tuple[str, tuple[tuple[tuple[int, ...], int], ...]]] = set()

    def __len__(self) -> int:
        return len(self._records)

    @property
    def records(self) -> tuple[TrajectoryRecord, ...]:
        """Return immutable snapshot of stored trajectory records."""
        return tuple(self._records)

    def add_record(self, record: TrajectoryRecord) -> bool:
        """Insert a TrajectoryRecord if its (integrand, action sequence) is new."""
        key = _dedup_key(record.integrand_srepr, record.steps)
        if key in self._seen:
            return False
        self._seen.add(key)
        self._records.append(record)
        return True

    def add_solved_state(
        self,
        state: IntegralState,
        tier: int,
        source: str = "bfs",
    ) -> bool:
        """Replay state.history from the root integrand and store if valid & unique."""
        if not state.is_solved or not state.history:
            return False

        cur = IntegralState.from_integrand(
            state.target_integrand,
            var=state.var,
            max_steps=max(state.max_steps, len(state.history)),
        )
        total_steps = len(state.history)
        recorded_steps: list[dict[str, Any]] = []

        for step_idx, (ast_path, rule_id) in enumerate(state.history):
            recorded_steps.append(
                {
                    "expr_srepr": cur.canonical_key,
                    "ast_path": [int(i) for i in ast_path],
                    "rule_id": int(rule_id),
                    "steps_remaining": total_steps - step_idx,
                }
            )
            nxt = apply_rule(cur, ast_path, rule_id)
            if nxt is None:
                return False
            cur = nxt

        if not cur.is_solved or cur.expr != state.expr:
            return False

        record = TrajectoryRecord(
            integrand_srepr=sp.srepr(state.target_integrand),
            tier=int(tier),
            steps=recorded_steps,
            source=source,
        )
        return self.add_record(record)

    def save_jsonl(self, path: Path) -> None:
        """Atomically write all trajectory records to a JSONL file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f"{target.name}.tmp")

        with tmp_path.open("w", encoding="utf-8") as fh:
            for rec in self._records:
                fh.write(json.dumps(asdict(rec), separators=(",", ":")) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

        os.replace(tmp_path, target)

    @classmethod
    def load_jsonl(cls, path: Path) -> ReplayBuffer:
        """Load TrajectoryRecords from a JSONL file into a ReplayBuffer."""
        buf = cls()
        source_path = Path(path)
        with source_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                payload = json.loads(stripped)
                record = TrajectoryRecord(
                    integrand_srepr=str(payload["integrand_srepr"]),
                    tier=int(payload["tier"]),
                    steps=[
                        {
                            "expr_srepr": str(step["expr_srepr"]),
                            "ast_path": [int(i) for i in step["ast_path"]],
                            "rule_id": int(step["rule_id"]),
                            "steps_remaining": int(step["steps_remaining"]),
                        }
                        for step in payload["steps"]
                    ],
                    source=str(payload["source"]),
                )
                buf.add_record(record)
        return buf

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator | None = None,
    ) -> list[TrajectoryRecord]:
        """Sample a batch of TrajectoryRecords from the buffer."""
        if batch_size < 0:
            raise ValueError(f"batch_size must be >= 0, got {batch_size}")
        if batch_size == 0:
            return []
        if not self._records:
            raise ValueError("Cannot sample from an empty ReplayBuffer")

        active_rng = rng if rng is not None else np.random.default_rng()
        replace = batch_size > len(self._records)
        indices = active_rng.choice(len(self._records), size=batch_size, replace=replace)
        return [self._records[int(idx)] for idx in indices]

    def stats(self) -> dict[str, Any]:
        """Return summary statistics for stored trajectories."""
        tier_counts = Counter(rec.tier for rec in self._records)
        source_counts = Counter(rec.source for rec in self._records)
        total_steps = sum(len(rec.steps) for rec in self._records)
        return {
            "num_trajectories": len(self._records),
            "total_steps": total_steps,
            "by_tier": dict(sorted(tier_counts.items())),
            "by_source": dict(sorted(source_counts.items())),
        }
