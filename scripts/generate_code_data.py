"""CPU-only supervised trajectory generator for Quintessa v3 program synthesis."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from data_code.generator import CodeProblemGenerator, CodeSynthesisProblem
from data_code.procedural import ProceduralCodeGenerator
from training.code_dataset import CodeTrajectoryRecord, save_code_trajectories


def _problem_to_record(prob: CodeSynthesisProblem) -> CodeTrajectoryRecord:
    return CodeTrajectoryRecord(
        problem_id=prob.problem_id,
        tier=prob.tier,
        task_name=prob.task_name,
        io_examples=prob.io_examples,
        actions=[
            ([int(i) for i in path], int(rid))
            for path, rid in prob.reference_actions
        ],
        solved=True,
        final_pass_ratio=1.0,
    )


def _parse_task_csv(raw: str | None) -> set[str]:
    if not raw:
        return set()
    return {item.strip() for item in raw.split(",") if item.strip()}


def generate_code_dataset(
    out_path: Path,
    problems_per_tier: int = 150,
    seed: int = 42,
    exclude_tasks: Sequence[str] | set[str] = (),
    tiers: Sequence[int] = (1, 2, 3),
    procedural_count: int = 0,
    procedural_seed: int = 1337,
) -> dict[str, Any]:
    """Generate verified CodeTrajectoryRecords across Tiers 1-3 and save atomically."""
    excluded = {t.strip() for t in exclude_tasks if t.strip()}
    gen = CodeProblemGenerator(seed=seed)
    records: list[CodeTrajectoryRecord] = []
    tier_counts: Counter[int] = Counter()

    for tier in tiers:
        allowed_tasks = [
            t for t in gen.list_tasks(tier=int(tier)) if t not in excluded
        ]
        if not allowed_tasks:
            continue
        for idx in range(problems_per_tier):
            task_name = allowed_tasks[idx % len(allowed_tasks)]
            prob = gen.generate_problem(task_name=task_name, num_examples=4)
            records.append(_problem_to_record(prob))
            tier_counts[int(tier)] += 1

    templated_count = len(records)
    proc_records_count = 0
    if procedural_count > 0:
        proc_gen = ProceduralCodeGenerator(seed=procedural_seed)
        proc_probs = proc_gen.generate(
            count=procedural_count,
            exclude_tasks=excluded,
        )
        for prob in proc_probs:
            records.append(_problem_to_record(prob))
            tier_counts[int(prob.tier)] += 1
        proc_records_count = len(proc_probs)

    save_code_trajectories(out_path, records)
    return {
        "out_path": str(out_path),
        "total_records": len(records),
        "templated_records": templated_count,
        "procedural_records": proc_records_count,
        "tier_counts": dict(sorted(tier_counts.items())),
        "excluded_tasks": sorted(excluded),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate supervised Python AST synthesis trajectories (CPU)"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--problems-per-tier", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exclude-tasks", type=str, default="")
    parser.add_argument("--procedural-count", type=int, default=0)
    parser.add_argument("--procedural-seed", type=int, default=1337)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    excluded = _parse_task_csv(args.exclude_tasks)
    summary = generate_code_dataset(
        out_path=args.out,
        problems_per_tier=args.problems_per_tier,
        seed=args.seed,
        exclude_tasks=excluded,
        procedural_count=args.procedural_count,
        procedural_seed=args.procedural_seed,
    )
    tier_str = ", ".join(
        f"Tier {t}: {cnt}" for t, cnt in summary["tier_counts"].items()
    )
    print(
        f"Generated {summary['total_records']} verified code trajectories -> {args.out} "
        f"(templated={summary['templated_records']}, procedural={summary['procedural_records']}; {tier_str})"
    )
    if summary["excluded_tasks"]:
        print(f"Excluded OOD tasks: {', '.join(summary['excluded_tasks'])}")


if __name__ == "__main__":
    main()
