"""Pure-Python multi-domain step-level dataset generator for Quintessa v5.0.

Generates verified JSONL shards across all registered cartridges on CPU
(zero PyTorch or GPU dependency required) so Colab GPU units are only spent
on training `v5_core.pt`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cartridges.base import Cartridge
from cartridges.registry import list_cartridges, load_cartridge

DEFAULT_CARTRIDGES: tuple[str, ...] = (
    "python_core",
    "python_algo",
    "intel_8080",
    "atmega328p",
    "arduino_project",
)


def _parse_csv_set(raw: str | None) -> set[str]:
    if not raw:
        return set()
    return {item.strip() for item in raw.split(",") if item.strip()}


def _state_encoding_and_pos_map(
    cartridge: Cartridge,
    state: Any,
    max_seq_len: int,
) -> tuple[list[int], list[int], list[int], dict[Any, int]]:
    if hasattr(state, "to_tensors_with_paths"):
        tids, deps, parents, path_to_pos = state.to_tensors_with_paths(
            max_seq_len=max_seq_len
        )
        return (
            [int(x) for x in tids],
            [int(x) for x in deps],
            [int(x) for x in parents],
            path_to_pos,
        )
    enc = cartridge.encode(state)
    if len(enc.tokens) > max_seq_len:
        raise ValueError(
            f"Encoded state length {len(enc.tokens)} exceeds max_seq_len {max_seq_len}"
        )
    return (
        [int(x) for x in enc.tokens],
        [int(x) for x in enc.depths],
        [int(x) for x in enc.parent_indices],
        {},
    )


def _resolve_pos(node_ref: Any, path_to_pos: dict[Any, int]) -> int | None:
    if node_ref in path_to_pos:
        return int(path_to_pos[node_ref])
    if isinstance(node_ref, int):
        return int(node_ref)
    return None


def _sample_spec_for_cartridge(
    cartridge: Cartridge,
    name: str,
    rng: random.Random,
    tier: int,
    *,
    excluded_tasks: set[str],
    algo_gen: Any = None,
    proc_algo_gen: Any = None,
    allowed_algo_tasks: dict[int, list[str]] | None = None,
    core_gen: Any = None,
    proc_core_gen: Any = None,
) -> Any | None:
    if name == "python_algo" and algo_gen is not None and proc_algo_gen is not None:
        tier_allowed = (allowed_algo_tasks or {}).get(tier, [])
        if tier_allowed and rng.random() < 0.6:
            return algo_gen.generate_problem(task_name=rng.choice(tier_allowed), rng=rng)
        cands = proc_algo_gen.generate(
            count=1, exclude_tasks=excluded_tasks, max_attempts=250
        )
        if cands:
            return cands[0]
        if tier_allowed:
            return algo_gen.generate_problem(task_name=rng.choice(tier_allowed), rng=rng)
        return None

    if name == "python_core" and excluded_tasks and core_gen is not None and proc_core_gen is not None:
        for _ in range(15):
            if rng.random() < 0.6:
                cand = core_gen.generate_problem(tier=tier, rng=rng)
                if cand.task_name not in excluded_tasks:
                    return cand
            else:
                cands = proc_core_gen.generate(count=1, max_attempts=200)
                if cands and cands[0].task_name not in excluded_tasks:
                    return cands[0]
        return None

    for _ in range(15):
        cand = cartridge.generate_problem(rng, tier=tier)
        if not excluded_tasks or getattr(cand, "task_name", "") not in excluded_tasks:
            return cand
    return None


def generate_cartridge_shard(
    cartridge_name: str,
    out_path: Path,
    num_problems: int,
    *,
    seed: int = 42,
    max_seq_len: int = 1024,
    tiers: Sequence[int] = (1, 2, 3),
    value_discount: float = 0.92,
    excluded_tasks: set[str] | None = None,
) -> dict[str, Any]:
    """Generate and atomically write a JSONL shard of verified step examples."""
    cartridge = load_cartridge(cartridge_name)
    rng = random.Random(seed)
    excluded = set(excluded_tasks or set())
    num_rules = cartridge.manifest.num_rules
    vocab_size = cartridge.manifest.vocab_size

    algo_gen = proc_algo_gen = None
    allowed_algo_tasks: dict[int, list[str]] = {}
    if cartridge_name == "python_algo" and excluded:
        from cartridges.python_algo.generator import (
            AlgoProblemGenerator,
            ProceduralAlgoGenerator,
        )

        algo_gen = AlgoProblemGenerator(seed=seed, randomize_io=True)
        proc_algo_gen = ProceduralAlgoGenerator(seed=seed + 1, randomize_io=True)
        for t in tiers:
            allowed_algo_tasks[int(t)] = [
                task for task in algo_gen.list_tasks(tier=int(t)) if task not in excluded
            ]

    core_gen = proc_core_gen = None
    if cartridge_name == "python_core" and excluded:
        from data_code.generator import CodeProblemGenerator
        from data_code.procedural import ProceduralCodeGenerator

        core_gen = CodeProblemGenerator(seed=seed)
        proc_core_gen = ProceduralCodeGenerator(seed=seed + 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    problems_kept = 0
    steps_written = 0
    max_observed_len = 0

    with tmp_path.open("w", encoding="utf-8") as fh:
        for idx in range(num_problems):
            tier = int(tiers[idx % len(tiers)])
            spec = _sample_spec_for_cartridge(
                cartridge,
                cartridge_name,
                rng,
                tier,
                excluded_tasks=excluded,
                algo_gen=algo_gen,
                proc_algo_gen=proc_algo_gen,
                allowed_algo_tasks=allowed_algo_tasks,
                core_gen=core_gen,
                proc_core_gen=proc_core_gen,
            )
            if spec is None or not getattr(spec, "reference_actions", ()):
                continue

            state = cartridge.initial_state(spec)
            ref_actions = spec.reference_actions
            total_steps = len(ref_actions)
            problem_steps: list[dict[str, Any]] = []

            for step_idx, target_action in enumerate(ref_actions):
                if cartridge.is_terminal(state):
                    break
                try:
                    tids, deps, parents, path_to_pos = _state_encoding_and_pos_map(
                        cartridge, state, max_seq_len=max_seq_len
                    )
                except ValueError:
                    problem_steps = []
                    break

                target_node, raw_rule = target_action
                target_rule = int(raw_rule)
                target_pos = _resolve_pos(target_node, path_to_pos)
                if (
                    target_pos is None
                    or not (0 <= target_pos < len(tids))
                    or not (0 <= target_rule < num_rules)
                ):
                    problem_steps = []
                    break

                legal_positions: list[list[int]] = []
                for l_node, l_rule in cartridge.legal_actions(state):
                    l_pos = _resolve_pos(l_node, path_to_pos)
                    l_rid = int(l_rule)
                    if (
                        l_pos is not None
                        and 0 <= l_pos < len(tids)
                        and 0 <= l_rid < num_rules
                    ):
                        legal_positions.append([l_pos, l_rid])

                if [target_pos, target_rule] not in legal_positions:
                    problem_steps = []
                    break

                dist = max(0, total_steps - 1 - step_idx)
                score_target = float(value_discount**dist)

                problem_steps.append(
                    {
                        "cartridge": cartridge_name,
                        "task": str(getattr(spec, "task_name", "")),
                        "tier": tier,
                        "token_ids": tids,
                        "depths": deps,
                        "parent_indices": parents,
                        "legal_positions": legal_positions,
                        "target_pos": target_pos,
                        "target_rule": target_rule,
                        "score_target": score_target,
                    }
                )
                max_observed_len = max(max_observed_len, len(tids))

                try:
                    state = cartridge.step(state, target_action)
                except Exception:
                    problem_steps = []
                    break

            if not problem_steps:
                continue

            # Write only trajectories whose examples passed step legality checks
            for row in problem_steps:
                fh.write(json.dumps(row, separators=(",", ":")) + "\n")
            problems_kept += 1
            steps_written += len(problem_steps)

        fh.flush()
        os.fsync(fh.fileno())

    os.replace(tmp_path, out_path)
    return {
        "cartridge": cartridge_name,
        "shard": out_path.name,
        "vocab_size": vocab_size,
        "num_rules": num_rules,
        "problems_requested": num_problems,
        "problems_kept": problems_kept,
        "steps": steps_written,
        "max_seq_len_observed": max_observed_len,
        "excluded_tasks": sorted(excluded),
    }


def generate_multidomain_dataset(
    out_dir: str | Path,
    *,
    problems_per_cartridge: int = 1000,
    seed: int = 42,
    cartridges: Sequence[str] = DEFAULT_CARTRIDGES,
    max_seq_len: int = 1024,
    tiers: Sequence[int] = (1, 2, 3),
    value_discount: float = 0.92,
    exclude_python_core_tasks: set[str] | None = None,
    exclude_python_algo_tasks: set[str] | None = None,
) -> dict[str, Any]:
    """Generate JSONL shards for all requested cartridges plus manifest.json."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    discovered = set(list_cartridges())
    t0 = time.perf_counter()

    shards: dict[str, dict[str, Any]] = {}
    total_problems = 0
    total_steps = 0

    for idx, name in enumerate(cartridges):
        if name not in discovered:
            raise KeyError(
                f"Unknown cartridge {name!r}. Discovered: {sorted(discovered)}"
            )
        excluded: set[str] = set()
        if name == "python_core" and exclude_python_core_tasks:
            excluded = set(exclude_python_core_tasks)
        elif name == "python_algo" and exclude_python_algo_tasks:
            excluded = set(exclude_python_algo_tasks)

        info = generate_cartridge_shard(
            cartridge_name=name,
            out_path=target_dir / f"{name}.jsonl",
            num_problems=problems_per_cartridge,
            seed=seed + idx * 1009,
            max_seq_len=max_seq_len,
            tiers=tiers,
            value_discount=value_discount,
            excluded_tasks=excluded,
        )
        shards[name] = info
        total_problems += info["problems_kept"]
        total_steps += info["steps"]

    manifest: dict[str, Any] = {
        "version": "v5.0",
        "seed": seed,
        "max_seq_len": max_seq_len,
        "value_discount": value_discount,
        "tiers": list(tiers),
        "problems_per_cartridge": problems_per_cartridge,
        "total_problems": total_problems,
        "total_steps": total_steps,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "cartridges": shards,
    }

    manifest_path = target_dir / "manifest.json"
    tmp_manifest = manifest_path.with_suffix(".json.tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate pure-Python multi-domain JSONL shards for Quintessa v5.0."
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--problems-per-cartridge", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--cartridges",
        type=str,
        default=",".join(DEFAULT_CARTRIDGES),
        help="Comma-separated list of cartridges to generate (default: all 5).",
    )
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--value-discount", type=float, default=0.92)
    parser.add_argument("--exclude-python-core-tasks", type=str, default="")
    parser.add_argument("--exclude-python-algo-tasks", type=str, default="")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cart_list = [c.strip() for c in args.cartridges.split(",") if c.strip()]
    manifest = generate_multidomain_dataset(
        out_dir=args.out_dir,
        problems_per_cartridge=args.problems_per_cartridge,
        seed=args.seed,
        cartridges=cart_list,
        max_seq_len=args.max_seq_len,
        value_discount=args.value_discount,
        exclude_python_core_tasks=_parse_csv_set(args.exclude_python_core_tasks),
        exclude_python_algo_tasks=_parse_csv_set(args.exclude_python_algo_tasks),
    )
    print(
        f"Generated {manifest['total_problems']} problems / {manifest['total_steps']} steps "
        f"across {len(manifest['cartridges'])} cartridges in {manifest['elapsed_s']}s -> {args.out_dir}"
    )
    for name, info in manifest["cartridges"].items():
        print(
            f"  {name:<16} problems={info['problems_kept']:>5} "
            f"steps={info['steps']:>6} max_len={info['max_seq_len_observed']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
