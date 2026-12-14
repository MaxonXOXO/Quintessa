"""Held-out evaluation benchmark comparing Uniform MCTS vs Quintessa System 1 + MCTS."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import sympy as sp
import yaml

from data.generator import GeneratedProblem, ProblemGenerator
from env.rules import get_legal_actions
from env.state import IntegralState
from model.heads import QuintessaSystemOne
from model.transformer import ModelConfig
from scripts.checkpoint import load_checkpoint
from scripts.train_supervised import resolve_device
from search.mcts import Action, EvaluatorFn, MCTS, SearchConfig


def uniform_baseline_evaluator(
    _state: IntegralState, actions: list[Action]
) -> tuple[dict[Action, float], float]:
    """Uniform prior over legal actions and constant 0.5 value baseline."""
    if not actions:
        return {}, 0.5
    prob = 1.0 / len(actions)
    return {act: prob for act in actions}, 0.5


def _evaluate_suite(
    problems_by_tier: dict[int, list[GeneratedProblem]],
    var: sp.Symbol,
    evaluator: EvaluatorFn,
    search_cfg: SearchConfig,
    eval_seed: int,
) -> dict[str, Any]:
    """Evaluate a single MCTS evaluator across all tiers and compute metrics."""
    per_tier: dict[str, Any] = {}
    all_solved_flags: list[bool] = []
    all_sims: list[int] = []
    all_nodes: list[int] = []
    all_solved_scores: list[float] = []
    all_unsolved_scores: list[float] = []

    for tier, probs in sorted(problems_by_tier.items()):
        solved_flags: list[bool] = []
        sims: list[int] = []
        nodes: list[int] = []
        solved_scores: list[float] = []
        unsolved_scores: list[float] = []

        for idx, prob in enumerate(probs):
            root_state = IntegralState.from_integrand(
                prob.integrand, var=var, max_steps=search_cfg.max_steps
            )
            root_actions = get_legal_actions(root_state)
            _, root_score = evaluator(root_state, root_actions)

            searcher = MCTS(
                evaluator=evaluator,
                config=search_cfg,
                seed=eval_seed + tier * 1000 + idx,
            )
            res = searcher.search(root_state, add_dirichlet_noise=False)

            solved_flags.append(res.solved)
            sims.append(res.simulations_run)
            nodes.append(res.nodes_expanded)
            if res.solved:
                solved_scores.append(float(root_score))
            else:
                unsolved_scores.append(float(root_score))

        per_tier[str(tier)] = _summarize_bucket(
            solved_flags, sims, nodes, solved_scores, unsolved_scores
        )
        all_solved_flags.extend(solved_flags)
        all_sims.extend(sims)
        all_nodes.extend(nodes)
        all_solved_scores.extend(solved_scores)
        all_unsolved_scores.extend(unsolved_scores)

    overall = _summarize_bucket(
        all_solved_flags,
        all_sims,
        all_nodes,
        all_solved_scores,
        all_unsolved_scores,
    )
    return {"overall": overall, "per_tier": per_tier}


def _summarize_bucket(
    solved_flags: list[bool],
    sims: list[int],
    nodes: list[int],
    solved_scores: list[float],
    unsolved_scores: list[float],
) -> dict[str, Any]:
    n = len(solved_flags)
    num_solved = sum(1 for s in solved_flags if s)
    return {
        "num_problems": n,
        "num_solved": num_solved,
        "solve_rate": num_solved / n if n > 0 else 0.0,
        "avg_simulations": sum(sims) / n if n > 0 else 0.0,
        "avg_nodes_expanded": sum(nodes) / n if n > 0 else 0.0,
        "mean_root_score_solved": (
            sum(solved_scores) / len(solved_scores) if solved_scores else None
        ),
        "mean_root_score_unsolved": (
            sum(unsolved_scores) / len(unsolved_scores) if unsolved_scores else None
        ),
    }


def _format_score(val: float | None) -> str:
    return f"{val:.3f}" if val is not None else "n/a"


def format_markdown_summary(report: dict[str, Any]) -> str:
    """Format side-by-side Uniform vs Quintessa benchmark table in Markdown."""
    lines = [
        "| Evaluator | Scope | Solved | Solve Rate | Avg Sims | Avg Nodes | Score (Solved) | Score (Unsolved) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("uniform", "quintessa"):
        block = report[name]
        for tier_key, stats in sorted(block["per_tier"].items()):
            lines.append(
                f"| {name} | Tier {tier_key} | "
                f"{stats['num_solved']}/{stats['num_problems']} | "
                f"{stats['solve_rate']:.3f} | "
                f"{stats['avg_simulations']:.1f} | "
                f"{stats['avg_nodes_expanded']:.1f} | "
                f"{_format_score(stats['mean_root_score_solved'])} | "
                f"{_format_score(stats['mean_root_score_unsolved'])} |"
            )
        ov = block["overall"]
        lines.append(
            f"| {name} | Overall | "
            f"{ov['num_solved']}/{ov['num_problems']} | "
            f"{ov['solve_rate']:.3f} | "
            f"{ov['avg_simulations']:.1f} | "
            f"{ov['avg_nodes_expanded']:.1f} | "
            f"{_format_score(ov['mean_root_score_solved'])} | "
            f"{_format_score(ov['mean_root_score_unsolved'])} |"
        )
    return "\n".join(lines)


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def evaluate_benchmark(
    config_path: Path,
    ckpt_path: Path,
    eval_seed: int = 999999,
    problems_per_tier: int = 20,
    tiers: Sequence[int] | None = None,
    simulations: int | None = None,
    device: str = "auto",
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Run held-out evaluation comparing Uniform Baseline vs Quintessa System 1."""
    raw_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_cfg = ModelConfig.from_yaml(config_path)
    search_cfg = SearchConfig.from_yaml(config_path)
    if simulations is not None:
        search_cfg = replace(search_cfg, num_simulations=int(simulations))

    curr_cfg = raw_cfg.get("curriculum", {}) if isinstance(raw_cfg, dict) else {}
    target_tiers = (
        tuple(int(t) for t in tiers)
        if tiers is not None
        else tuple(int(t) for t in curr_cfg.get("tiers", (1, 2, 3)))
    )

    gen = ProblemGenerator(seed=eval_seed)
    problems_by_tier = {
        tier: gen.generate_batch(problems_per_tier, tier=tier) for tier in target_tiers
    }

    torch_device = resolve_device(device)
    model = QuintessaSystemOne(model_cfg).to(torch_device)
    load_checkpoint(ckpt_path, model, optimizer=None, map_location=torch_device)
    model.eval()

    uniform_metrics = _evaluate_suite(
        problems_by_tier=problems_by_tier,
        var=gen.var,
        evaluator=uniform_baseline_evaluator,
        search_cfg=search_cfg,
        eval_seed=eval_seed,
    )
    quintessa_metrics = _evaluate_suite(
        problems_by_tier=problems_by_tier,
        var=gen.var,
        evaluator=model.predict_state,
        search_cfg=search_cfg,
        eval_seed=eval_seed,
    )

    report: dict[str, Any] = {
        "eval_seed": int(eval_seed),
        "tiers": list(target_tiers),
        "problems_per_tier": int(problems_per_tier),
        "num_simulations": int(search_cfg.num_simulations),
        "uniform": uniform_metrics,
        "quintessa": quintessa_metrics,
    }

    print(format_markdown_summary(report))
    if out_json is not None:
        _write_json_atomic(Path(out_json), report)

    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Uniform MCTS vs Quintessa System 1 + MCTS"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/v1_integration.yaml"))
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--eval-seed", type=int, default=999999)
    parser.add_argument("--problems-per-tier", type=int, default=20)
    parser.add_argument("--tiers", nargs="+", type=int, default=None)
    parser.add_argument("--simulations", type=int, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out-json", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    evaluate_benchmark(
        config_path=args.config,
        ckpt_path=args.ckpt,
        eval_seed=args.eval_seed,
        problems_per_tier=args.problems_per_tier,
        tiers=args.tiers,
        simulations=args.simulations,
        device=args.device,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
