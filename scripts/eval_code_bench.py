"""Held-out evaluation benchmark comparing Uniform MCTS vs Quintessa v3."""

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

import yaml

from data_code.generator import CodeProblemGenerator, CodeSynthesisProblem
from env_code.state import CodeSynthesisState
from model.heads import QuintessaSystemOne
from model.transformer import ModelConfig
from scripts.checkpoint import load_checkpoint
from scripts.train_supervised import resolve_device
from search.mcts import Action, BatchEvaluatorFn, MCTS, SearchConfig, SearchResult
from training.code_dataset import resolve_amp_dtype


def _parse_task_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def uniform_code_single_evaluator(
    _state: Any, actions: list[Action]
) -> tuple[dict[Action, float], float]:
    """Uniform prior over legal code actions and constant 0.5 value baseline."""
    if not actions:
        return {}, 0.5
    prob = 1.0 / len(actions)
    return {act: prob for act in actions}, 0.5


def uniform_code_batch_evaluator(
    states: list[Any],
) -> list[tuple[dict[Action, float], float]]:
    """Batched uniform baseline matching MCTS.search_batch evaluator signature."""
    out: list[tuple[dict[Action, float], float]] = []
    for st in states:
        actions = st.get_legal_actions() if hasattr(st, "get_legal_actions") else []
        out.append(uniform_code_single_evaluator(st, actions))
    return out


def _summarize_code_bucket(
    solved_flags: list[bool],
    pass_ratios: list[float],
    sims: list[int],
    solved_scores: list[float],
    unsolved_scores: list[float],
) -> dict[str, Any]:
    n = len(solved_flags)
    num_solved = sum(1 for s in solved_flags if s)
    return {
        "num_problems": n,
        "num_solved": num_solved,
        "solve_rate": num_solved / n if n > 0 else 0.0,
        "avg_pass_ratio": sum(pass_ratios) / n if n > 0 else 0.0,
        "avg_simulations": sum(sims) / n if n > 0 else 0.0,
        "mean_root_score_solved": (
            sum(solved_scores) / len(solved_scores) if solved_scores else None
        ),
        "mean_root_score_unsolved": (
            sum(unsolved_scores) / len(unsolved_scores) if unsolved_scores else None
        ),
    }


def _evaluate_problem_list_batched(
    problems: list[CodeSynthesisProblem],
    batch_predict_fn: BatchEvaluatorFn,
    single_eval_fn: Any,
    search_cfg: SearchConfig,
    mcts_batch_size: int,
    seed: int,
) -> dict[str, Any]:
    if not problems:
        return _summarize_code_bucket([], [], [], [], [])

    root_states = [
        CodeSynthesisState.from_problem(prob, max_steps=search_cfg.max_steps)
        for prob in problems
    ]

    # Root ScoreHead values in batched chunks
    root_scores: list[float] = []
    chunk = max(1, int(mcts_batch_size))
    for start in range(0, len(root_states), chunk):
        preds = batch_predict_fn(root_states[start : start + chunk])
        root_scores.extend(float(sc) for _, sc in preds)

    searcher = MCTS(evaluator=single_eval_fn, config=search_cfg, seed=seed)
    results: list[SearchResult] = []
    for start in range(0, len(root_states), chunk):
        results.extend(
            searcher.search_batch(
                root_states[start : start + chunk],
                num_simulations=search_cfg.num_simulations,
                batch_predict_fn=batch_predict_fn,
                add_dirichlet_noise=False,
            )
        )

    solved_flags: list[bool] = []
    pass_ratios: list[float] = []
    sims: list[int] = []
    solved_scores: list[float] = []
    unsolved_scores: list[float] = []

    for root_score, res in zip(root_scores, results):
        solved_flags.append(bool(res.solved))
        sims.append(int(res.simulations_run))
        if res.solved and res.final_state is not None:
            pass_ratios.append(float(res.final_state.pass_ratio))
            solved_scores.append(float(root_score))
        else:
            pass_ratios.append(0.0)
            unsolved_scores.append(float(root_score))

    return _summarize_code_bucket(
        solved_flags=solved_flags,
        pass_ratios=pass_ratios,
        sims=sims,
        solved_scores=solved_scores,
        unsolved_scores=unsolved_scores,
    )


def _evaluate_suite(
    problems_by_tier: dict[int, list[CodeSynthesisProblem]],
    ood_problems: list[CodeSynthesisProblem],
    batch_predict_fn: BatchEvaluatorFn,
    single_eval_fn: Any,
    search_cfg: SearchConfig,
    mcts_batch_size: int,
    eval_seed: int,
) -> dict[str, Any]:
    per_tier: dict[str, Any] = {}
    overall_solved: list[bool] = []
    overall_ratios: list[float] = []
    overall_sims: list[int] = []
    overall_s_scores: list[float] = []
    overall_u_scores: list[float] = []

    for tier, probs in sorted(problems_by_tier.items()):
        root_states = [
            CodeSynthesisState.from_problem(prob, max_steps=search_cfg.max_steps)
            for prob in probs
        ]
        chunk = max(1, int(mcts_batch_size))
        root_scores: list[float] = []
        for start in range(0, len(root_states), chunk):
            preds = batch_predict_fn(root_states[start : start + chunk])
            root_scores.extend(float(sc) for _, sc in preds)

        searcher = MCTS(
            evaluator=single_eval_fn,
            config=search_cfg,
            seed=eval_seed + tier * 1000,
        )
        results: list[SearchResult] = []
        for start in range(0, len(root_states), chunk):
            results.extend(
                searcher.search_batch(
                    root_states[start : start + chunk],
                    num_simulations=search_cfg.num_simulations,
                    batch_predict_fn=batch_predict_fn,
                    add_dirichlet_noise=False,
                )
            )

        t_solved: list[bool] = []
        t_ratios: list[float] = []
        t_sims: list[int] = []
        t_s_scores: list[float] = []
        t_u_scores: list[float] = []

        for sc, res in zip(root_scores, results):
            t_solved.append(bool(res.solved))
            t_sims.append(int(res.simulations_run))
            if res.solved and res.final_state is not None:
                t_ratios.append(float(res.final_state.pass_ratio))
                t_s_scores.append(float(sc))
            else:
                t_ratios.append(0.0)
                t_u_scores.append(float(sc))

        per_tier[str(tier)] = _summarize_code_bucket(
            t_solved, t_ratios, t_sims, t_s_scores, t_u_scores
        )
        overall_solved.extend(t_solved)
        overall_ratios.extend(t_ratios)
        overall_sims.extend(t_sims)
        overall_s_scores.extend(t_s_scores)
        overall_u_scores.extend(t_u_scores)

    overall = _summarize_code_bucket(
        overall_solved, overall_ratios, overall_sims, overall_s_scores, overall_u_scores
    )
    out: dict[str, Any] = {"overall": overall, "per_tier": per_tier}
    if ood_problems:
        out["ood_unseen"] = _evaluate_problem_list_batched(
            problems=ood_problems,
            batch_predict_fn=batch_predict_fn,
            single_eval_fn=single_eval_fn,
            search_cfg=search_cfg,
            mcts_batch_size=mcts_batch_size,
            seed=eval_seed + 50000,
        )
    return out


def _format_score(val: float | None) -> str:
    return f"{val:.3f}" if val is not None else "n/a"


def format_code_markdown_summary(report: dict[str, Any]) -> str:
    """Format Uniform MCTS vs Quintessa v3 benchmark table in Markdown."""
    lines = [
        "| Evaluator | Scope | Solved | Solve Rate | Avg Pass Ratio | Avg Sims | Score (Solved) | Score (Unsolved) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key in (("Uniform MCTS", "uniform"), ("Quintessa v3", "quintessa")):
        block = report[key]
        for tier_key, stats in sorted(block["per_tier"].items()):
            lines.append(
                f"| {label} | Tier {tier_key} | "
                f"{stats['num_solved']}/{stats['num_problems']} | "
                f"{stats['solve_rate']:.3f} | "
                f"{stats['avg_pass_ratio']:.3f} | "
                f"{stats['avg_simulations']:.1f} | "
                f"{_format_score(stats['mean_root_score_solved'])} | "
                f"{_format_score(stats['mean_root_score_unsolved'])} |"
            )
        ov = block["overall"]
        lines.append(
            f"| {label} | Overall | "
            f"{ov['num_solved']}/{ov['num_problems']} | "
            f"{ov['solve_rate']:.3f} | "
            f"{ov['avg_pass_ratio']:.3f} | "
            f"{ov['avg_simulations']:.1f} | "
            f"{_format_score(ov['mean_root_score_solved'])} | "
            f"{_format_score(ov['mean_root_score_unsolved'])} |"
        )
        if "ood_unseen" in block:
            ood = block["ood_unseen"]
            lines.append(
                f"| {label} | OOD Unseen | "
                f"{ood['num_solved']}/{ood['num_problems']} | "
                f"{ood['solve_rate']:.3f} | "
                f"{ood['avg_pass_ratio']:.3f} | "
                f"{ood['avg_simulations']:.1f} | "
                f"{_format_score(ood['mean_root_score_solved'])} | "
                f"{_format_score(ood['mean_root_score_unsolved'])} |"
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


def evaluate_code_benchmark(
    config_path: Path,
    ckpt_path: Path,
    eval_seed: int = 999999,
    problems_per_tier: int = 20,
    simulations: int = 128,
    mcts_batch_size: int = 16,
    device: str = "auto",
    amp_dtype: str = "auto",
    ood_tasks: Sequence[str] = (),
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Run held-out batched evaluation comparing Uniform MCTS vs Quintessa v3."""
    raw_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_cfg = ModelConfig.from_yaml(config_path)
    search_cfg = SearchConfig.from_yaml(config_path)
    search_cfg = replace(search_cfg, num_simulations=int(simulations))

    curr_cfg = raw_cfg.get("curriculum", {}) if isinstance(raw_cfg, dict) else {}
    target_tiers = tuple(int(t) for t in curr_cfg.get("tiers", (1, 2, 3)))

    ood_list = [t.strip() for t in ood_tasks if t.strip()]
    ood_set = set(ood_list)

    gen = CodeProblemGenerator(seed=eval_seed)
    problems_by_tier: dict[int, list[CodeSynthesisProblem]] = {}
    for tier in target_tiers:
        all_tier_tasks = gen.list_tasks(tier=tier)
        in_dist = [t for t in all_tier_tasks if t not in ood_set]
        pool = in_dist if in_dist else all_tier_tasks
        tier_probs: list[CodeSynthesisProblem] = []
        for idx in range(problems_per_tier):
            tier_probs.append(
                gen.generate_problem(task_name=pool[idx % len(pool)], num_examples=4)
            )
        problems_by_tier[tier] = tier_probs

    ood_problems: list[CodeSynthesisProblem] = []
    if ood_list:
        for idx in range(problems_per_tier):
            task_name = ood_list[idx % len(ood_list)]
            ood_problems.append(
                gen.generate_problem(task_name=task_name, num_examples=4)
            )

    torch_device = resolve_device(device)
    resolved_amp = resolve_amp_dtype(amp_dtype, torch_device)
    model = QuintessaSystemOne(model_cfg).to(torch_device)
    load_checkpoint(ckpt_path, model, optimizer=None, map_location=torch_device)
    model.eval()

    def _quintessa_batch_fn(states: list[Any]):
        return model.predict_states_batch(states, amp_dtype=resolved_amp)

    uniform_metrics = _evaluate_suite(
        problems_by_tier=problems_by_tier,
        ood_problems=ood_problems,
        batch_predict_fn=uniform_code_batch_evaluator,
        single_eval_fn=uniform_code_single_evaluator,
        search_cfg=search_cfg,
        mcts_batch_size=mcts_batch_size,
        eval_seed=eval_seed,
    )
    quintessa_metrics = _evaluate_suite(
        problems_by_tier=problems_by_tier,
        ood_problems=ood_problems,
        batch_predict_fn=_quintessa_batch_fn,
        single_eval_fn=model.predict_state,
        search_cfg=search_cfg,
        mcts_batch_size=mcts_batch_size,
        eval_seed=eval_seed,
    )

    report: dict[str, Any] = {
        "eval_seed": int(eval_seed),
        "tiers": list(target_tiers),
        "problems_per_tier": int(problems_per_tier),
        "num_simulations": int(search_cfg.num_simulations),
        "mcts_batch_size": int(mcts_batch_size),
        "ood_tasks": ood_list,
        "uniform": uniform_metrics,
        "quintessa": quintessa_metrics,
    }

    print(format_code_markdown_summary(report))
    if out_json is not None:
        _write_json_atomic(Path(out_json), report)

    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Uniform MCTS vs Quintessa v3 program synthesis"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/v3_synthesis.yaml"))
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--eval-seed", type=int, default=999999)
    parser.add_argument("--problems-per-tier", type=int, default=20)
    parser.add_argument("--simulations", type=int, default=128)
    parser.add_argument("--mcts-batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--amp-dtype", choices=("auto", "bf16", "fp16", "none"), default="auto"
    )
    parser.add_argument("--ood-tasks", type=str, default="")
    parser.add_argument("--out-json", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    evaluate_code_benchmark(
        config_path=args.config,
        ckpt_path=args.ckpt,
        eval_seed=args.eval_seed,
        problems_per_tier=args.problems_per_tier,
        simulations=args.simulations,
        mcts_batch_size=args.mcts_batch_size,
        device=args.device,
        amp_dtype=args.amp_dtype,
        ood_tasks=_parse_task_csv(args.ood_tasks),
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
