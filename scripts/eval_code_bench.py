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


def _run_batched_eval(
    problems: list[CodeSynthesisProblem],
    batch_predict_fn: BatchEvaluatorFn,
    single_eval_fn: Any,
    search_cfg: SearchConfig,
    mcts_batch_size: int,
    seed: int,
    prior_temp: float = 1.0,
    min_prior_prob: float = 0.0,
    rollout_depth: int = 0,
    rollout_temp: float = 0.0,
) -> tuple[list[bool], list[float], list[int], list[float], list[float]]:
    if not problems:
        return [], [], [], [], []

    root_states = [
        CodeSynthesisState.from_problem(prob, max_steps=search_cfg.max_steps)
        for prob in problems
    ]
    chunk = max(1, int(mcts_batch_size))
    root_scores: list[float] = []
    for start in range(0, len(root_states), chunk):
        preds = batch_predict_fn(root_states[start : start + chunk])
        root_scores.extend(float(sc) for _, sc in preds)

    searcher = MCTS(
        evaluator=single_eval_fn,
        config=search_cfg,
        seed=seed,
        prior_temp=prior_temp,
        min_prior_prob=min_prior_prob,
        rollout_depth=rollout_depth,
        rollout_temp=rollout_temp,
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

    return solved_flags, pass_ratios, sims, solved_scores, unsolved_scores


def _accumulate_by_task(
    by_task: dict[str, dict[str, Any]],
    problems: list[CodeSynthesisProblem],
    solved_flags: list[bool],
    pass_ratios: list[float],
    sims: list[int],
    is_ood: bool,
) -> None:
    for prob, solved, ratio, sim in zip(problems, solved_flags, pass_ratios, sims):
        entry = by_task.setdefault(
            prob.task_name,
            {
                "tier": int(prob.tier),
                "is_ood": bool(is_ood),
                "solved": 0,
                "total": 0,
                "pass_ratio_sum": 0.0,
                "sims_sum": 0,
            },
        )
        entry["total"] += 1
        if solved:
            entry["solved"] += 1
        entry["pass_ratio_sum"] += float(ratio)
        entry["sims_sum"] += int(sim)


def _finalize_by_task(raw: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    finalized: dict[str, dict[str, Any]] = {}
    for task_name, st in sorted(
        raw.items(), key=lambda kv: (kv[1]["is_ood"], kv[1]["tier"], kv[0])
    ):
        total = max(1, st["total"])
        finalized[task_name] = {
            "tier": st["tier"],
            "is_ood": st["is_ood"],
            "solved": st["solved"],
            "total": st["total"],
            "solve_rate": st["solved"] / total,
            "avg_pass_ratio": st["pass_ratio_sum"] / total,
            "avg_sims": st["sims_sum"] / total,
        }
    return finalized


def _evaluate_suite(
    problems_by_tier: dict[int, list[CodeSynthesisProblem]],
    ood_problems: list[CodeSynthesisProblem],
    batch_predict_fn: BatchEvaluatorFn,
    single_eval_fn: Any,
    search_cfg: SearchConfig,
    mcts_batch_size: int,
    eval_seed: int,
    prior_temp: float = 1.0,
    min_prior_prob: float = 0.0,
    rollout_depth: int = 0,
    rollout_temp: float = 0.0,
    label: str = "",
) -> dict[str, Any]:
    per_tier: dict[str, Any] = {}
    raw_by_task: dict[str, dict[str, Any]] = {}
    overall_solved: list[bool] = []
    overall_ratios: list[float] = []
    overall_sims: list[int] = []
    overall_s_scores: list[float] = []
    overall_u_scores: list[float] = []

    for tier, probs in sorted(problems_by_tier.items()):
        t_solved, t_ratios, t_sims, t_s_scores, t_u_scores = _run_batched_eval(
            problems=probs,
            batch_predict_fn=batch_predict_fn,
            single_eval_fn=single_eval_fn,
            search_cfg=search_cfg,
            mcts_batch_size=mcts_batch_size,
            seed=eval_seed + tier * 1000,
            prior_temp=prior_temp,
            min_prior_prob=min_prior_prob,
            rollout_depth=rollout_depth,
            rollout_temp=rollout_temp,
        )
        t_stats = _summarize_code_bucket(
            t_solved, t_ratios, t_sims, t_s_scores, t_u_scores
        )
        per_tier[str(tier)] = t_stats
        if label:
            print(
                f"[Eval:{label}] Tier {tier} done: "
                f"{t_stats['num_solved']}/{t_stats['num_problems']} "
                f"({t_stats['solve_rate']:.3f}), avg_sims={t_stats['avg_simulations']:.1f}",
                flush=True,
            )
        _accumulate_by_task(raw_by_task, probs, t_solved, t_ratios, t_sims, is_ood=False)
        overall_solved.extend(t_solved)
        overall_ratios.extend(t_ratios)
        overall_sims.extend(t_sims)
        overall_s_scores.extend(t_s_scores)
        overall_u_scores.extend(t_u_scores)

    overall = _summarize_code_bucket(
        overall_solved, overall_ratios, overall_sims, overall_s_scores, overall_u_scores
    )
    out: dict[str, Any] = {
        "overall": overall,
        "per_tier": per_tier,
        "by_task": {},
    }
    if ood_problems:
        o_solved, o_ratios, o_sims, o_s_scores, o_u_scores = _run_batched_eval(
            problems=ood_problems,
            batch_predict_fn=batch_predict_fn,
            single_eval_fn=single_eval_fn,
            search_cfg=search_cfg,
            mcts_batch_size=mcts_batch_size,
            seed=eval_seed + 50000,
            prior_temp=prior_temp,
            min_prior_prob=min_prior_prob,
            rollout_depth=rollout_depth,
            rollout_temp=rollout_temp,
        )
        ood_stats = _summarize_code_bucket(
            o_solved, o_ratios, o_sims, o_s_scores, o_u_scores
        )
        out["ood_unseen"] = ood_stats
        if label:
            print(
                f"[Eval:{label}] OOD Unseen done: "
                f"{ood_stats['num_solved']}/{ood_stats['num_problems']} "
                f"({ood_stats['solve_rate']:.3f}), avg_sims={ood_stats['avg_simulations']:.1f}",
                flush=True,
            )
        _accumulate_by_task(
            raw_by_task, ood_problems, o_solved, o_ratios, o_sims, is_ood=True
        )

    out["by_task"] = _finalize_by_task(raw_by_task)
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
        block = report.get(key)
        if not block:
            continue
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

    by_task = report.get("quintessa", {}).get("by_task", {})
    if by_task:
        lines.append("")
        lines.append("### Per-Task Breakdown (Quintessa)")
        lines.append("| Task | Tier | OOD | Solved | Solve Rate | Avg Pass Ratio | Avg Sims |")
        lines.append("|---|---:|:---:|---:|---:|---:|---:|")
        for task_name, st in by_task.items():
            ood_flag = "YES" if st["is_ood"] else "no"
            lines.append(
                f"| {task_name} | {st['tier']} | {ood_flag} | "
                f"{st['solved']}/{st['total']} | "
                f"{st['solve_rate']:.3f} | "
                f"{st['avg_pass_ratio']:.3f} | "
                f"{st['avg_sims']:.1f} |"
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
    prior_temp: float = 1.0,
    c_puct: float | None = None,
    min_prior_prob: float = 0.0,
    rollout_depth: int = 0,
    rollout_temp: float = 0.0,
    skip_uniform: bool = False,
) -> dict[str, Any]:
    """Run held-out batched evaluation comparing Uniform MCTS vs Quintessa v3."""
    raw_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_cfg = ModelConfig.from_yaml(config_path)
    base_search_cfg = SearchConfig.from_yaml(config_path)
    uniform_search_cfg = replace(base_search_cfg, num_simulations=int(simulations))
    quintessa_search_cfg = replace(
        uniform_search_cfg,
        c_puct=float(c_puct) if c_puct is not None else uniform_search_cfg.c_puct,
    )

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

    uniform_metrics: dict[str, Any] | None = None
    if not skip_uniform:
        uniform_metrics = _evaluate_suite(
            problems_by_tier=problems_by_tier,
            ood_problems=ood_problems,
            batch_predict_fn=uniform_code_batch_evaluator,
            single_eval_fn=uniform_code_single_evaluator,
            search_cfg=uniform_search_cfg,
            mcts_batch_size=mcts_batch_size,
            eval_seed=eval_seed,
            prior_temp=1.0,
            label="Uniform MCTS",
        )
    quintessa_metrics = _evaluate_suite(
        problems_by_tier=problems_by_tier,
        ood_problems=ood_problems,
        batch_predict_fn=_quintessa_batch_fn,
        single_eval_fn=model.predict_state,
        search_cfg=quintessa_search_cfg,
        mcts_batch_size=mcts_batch_size,
        eval_seed=eval_seed,
        prior_temp=float(prior_temp),
        min_prior_prob=float(min_prior_prob),
        rollout_depth=int(rollout_depth),
        rollout_temp=float(rollout_temp),
        label="Quintessa v3",
    )

    report: dict[str, Any] = {
        "eval_seed": int(eval_seed),
        "tiers": list(target_tiers),
        "problems_per_tier": int(problems_per_tier),
        "num_simulations": int(quintessa_search_cfg.num_simulations),
        "mcts_batch_size": int(mcts_batch_size),
        "prior_temp": float(prior_temp),
        "min_prior_prob": float(min_prior_prob),
        "rollout_depth": int(rollout_depth),
        "rollout_temp": float(rollout_temp),
        "c_puct": float(quintessa_search_cfg.c_puct),
        "skip_uniform": bool(skip_uniform),
        "ood_tasks": ood_list,
        "quintessa": quintessa_metrics,
    }
    if uniform_metrics is not None:
        report["uniform"] = uniform_metrics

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
    parser.add_argument("--prior-temp", type=float, default=1.0)
    parser.add_argument("--c-puct", type=float, default=None)
    parser.add_argument("--min-prior-prob", type=float, default=0.0)
    parser.add_argument("--rollout-depth", type=int, default=0)
    parser.add_argument("--rollout-temp", type=float, default=0.0)
    parser.add_argument("--skip-uniform", action="store_true")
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
        prior_temp=args.prior_temp,
        c_puct=args.c_puct,
        min_prior_prob=args.min_prior_prob,
        rollout_depth=args.rollout_depth,
        rollout_temp=args.rollout_temp,
        skip_uniform=args.skip_uniform,
    )


if __name__ == "__main__":
    main()
