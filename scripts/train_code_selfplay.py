"""Batched RLVR self-play training loop for Quintessa v3 program synthesis."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
import yaml

from data_code.generator import CodeProblemGenerator, CodeSynthesisProblem
from env_code.state import CodeSynthesisState
from model.heads import QuintessaSystemOne
from model.transformer import ModelConfig
from scripts.checkpoint import load_checkpoint, save_checkpoint_atomic
from scripts.train_supervised import TrainingConfig, resolve_device
from search.mcts import MCTS, SearchConfig, SearchResult
from training.code_dataset import (
    CodeStepDataset,
    CodeTrajectoryRecord,
    compute_code_loss,
    load_code_trajectories,
    make_code_collate_fn,
    resolve_amp_dtype,
    save_code_trajectories,
)


def _parse_task_csv(raw: str | None) -> set[str]:
    if not raw:
        return set()
    return {item.strip() for item in raw.split(",") if item.strip()}


def _record_key(rec: CodeTrajectoryRecord) -> tuple[Any, ...]:
    io_key = tuple((tuple(tuple(x) if isinstance(x, list) else x for x in inp), tuple(out) if isinstance(out, list) else out) for inp, out in rec.io_examples)
    act_key = tuple((tuple(p), int(r)) for p, r in rec.actions)
    return (rec.task_name, io_key, act_key, rec.solved)


def build_prioritized_sample_weights(
    sample_is_novel: Sequence[bool],
    novel_batch_ratio: float,
) -> tuple[list[float], float]:
    """Compute per-sample weights so novel samples receive ~novel_batch_ratio mass."""
    total = len(sample_is_novel)
    if total == 0:
        return [], 0.0
    n_novel = sum(1 for flag in sample_is_novel if flag)
    n_base = total - n_novel
    if n_novel == 0:
        return [1.0] * total, 0.0
    if n_base == 0:
        return [1.0] * total, 1.0
    if novel_batch_ratio <= 0.0:
        return [1.0] * total, n_novel / total

    ratio = min(max(float(novel_batch_ratio), 0.0), 0.99)
    w_novel = ratio / n_novel
    w_base = (1.0 - ratio) / n_base
    weights = [w_novel if flag else w_base for flag in sample_is_novel]
    return weights, ratio


def _train_code_on_buffer(
    model: QuintessaSystemOne,
    optimizer: torch.optim.Optimizer,
    records: Sequence[CodeTrajectoryRecord],
    model_cfg: ModelConfig,
    train_cfg: TrainingConfig,
    search_cfg: SearchConfig,
    batch_size: int,
    epochs: int,
    torch_device: torch.device,
    resolved_amp: torch.dtype | None,
    scaler: torch.amp.GradScaler,
    global_step: int,
    novel_keys: set[tuple[Any, ...]] | None = None,
    novel_batch_ratio: float = 0.25,
) -> tuple[float, float, int, float]:
    """Train System 1 over the replay buffer with optional prioritized novel sampling."""
    if not records or epochs <= 0:
        return 0.0, 0.0, global_step, 0.0

    # Build dataset once while tracking which step samples belong to the novel pool
    novel_set = novel_keys or set()
    dataset = CodeStepDataset(
        records=[],
        max_seq_len=model_cfg.max_seq_len,
        num_rules=model_cfg.num_rules,
        value_discount=train_cfg.value_discount,
        max_steps=search_cfg.max_steps,
    )
    sample_is_novel: list[bool] = []
    for rec in records:
        before = len(dataset.samples)
        sub_ds = CodeStepDataset(
            records=[rec],
            max_seq_len=model_cfg.max_seq_len,
            num_rules=model_cfg.num_rules,
            value_discount=train_cfg.value_discount,
            max_steps=search_cfg.max_steps,
        )
        dataset.samples.extend(sub_ds.samples)
        added = len(dataset.samples) - before
        if added > 0:
            is_nov = rec.solved and (_record_key(rec) in novel_set)
            sample_is_novel.extend([is_nov] * added)

    if len(dataset) == 0:
        return 0.0, 0.0, global_step, 0.0

    weights, effective_novel_share = build_prioritized_sample_weights(
        sample_is_novel, novel_batch_ratio
    )
    has_mix = any(sample_is_novel) and not all(sample_is_novel)
    if has_mix and novel_batch_ratio > 0.0:
        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(dataset),
            replacement=True,
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            collate_fn=make_code_collate_fn(model_cfg.max_seq_len, model_cfg.num_rules),
        )
    else:
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=make_code_collate_fn(model_cfg.max_seq_len, model_cfg.num_rules),
        )

    use_autocast = resolved_amp is not None and torch_device.type == "cuda"
    use_scaler = use_autocast and resolved_amp == torch.float16
    last_loss = 0.0
    last_acc = 0.0

    for _ in range(epochs):
        model.train()
        loss_sum = 0.0
        acc_sum = 0.0
        total_items = 0
        choice_items = 0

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
                    total_loss, _, _, top1_acc = compute_code_loss(
                        output=out,
                        target_action_idx=target_action_idx,
                        legal_mask=legal_mask,
                        target_score=target_score,
                        score_loss_weight=train_cfg.score_loss_weight,
                    )
            else:
                out = model(
                    token_ids=token_ids,
                    depths=depths,
                    parent_indices=parent_indices,
                    attention_mask=attention_mask,
                    legal_mask=legal_mask,
                )
                total_loss, _, _, top1_acc = compute_code_loss(
                    output=out,
                    target_action_idx=target_action_idx,
                    legal_mask=legal_mask,
                    target_score=target_score,
                    score_loss_weight=train_cfg.score_loss_weight,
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
            loss_sum += float(total_loss.item()) * bs
            acc_sum += float(top1_acc.item()) * valid_cnt
            total_items += bs
            choice_items += valid_cnt

        last_loss = loss_sum / max(1, total_items)
        last_acc = acc_sum / max(1, choice_items) if choice_items > 0 else 0.0

    return last_loss, last_acc, global_step, effective_novel_share


def _sample_iteration_problems(
    gen: CodeProblemGenerator,
    tiers: Sequence[int],
    problems_per_tier: int,
    include_tasks: set[str],
    exclude_tasks: set[str],
) -> list[CodeSynthesisProblem]:
    problems: list[CodeSynthesisProblem] = []
    for tier in tiers:
        candidates = [
            t
            for t in gen.list_tasks(tier=int(tier))
            if (not include_tasks or t in include_tasks) and (t not in exclude_tasks)
        ]
        if not candidates:
            continue
        for idx in range(problems_per_tier):
            task_name = candidates[idx % len(candidates)]
            problems.append(gen.generate_problem(task_name=task_name, num_examples=4))
    return problems


def run_code_selfplay(
    config_path: Path,
    ckpt_dir: Path,
    buffer_dir: Path,
    init_ckpt: Path | None = None,
    init_buffer: Path | None = None,
    iterations: int = 10,
    problems_per_tier: int = 25,
    simulations: int = 128,
    mcts_batch_size: int = 16,
    train_epochs_per_iter: int = 3,
    batch_size: int | None = None,
    device: str = "auto",
    amp_dtype: str = "auto",
    include_tasks: Sequence[str] | set[str] = (),
    exclude_tasks: Sequence[str] | set[str] = (),
    seed: int = 100,
    resume: bool = False,
    record_unsolved: bool = True,
    prior_temp: float = 1.75,
    c_puct: float = 2.5,
    dirichlet_alpha: float = 0.3,
    dirichlet_eps: float = 0.25,
    min_prior_prob: float = 0.03,
    rollout_depth: int = 0,
    rollout_temp: float = 0.0,
    max_unsolved_per_iter: int = 15,
    novel_task_weight: int = 3,
    novel_batch_ratio: float = 0.25,
) -> dict[str, Any]:
    """Run batched MCTS self-play and GPU/CPU training loop for Quintessa v3."""
    if not (0.0 <= novel_batch_ratio < 1.0):
        raise ValueError(f"novel_batch_ratio must be in [0, 1), got {novel_batch_ratio}")
    torch.manual_seed(seed)
    raw_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_cfg = ModelConfig.from_yaml(config_path)
    search_cfg = SearchConfig.from_yaml(config_path)
    train_cfg = TrainingConfig.from_yaml(config_path)
    curr_cfg = raw_cfg.get("curriculum", {}) if isinstance(raw_cfg, dict) else {}

    search_cfg = replace(
        search_cfg,
        num_simulations=int(simulations),
        c_puct=float(c_puct),
    )
    effective_bs = int(batch_size) if batch_size is not None else train_cfg.batch_size
    tiers = tuple(int(t) for t in curr_cfg.get("tiers", (1, 2, 3)))

    inc_set = {t.strip() for t in include_tasks if t.strip()}
    exc_set = {t.strip() for t in exclude_tasks if t.strip()}

    warmup_tasks: set[str] = set()
    if init_buffer is not None and init_buffer.exists():
        warmup_records = load_code_trajectories(init_buffer)
        warmup_tasks = {r.task_name for r in warmup_records}
    else:
        warmup_records = []

    buffer_path = buffer_dir / "code_replay_buffer.jsonl"
    if buffer_path.exists():
        records = load_code_trajectories(buffer_path)
    elif warmup_records:
        records = list(warmup_records)
    else:
        records = []
    seen_keys = {_record_key(r) for r in records}
    novel_keys: set[tuple[Any, ...]] = {
        _record_key(r) for r in records if r.solved and r.task_name not in warmup_tasks
    }

    torch_device = resolve_device(device)
    resolved_amp = resolve_amp_dtype(amp_dtype, torch_device)
    use_scaler = resolved_amp == torch.float16 and torch_device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model = QuintessaSystemOne(model_cfg).to(torch_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
    )

    latest_path = ckpt_dir / "latest.pt"
    best_path = ckpt_dir / "best.pt"
    start_iter = 1
    global_step = 0
    best_solve_rate = -1.0

    if resume:
        if latest_path.exists():
            meta = load_checkpoint(
                latest_path, model, optimizer=optimizer, map_location=torch_device
            )
            start_iter = int(meta["extra"].get("iteration", meta["epoch"])) + 1
            global_step = int(meta["global_step"])
            best_solve_rate = float(meta["extra"].get("best_solve_rate", -1.0))
        elif init_ckpt is not None and init_ckpt.exists():
            load_checkpoint(init_ckpt, model, optimizer=None, map_location=torch_device)
        else:
            raise FileNotFoundError(
                f"Cannot resume: neither {latest_path} nor init_ckpt exists"
            )
    elif init_ckpt is not None and init_ckpt.exists():
        load_checkpoint(init_ckpt, model, optimizer=None, map_location=torch_device)

    history: list[dict[str, Any]] = []
    final_iteration = start_iter - 1

    def _batch_predict(states: list[Any]):
        return model.predict_states_batch(states, amp_dtype=resolved_amp)

    for iteration in range(start_iter, iterations + 1):
        iter_seed = seed + iteration * 10000
        gen = CodeProblemGenerator(seed=iter_seed)
        problems = _sample_iteration_problems(
            gen=gen,
            tiers=tiers,
            problems_per_tier=problems_per_tier,
            include_tasks=inc_set,
            exclude_tasks=exc_set,
        )

        root_states = [
            CodeSynthesisState.from_problem(prob, max_steps=search_cfg.max_steps)
            for prob in problems
        ]

        searcher = MCTS(
            evaluator=model.predict_state,
            config=search_cfg,
            seed=iter_seed,
            prior_temp=float(prior_temp),
            dirichlet_alpha=float(dirichlet_alpha),
            dirichlet_eps=float(dirichlet_eps),
            min_prior_prob=float(min_prior_prob),
            rollout_depth=int(rollout_depth),
            rollout_temp=float(rollout_temp),
        )
        all_results: list[SearchResult] = []
        chunk = max(1, int(mcts_batch_size))
        for start in range(0, len(root_states), chunk):
            wave_roots = root_states[start : start + chunk]
            all_results.extend(
                searcher.search_batch(
                    wave_roots,
                    num_simulations=simulations,
                    batch_predict_fn=_batch_predict,
                    add_dirichlet_noise=False,
                )
            )

        num_solved = 0
        num_new = 0
        solved_tasks_set: set[str] = set()
        novel_tasks_set: set[str] = set()
        unsolved_candidates: list[CodeTrajectoryRecord] = []

        for prob, root_st, res in zip(problems, root_states, all_results):
            if res.solved and res.final_state is not None:
                num_solved += 1
                solved_tasks_set.add(prob.task_name)
                if prob.task_name not in warmup_tasks:
                    novel_tasks_set.add(prob.task_name)
                rec = CodeTrajectoryRecord(
                    problem_id=prob.problem_id,
                    tier=prob.tier,
                    task_name=prob.task_name,
                    io_examples=prob.io_examples,
                    actions=[
                        ([int(i) for i in p], int(r))
                        for p, r in res.final_state.history
                    ],
                    solved=True,
                    final_pass_ratio=float(res.final_state.pass_ratio),
                    soft_score=float(getattr(res.final_state, "soft_score", 1.0)),
                )
                key = _record_key(rec)
                if key not in seen_keys:
                    seen_keys.add(key)
                    if rec.task_name not in warmup_tasks:
                        novel_keys.add(key)
                    repeat_n = (
                        max(1, int(novel_task_weight))
                        if rec.task_name not in warmup_tasks
                        else 1
                    )
                    for _ in range(repeat_n):
                        records.append(rec)
                    num_new += repeat_n
            elif record_unsolved and max_unsolved_per_iter > 0:
                best_actions: list[tuple[list[int], int]] = []
                pass_ratio = 0.0
                soft_score = 0.0
                if res.root_action_visits:
                    top_act = max(
                        res.root_action_visits.items(), key=lambda kv: kv[1]
                    )[0]
                    best_actions.append(([int(i) for i in top_act[0]], int(top_act[1])))
                    try:
                        nxt = root_st.apply_action(top_act)
                        pass_ratio = float(nxt.pass_ratio)
                        soft_score = float(getattr(nxt, "soft_score", pass_ratio))
                    except Exception:
                        pass_ratio = 0.0
                        soft_score = 0.0
                rec = CodeTrajectoryRecord(
                    problem_id=prob.problem_id,
                    tier=prob.tier,
                    task_name=prob.task_name,
                    io_examples=prob.io_examples,
                    actions=best_actions,
                    solved=False,
                    final_pass_ratio=pass_ratio,
                    soft_score=soft_score,
                )
                if _record_key(rec) not in seen_keys:
                    unsolved_candidates.append(rec)

        if unsolved_candidates and max_unsolved_per_iter > 0:
            # Prefer near-miss (soft_score / pass_ratio > 0) trajectories while keeping dead ends
            unsolved_candidates.sort(
                key=lambda r: (
                    float(r.soft_score) if r.soft_score is not None else r.final_pass_ratio,
                    r.final_pass_ratio,
                ),
                reverse=True,
            )
            for rec in unsolved_candidates[: int(max_unsolved_per_iter)]:
                key = _record_key(rec)
                if key not in seen_keys:
                    seen_keys.add(key)
                    records.append(rec)
                    num_new += 1

        solve_rate = num_solved / len(problems) if problems else 0.0
        save_code_trajectories(buffer_path, records)

        avg_loss, avg_acc, global_step, effective_novel_share = _train_code_on_buffer(
            model=model,
            optimizer=optimizer,
            records=records,
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            search_cfg=search_cfg,
            batch_size=effective_bs,
            epochs=train_epochs_per_iter,
            torch_device=torch_device,
            resolved_amp=resolved_amp,
            scaler=scaler,
            global_step=global_step,
            novel_keys=novel_keys,
            novel_batch_ratio=novel_batch_ratio,
        )

        metrics: dict[str, Any] = {
            "iteration": iteration,
            "solve_rate": solve_rate,
            "buffer_size": len(records),
            "novel_pool_size": len(novel_keys),
            "novel_sample_share": effective_novel_share,
            "loss": avg_loss,
            "top1_acc": avg_acc,
            "num_solved": num_solved,
            "num_problems": len(problems),
            "num_new": num_new,
            "solved_tasks": sorted(solved_tasks_set),
            "novel_solved_tasks": sorted(novel_tasks_set),
        }
        history.append(metrics)
        final_iteration = iteration

        solved_tasks_str = "{" + ", ".join(sorted(solved_tasks_set)) + "}"
        print(
            f"[Iter {iteration}/{iterations}] "
            f"solve_rate={solve_rate:.3f} ({num_solved}/{len(problems)}) "
            f"new={num_new} buffer={len(records)} "
            f"novel_pool={len(novel_keys)} novel_share={effective_novel_share:.2%} "
            f"loss={avg_loss:.4f} acc={avg_acc:.3f} "
            f"solved_tasks={solved_tasks_str}",
            flush=True,
        )

        extra = {"iteration": iteration, "best_solve_rate": max(best_solve_rate, solve_rate)}
        if solve_rate > best_solve_rate:
            best_solve_rate = solve_rate
            save_checkpoint_atomic(
                best_path,
                model=model,
                optimizer=optimizer,
                epoch=iteration,
                global_step=global_step,
                metrics=metrics,
                extra=extra,
            )

        save_checkpoint_atomic(
            latest_path,
            model=model,
            optimizer=optimizer,
            epoch=iteration,
            global_step=global_step,
            metrics=metrics,
            extra=extra,
        )

    return {
        "final_iteration": final_iteration,
        "global_step": global_step,
        "best_solve_rate": best_solve_rate,
        "buffer_size": len(records),
        "history": history,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batched RLVR self-play training for Quintessa v3"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/v3_synthesis.yaml"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/code_selfplay"))
    parser.add_argument("--buffer-dir", type=Path, default=Path("replay_buffers/code_selfplay"))
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--init-buffer", type=Path, default=None)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--problems-per-tier", type=int, default=25)
    parser.add_argument("--simulations", type=int, default=128)
    parser.add_argument("--mcts-batch-size", type=int, default=16)
    parser.add_argument("--train-epochs-per-iter", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--amp-dtype", choices=("auto", "bf16", "fp16", "none"), default="auto"
    )
    parser.add_argument("--include-tasks", type=str, default="")
    parser.add_argument("--exclude-tasks", type=str, default="")
    parser.add_argument("--prior-temp", type=float, default=1.75)
    parser.add_argument("--c-puct", type=float, default=2.5)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.3)
    parser.add_argument("--dirichlet-eps", type=float, default=0.25)
    parser.add_argument("--min-prior-prob", type=float, default=0.03)
    parser.add_argument("--rollout-depth", type=int, default=0)
    parser.add_argument("--rollout-temp", type=float, default=0.0)
    parser.add_argument("--max-unsolved-per-iter", type=int, default=15)
    parser.add_argument("--novel-task-weight", type=int, default=3)
    parser.add_argument("--novel-batch-ratio", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_code_selfplay(
        config_path=args.config,
        ckpt_dir=args.ckpt_dir,
        buffer_dir=args.buffer_dir,
        init_ckpt=args.init_ckpt,
        init_buffer=args.init_buffer,
        iterations=args.iterations,
        problems_per_tier=args.problems_per_tier,
        simulations=args.simulations,
        mcts_batch_size=args.mcts_batch_size,
        train_epochs_per_iter=args.train_epochs_per_iter,
        batch_size=args.batch_size,
        device=args.device,
        amp_dtype=args.amp_dtype,
        include_tasks=_parse_task_csv(args.include_tasks),
        exclude_tasks=_parse_task_csv(args.exclude_tasks),
        seed=args.seed,
        resume=args.resume,
        prior_temp=args.prior_temp,
        c_puct=args.c_puct,
        dirichlet_alpha=args.dirichlet_alpha,
        dirichlet_eps=args.dirichlet_eps,
        min_prior_prob=args.min_prior_prob,
        rollout_depth=args.rollout_depth,
        rollout_temp=args.rollout_temp,
        max_unsolved_per_iter=args.max_unsolved_per_iter,
        novel_task_weight=args.novel_task_weight,
        novel_batch_ratio=args.novel_batch_ratio,
    )


if __name__ == "__main__":
    main()
