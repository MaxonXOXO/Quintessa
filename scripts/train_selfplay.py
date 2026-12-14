"""Iterative RLVR self-play training loop for Quintessa."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import multiprocessing as mp
from pathlib import Path
import sys
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import sympy as sp
import torch
from torch.utils.data import DataLoader
import yaml

from data.generator import GeneratedProblem, ProblemGenerator
from data.replay_buffer import ReplayBuffer
from model.heads import QuintessaSystemOne
from model.transformer import ModelConfig
from scripts.checkpoint import load_checkpoint, save_checkpoint_atomic
from scripts.train_supervised import (
    TrainingConfig,
    TrajectoryStepDataset,
    compute_supervised_loss,
    make_collate_fn,
    resolve_device,
)
from search.mcts import MCTS, SearchConfig, SearchResult

_WORKER_MODEL: QuintessaSystemOne | None = None
_WORKER_SEARCH_CFG: SearchConfig | None = None


def _init_selfplay_worker(
    model_cfg: ModelConfig,
    cpu_state_dict: dict[str, torch.Tensor],
    search_cfg: SearchConfig,
) -> None:
    """Initialize CPU System 1 model once per spawned self-play worker process."""
    global _WORKER_MODEL, _WORKER_SEARCH_CFG
    model = QuintessaSystemOne(model_cfg)
    model.load_state_dict(cpu_state_dict)
    model.eval()
    _WORKER_MODEL = model
    _WORKER_SEARCH_CFG = search_cfg


def _run_worker_search(
    task: tuple[str, str, int],
) -> SearchResult:
    """Run MCTS in a spawned worker using the worker-local CPU System 1 model."""
    assert _WORKER_MODEL is not None and _WORKER_SEARCH_CFG is not None
    integrand_srepr, var_name, mcts_seed = task
    integrand = sp.sympify(integrand_srepr)
    var = sp.Symbol(var_name)
    searcher = MCTS(
        evaluator=_WORKER_MODEL.predict_state,
        config=_WORKER_SEARCH_CFG,
        seed=mcts_seed,
    )
    return searcher.solve(integrand, var=var, add_dirichlet_noise=True)


def _search_problems(
    problems: list[GeneratedProblem],
    var: sp.Symbol,
    model: QuintessaSystemOne,
    model_cfg: ModelConfig,
    search_cfg: SearchConfig,
    iter_seed: int,
    num_workers: int,
) -> list[SearchResult]:
    """Run MCTS across generated problems in-process or via spawn worker pool."""
    if num_workers <= 1:
        results: list[SearchResult] = []
        for idx, prob in enumerate(problems):
            searcher = MCTS(
                evaluator=model.predict_state,
                config=search_cfg,
                seed=iter_seed + idx,
            )
            results.append(
                searcher.solve(prob.integrand, var=var, add_dirichlet_noise=True)
            )
        return results

    cpu_state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    tasks = [
        (prob.canonical_key, var.name, iter_seed + idx)
        for idx, prob in enumerate(problems)
    ]
    mp_ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=mp_ctx,
        initializer=_init_selfplay_worker,
        initargs=(model_cfg, cpu_state_dict, search_cfg),
    ) as pool:
        return list(pool.map(_run_worker_search, tasks))


def _train_on_buffer(
    model: QuintessaSystemOne,
    optimizer: torch.optim.Optimizer,
    buf: ReplayBuffer,
    model_cfg: ModelConfig,
    train_cfg: TrainingConfig,
    batch_size: int,
    epochs: int,
    torch_device: torch.device,
    global_step: int,
) -> tuple[float, float, int]:
    """Train System 1 over the current replay buffer for `epochs` epochs."""
    if len(buf) == 0 or epochs <= 0:
        return 0.0, 0.0, global_step

    dataset = TrajectoryStepDataset(
        buf.records,
        max_seq_len=model_cfg.max_seq_len,
        num_rules=model_cfg.num_rules,
        value_discount=train_cfg.value_discount,
    )
    if len(dataset) == 0:
        return 0.0, 0.0, global_step

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=make_collate_fn(model_cfg.max_seq_len, model_cfg.num_rules),
    )

    last_loss = 0.0
    last_acc = 0.0
    for _ in range(epochs):
        model.train()
        loss_sum = 0.0
        acc_sum = 0.0
        count = 0

        for batch in loader:
            token_ids = batch["token_ids"].to(torch_device)
            depths = batch["depths"].to(torch_device)
            parent_indices = batch["parent_indices"].to(torch_device)
            attention_mask = batch["attention_mask"].to(torch_device)
            legal_mask = batch["legal_mask"].to(torch_device)
            target_action_idx = batch["target_action_idx"].to(torch_device)
            score_target = batch["score_target"].to(torch_device)

            optimizer.zero_grad(set_to_none=True)
            out = model(
                token_ids=token_ids,
                depths=depths,
                parent_indices=parent_indices,
                attention_mask=attention_mask,
                legal_mask=legal_mask,
            )
            total_loss, _, _, top1_acc = compute_supervised_loss(
                output=out,
                target_action_idx=target_action_idx,
                legal_mask=legal_mask,
                score_target=score_target,
                score_loss_weight=train_cfg.score_loss_weight,
            )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            optimizer.step()
            global_step += 1

            bs = token_ids.shape[0]
            loss_sum += float(total_loss.item()) * bs
            acc_sum += float(top1_acc.item()) * bs
            count += bs

        last_loss = loss_sum / count
        last_acc = acc_sum / count

    return last_loss, last_acc, global_step


def run_selfplay(
    config_path: Path,
    ckpt_dir: Path,
    buffer_dir: Path,
    init_ckpt: Path | None = None,
    init_buffer: Path | None = None,
    iterations: int = 10,
    problems_per_tier: int = 20,
    simulations: int | None = None,
    train_epochs_per_iter: int = 2,
    batch_size: int | None = None,
    num_workers: int = 1,
    seed: int = 100,
    device: str = "auto",
    resume: bool = False,
) -> dict[str, Any]:
    """Run iterative RLVR self-play (generate -> MCTS -> harvest -> train -> checkpoint)."""
    torch.manual_seed(seed)
    raw_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_cfg = ModelConfig.from_yaml(config_path)
    search_cfg = SearchConfig.from_yaml(config_path)
    train_cfg = TrainingConfig.from_yaml(config_path)
    curr_cfg = raw_cfg.get("curriculum", {}) if isinstance(raw_cfg, dict) else {}

    if simulations is not None:
        search_cfg = replace(search_cfg, num_simulations=int(simulations))

    effective_bs = int(batch_size) if batch_size is not None else train_cfg.batch_size
    tiers = tuple(int(t) for t in curr_cfg.get("tiers", (1, 2, 3)))

    buffer_path = buffer_dir / "replay_buffer.jsonl"
    if buffer_path.exists():
        buf = ReplayBuffer.load_jsonl(buffer_path)
    elif init_buffer is not None and init_buffer.exists():
        buf = ReplayBuffer.load_jsonl(init_buffer)
    else:
        buf = ReplayBuffer()

    torch_device = resolve_device(device)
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

    for iteration in range(start_iter, iterations + 1):
        iter_seed = seed + iteration * 10000
        gen = ProblemGenerator(seed=iter_seed)
        problems: list[GeneratedProblem] = []
        for tier in tiers:
            problems.extend(gen.generate_batch(problems_per_tier, tier=tier))

        results = _search_problems(
            problems=problems,
            var=gen.var,
            model=model,
            model_cfg=model_cfg,
            search_cfg=search_cfg,
            iter_seed=iter_seed,
            num_workers=num_workers,
        )

        num_solved = 0
        num_new = 0
        for prob, res in zip(problems, results):
            if res.solved and res.final_state is not None:
                num_solved += 1
                if buf.add_solved_state(res.final_state, tier=prob.tier, source="mcts"):
                    num_new += 1

        solve_rate = num_solved / len(problems) if problems else 0.0
        buf.save_jsonl(buffer_path)

        avg_loss, avg_acc, global_step = _train_on_buffer(
            model=model,
            optimizer=optimizer,
            buf=buf,
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            batch_size=effective_bs,
            epochs=train_epochs_per_iter,
            torch_device=torch_device,
            global_step=global_step,
        )

        metrics: dict[str, Any] = {
            "iteration": iteration,
            "solve_rate": solve_rate,
            "buffer_size": len(buf),
            "loss": avg_loss,
            "top1_acc": avg_acc,
            "num_solved": num_solved,
            "num_problems": len(problems),
            "num_new": num_new,
        }
        history.append(metrics)
        final_iteration = iteration

        print(
            f"[Iter {iteration}/{iterations}] "
            f"solve_rate={solve_rate:.3f} ({num_solved}/{len(problems)}) "
            f"new={num_new} buffer={len(buf)} loss={avg_loss:.4f} acc={avg_acc:.3f}"
        )

        if solve_rate > best_solve_rate:
            best_solve_rate = solve_rate
            save_checkpoint_atomic(
                best_path,
                model=model,
                optimizer=optimizer,
                epoch=iteration,
                global_step=global_step,
                metrics=metrics,
                extra={"iteration": iteration, "best_solve_rate": best_solve_rate},
            )

        save_checkpoint_atomic(
            latest_path,
            model=model,
            optimizer=optimizer,
            epoch=iteration,
            global_step=global_step,
            metrics=metrics,
            extra={"iteration": iteration, "best_solve_rate": best_solve_rate},
        )

    return {
        "final_iteration": final_iteration,
        "global_step": global_step,
        "best_solve_rate": best_solve_rate,
        "buffer_size": len(buf),
        "history": history,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Iterative RLVR self-play training for Quintessa"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/v1_integration.yaml"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/selfplay"))
    parser.add_argument("--buffer-dir", type=Path, default=Path("replay_buffers"))
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--init-buffer", type=Path, default=None)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--problems-per-tier", type=int, default=20)
    parser.add_argument("--simulations", type=int, default=None)
    parser.add_argument("--train-epochs-per-iter", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_selfplay(
        config_path=args.config,
        ckpt_dir=args.ckpt_dir,
        buffer_dir=args.buffer_dir,
        init_ckpt=args.init_ckpt,
        init_buffer=args.init_buffer,
        iterations=args.iterations,
        problems_per_tier=args.problems_per_tier,
        simulations=args.simulations,
        train_epochs_per_iter=args.train_epochs_per_iter,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
