"""Cartridge-agnostic RLVR self-play adapter trainer for Quintessa v5.2+.

Freezes the shared TreeAwarePrefixTransformer backbone (e.g. `v5_core.pt`) and
runs MCTS exploration + prioritized replay strictly on a `CartridgeAdapter`
(LoRA + embedding + typed Choice/Score heads).

Zero backbone weight drift is asserted after every iteration.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn.functional as F

from cartridges.base import Cartridge
from cartridges.registry import load_cartridge
from model.adapter import attach_adapter, load_adapter, save_adapter
from model.heads import QuintessaSystemOne
from model.transformer import ModelConfig
from scripts.checkpoint import load_checkpoint
from scripts.train_supervised import resolve_device
from search.mcts import MCTS, SearchConfig
from training.code_dataset import resolve_amp_dtype


@dataclass(frozen=True)
class RLVRStepRecord:
    """One supervised or value-only step record stored in the RLVR replay buffer."""

    token_ids: tuple[int, ...]
    depths: tuple[int, ...]
    parent_indices: tuple[int, ...]
    legal_positions: tuple[tuple[int, int], ...]
    target_pos: int
    target_rule: int
    score_target: float
    source: str
    policy_enabled: bool = True
    task_name: str = ""
    dedup_key: str = ""


def _tensor_checksum(t: torch.Tensor) -> str:
    data = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


def _sample_backbone_checksum(model: QuintessaSystemOne) -> str:
    layer0 = model.backbone.encoder.layers[0]
    lin = layer0.linear1
    weight = lin.base.weight if hasattr(lin, "base") and lin.base is not None else lin.weight
    return _tensor_checksum(weight)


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


def _resolve_pos(node_ref: Any, path_to_pos: Mapping[Any, int]) -> int | None:
    if node_ref in path_to_pos:
        return int(path_to_pos[node_ref])
    if isinstance(node_ref, int):
        return int(node_ref)
    return None


def _trajectory_to_steps(
    cartridge: Cartridge,
    spec: Any,
    actions: Sequence[tuple[Any, Any]],
    *,
    source: str,
    max_seq_len: int,
    value_discount: float = 0.92,
) -> list[RLVRStepRecord]:
    """Replay a verified action sequence from initial_state into RLVRStepRecords."""
    if not actions:
        return []
    state = cartridge.initial_state(spec)
    num_rules = cartridge.manifest.num_rules
    task_name = str(getattr(spec, "task_name", ""))
    total = len(actions)
    action_sig = ",".join(f"{n}:{int(r)}" for n, r in actions)
    steps: list[RLVRStepRecord] = []

    for idx, act in enumerate(actions):
        if cartridge.is_terminal(state):
            break
        try:
            tids, deps, parents, path_to_pos = _state_encoding_and_pos_map(
                cartridge, state, max_seq_len=max_seq_len
            )
        except ValueError:
            return []

        node_ref, raw_rule = act
        rule_id = int(raw_rule)
        target_pos = _resolve_pos(node_ref, path_to_pos)
        if (
            target_pos is None
            or not (0 <= target_pos < len(tids))
            or not (0 <= rule_id < num_rules)
        ):
            return []

        legal_positions: list[tuple[int, int]] = []
        for l_node, l_rule in cartridge.legal_actions(state):
            l_pos = _resolve_pos(l_node, path_to_pos)
            l_rid = int(l_rule)
            if l_pos is not None and 0 <= l_pos < len(tids) and 0 <= l_rid < num_rules:
                legal_positions.append((l_pos, l_rid))

        if (target_pos, rule_id) not in legal_positions:
            return []

        dist = max(0, total - 1 - idx)
        score_target = float(value_discount**dist)
        steps.append(
            RLVRStepRecord(
                token_ids=tids,
                depths=deps,
                parent_indices=parents,
                legal_positions=tuple(legal_positions),
                target_pos=target_pos,
                target_rule=rule_id,
                score_target=score_target,
                source=source,
                policy_enabled=True,
                task_name=task_name,
                dedup_key=f"{source}|{task_name}|{action_sig}|{idx}",
            )
        )
        try:
            state = cartridge.step(state, act)
        except Exception:
            return []

    return steps


def _partial_state_to_value_record(
    cartridge: Cartridge,
    state: Any,
    spec: Any,
    *,
    max_seq_len: int,
    task_name: str,
) -> RLVRStepRecord | None:
    """Convert a failed/partial state into a value-only negative calibration record."""
    try:
        tids, deps, parents, _path_to_pos = _state_encoding_and_pos_map(
            cartridge, state, max_seq_len=max_seq_len
        )
        v_res = cartridge.verify(state, spec)
    except Exception:
        return None
    val_target = float(min(0.85, max(0.0, float(v_res.soft_score) * 0.5)))
    sig = str(getattr(state, "canonical_key", hash(tids)))[:80]
    return RLVRStepRecord(
        token_ids=tids,
        depths=deps,
        parent_indices=parents,
        legal_positions=(),
        target_pos=0,
        target_rule=0,
        score_target=val_target,
        source="neg",
        policy_enabled=False,
        task_name=task_name,
        dedup_key=f"neg|{task_name}|{sig}|{val_target:.3f}",
    )


def save_replay_jsonl(records: Sequence[RLVRStepRecord], path: Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(asdict(rec), separators=(",", ":")) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)


def load_replay_jsonl(path: Path) -> list[RLVRStepRecord]:
    out: list[RLVRStepRecord] = []
    p = Path(path)
    if not p.is_file():
        return out
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            d = json.loads(s)
            out.append(
                RLVRStepRecord(
                    token_ids=tuple(int(x) for x in d["token_ids"]),
                    depths=tuple(int(x) for x in d["depths"]),
                    parent_indices=tuple(int(x) for x in d["parent_indices"]),
                    legal_positions=tuple((int(a), int(b)) for a, b in d["legal_positions"]),
                    target_pos=int(d["target_pos"]),
                    target_rule=int(d["target_rule"]),
                    score_target=float(d["score_target"]),
                    source=str(d["source"]),
                    policy_enabled=bool(d.get("policy_enabled", True)),
                    task_name=str(d.get("task_name", "")),
                    dedup_key=str(d.get("dedup_key", "")),
                )
            )
    return out


def _save_rlvr_ckpt_atomic(
    path: Path,
    adapter_state: dict[str, Any],
    optimizer_state: dict[str, Any] | None,
    iteration: int,
    metrics: dict[str, Any],
    adapter_cfg: dict[str, Any],
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    payload = {
        "iteration": int(iteration),
        "adapter_config": dict(adapter_cfg),
        "adapter_state_dict": adapter_state,
        "optimizer_state_dict": optimizer_state,
        "metrics": dict(metrics),
    }
    with tmp.open("wb") as fh:
        torch.save(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)


def _strip_teacher_labels(spec: Any) -> Any:
    """Return an unlabeled copy of spec with zero teacher ASTs/actions."""
    try:
        return replace(spec, reference_code=None, reference_actions=())
    except TypeError:
        return spec


def _sample_discovery_spec(
    cartridge: Cartridge,
    task_name: str,
    rng: random.Random,
) -> Any:
    """Generate an unlabeled I/O spec for task_name (NEVER includes teacher ASTs)."""
    if cartridge.manifest.name == "python_algo":
        from cartridges.python_algo.generator import AlgoProblemGenerator

        gen = AlgoProblemGenerator(seed=rng.getrandbits(32), randomize_io=True)
        if task_name in ("filter_k", "filter_k_gt", "filter_greater_than_k"):
            spec = gen.generate_problem(task_name="filter_greater_than_k", rng=rng)
            return _strip_teacher_labels(spec)
        if task_name in gen.list_tasks():
            spec = gen.generate_problem(task_name=task_name, rng=rng)
            return _strip_teacher_labels(spec)
        # Fallback to declarative contract spec
        return _strip_teacher_labels(
            cartridge.parse_spec(json.dumps({"spec": {"kind": task_name}}))
        )

    # Generic fallback for other cartridges
    for _ in range(30):
        cand = cartridge.generate_problem(rng, tier=rng.choice((1, 2, 3)))
        if getattr(cand, "task_name", "") == task_name:
            return _strip_teacher_labels(cand)
    return _strip_teacher_labels(cartridge.generate_problem(rng, tier=2))


def _sample_seen_spec(
    cartridge: Cartridge,
    rng: random.Random,
    exclude_tasks: set[str],
) -> Any:
    if cartridge.manifest.name == "python_algo":
        from cartridges.python_algo.generator import (
            AlgoProblemGenerator,
            ProceduralAlgoGenerator,
        )

        algo_gen = AlgoProblemGenerator(seed=rng.getrandbits(32), randomize_io=True)
        proc_gen = ProceduralAlgoGenerator(seed=rng.getrandbits(32), randomize_io=True)
        allowed = [t for t in algo_gen.list_tasks() if t not in exclude_tasks]
        if allowed and rng.random() < 0.65:
            return algo_gen.generate_problem(task_name=rng.choice(allowed), rng=rng)
        cands = proc_gen.generate(count=1, exclude_tasks=exclude_tasks, max_attempts=200)
        if cands:
            return cands[0]
        if allowed:
            return algo_gen.generate_problem(task_name=rng.choice(allowed), rng=rng)

    for _ in range(20):
        cand = cartridge.generate_problem(rng, tier=rng.choice((1, 2, 3)))
        if getattr(cand, "task_name", "") not in exclude_tasks:
            return cand
    return cartridge.generate_problem(rng, tier=1)


def _collate_rlvr_batch(
    batch: Sequence[RLVRStepRecord],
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
    torch.Tensor,
]:
    bsz = len(batch)
    max_len = max(len(ex.token_ids) for ex in batch)

    token_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    depths = torch.zeros((bsz, max_len), dtype=torch.long)
    parent_indices = torch.zeros((bsz, max_len), dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    legal_mask = torch.zeros((bsz, max_len, num_rules), dtype=torch.bool)
    target_indices = torch.zeros((bsz,), dtype=torch.long)
    score_targets = torch.zeros((bsz,), dtype=torch.float32)
    policy_mask = torch.zeros((bsz,), dtype=torch.bool)

    for i, ex in enumerate(batch):
        length = len(ex.token_ids)
        token_ids[i, :length] = torch.tensor(ex.token_ids, dtype=torch.long)
        depths[i, :length] = torch.tensor(ex.depths, dtype=torch.long)
        parent_indices[i, :length] = torch.tensor(ex.parent_indices, dtype=torch.long)
        attention_mask[i, :length] = True
        score_targets[i] = ex.score_target
        if ex.policy_enabled and ex.legal_positions:
            policy_mask[i] = True
            for pos, rid in ex.legal_positions:
                legal_mask[i, pos, rid] = True
            target_indices[i] = ex.target_pos * num_rules + ex.target_rule
        else:
            # Dummy legal bit so masked_choice_probs stays finite; masked out of loss via policy_mask
            legal_mask[i, 0, 0] = True

    return (
        token_ids.to(device),
        depths.to(device),
        parent_indices.to(device),
        attention_mask.to(device),
        legal_mask.to(device),
        target_indices.to(device),
        score_targets.to(device),
        policy_mask.to(device),
    )


def _compute_masked_policy_and_score_loss(
    logits: torch.Tensor,
    score: torch.Tensor,
    legal_mask: torch.Tensor,
    target_indices: torch.Tensor,
    score_targets: torch.Tensor,
    policy_mask: torch.Tensor,
    *,
    label_smoothing: float = 0.05,
    score_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute policy CE (ONLY on policy_mask=True) + score MSE (on ALL rows)."""
    score_loss = F.mse_loss(score.float(), score_targets)
    if bool(policy_mask.any().item()):
        p_logits = logits[policy_mask].float()
        p_legal = legal_mask[policy_mask]
        p_targets = target_indices[policy_mask]
        pb, pl, pr = p_logits.shape
        flat_logits = p_logits.reshape(pb, pl * pr)
        flat_legal = p_legal.reshape(pb, pl * pr)
        masked_logits = flat_logits.masked_fill(~flat_legal, -1e9)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        nll = -log_probs.gather(dim=-1, index=p_targets.unsqueeze(-1)).squeeze(-1)
        if label_smoothing > 0.0:
            legal_counts = flat_legal.sum(dim=-1).clamp(min=1).float()
            smooth_loss = -(log_probs * flat_legal.float()).sum(dim=-1) / legal_counts
            policy_loss = ((1.0 - label_smoothing) * nll + label_smoothing * smooth_loss).mean()
        else:
            policy_loss = nll.mean()
    else:
        policy_loss = logits.sum() * 0.0

    total_loss = policy_loss + score_weight * score_loss
    return total_loss, policy_loss, score_loss


def train_adapter_rlvr(
    *,
    config_path: Path,
    base_ckpt: Path,
    cartridge_name: str,
    init_adapter_path: Path,
    out_adapter_path: Path,
    work_dir: Path,
    iterations: int = 8,
    problems_per_iter: int = 40,
    simulations: int = 512,
    mcts_batch_size: int = 16,
    prior_temp: float = 1.6,
    min_prior_prob: float = 0.03,
    c_puct: float = 2.6,
    dirichlet_alpha: float = 0.3,
    dirichlet_epsilon: float = 0.35,
    rollout_depth: int = 8,
    rollout_temp: float = 1.1,
    train_epochs_per_iter: int = 3,
    batch_size: int = 32,
    lr: float = 3e-4,
    label_smoothing: float = 0.05,
    novel_weight: float = 3.0,
    neg_ratio: float = 0.25,
    discovery_tasks: Sequence[str] = (),
    teacher_warmup_problems: int = 20,
    value_discount: float = 0.92,
    device_str: str = "auto",
    amp_dtype_str: str = "auto",
    resume: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    work_dir.mkdir(parents=True, exist_ok=True)
    cartridge = load_cartridge(cartridge_name)
    model_cfg = ModelConfig.from_yaml(config_path)
    device = resolve_device(device_str)
    amp_dtype = resolve_amp_dtype(amp_dtype_str, device)
    use_amp = amp_dtype is not None and device.type == "cuda"

    # 1. Load & STRICTLY FREEZE backbone
    model = QuintessaSystemOne(model_cfg).to(device)
    load_checkpoint(base_ckpt, model, optimizer=None, map_location=device)
    for p in model.backbone.parameters():
        p.requires_grad = False
    for p in model.choice_head.parameters():
        p.requires_grad = False
    for p in model.score_head.parameters():
        p.requires_grad = False

    adapter, _meta = load_adapter(init_adapter_path, device=device)
    for p in adapter.parameters():
        p.requires_grad = True
    attach_adapter(model, adapter)

    backbone_checksum_init = _sample_backbone_checksum(model)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=0.01)

    discovery_list = [t.strip() for t in discovery_tasks if t.strip()]
    discovery_set = set(discovery_list)

    pos_buffer: list[RLVRStepRecord] = []
    neg_buffer: list[RLVRStepRecord] = []
    seen_keys: set[str] = set()

    def _add_record(rec: RLVRStepRecord) -> bool:
        if rec.dedup_key and rec.dedup_key in seen_keys:
            return False
        if rec.dedup_key:
            seen_keys.add(rec.dedup_key)
        if rec.policy_enabled:
            pos_buffer.append(rec)
        else:
            neg_buffer.append(rec)
        return True

    latest_path = work_dir / "latest.pt"
    best_path = work_dir / "best.pt"
    replay_path = work_dir / "replay_buffer.jsonl"

    start_iter = 1
    best_score_tuple = (-1.0, -1.0)
    history: list[dict[str, Any]] = []

    if resume and latest_path.is_file():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        adapter.load_state_dict(ckpt["adapter_state_dict"], strict=True)
        if ckpt.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_iter = int(ckpt["iteration"]) + 1
        prev_m = ckpt.get("metrics") or {}
        best_score_tuple = (
            float(prev_m.get("best_discovery_rate", -1.0)),
            float(prev_m.get("best_seen_rate", -1.0)),
        )
        for rec in load_replay_jsonl(replay_path):
            _add_record(rec)
        print(
            f"Resumed RLVR from {latest_path} (iter={start_iter - 1}, "
            f"pos={len(pos_buffer)}, neg={len(neg_buffer)})"
        )
    elif teacher_warmup_problems > 0:
        # Anti-forgetting teacher subset ONLY on non-discovery tasks
        for _ in range(teacher_warmup_problems):
            spec = _sample_seen_spec(cartridge, rng, exclude_tasks=discovery_set)
            ref_actions = getattr(spec, "reference_actions", ())
            if not ref_actions:
                continue
            for rec in _trajectory_to_steps(
                cartridge,
                spec,
                ref_actions,
                source="teacher",
                max_seq_len=model_cfg.max_seq_len,
                value_discount=value_discount,
            ):
                _add_record(rec)

    base_search_cfg = SearchConfig.from_yaml(config_path)
    cart_max_steps = int(getattr(cartridge, "max_steps", 0) or 0)
    effective_max_steps = max(base_search_cfg.max_steps, cart_max_steps)
    search_cfg = replace(
        base_search_cfg,
        num_simulations=simulations,
        c_puct=c_puct,
        max_steps=effective_max_steps,
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_epsilon=dirichlet_epsilon,
        value_discount=value_discount,
    )

    def _batch_predict(states: list[Any]):
        return model.predict_states_batch(states, amp_dtype=amp_dtype)

    t_all = time.perf_counter()

    for it in range(start_iter, iterations + 1):
        t_it = time.perf_counter()
        model.eval()
        adapter.eval()

        # Build iteration problem mix (zero teacher ASTs for discovery_tasks)
        specs: list[tuple[Any, bool]] = []
        n_disc = int(problems_per_iter * 0.6) if discovery_list else 0
        n_seen = max(0, problems_per_iter - n_disc)
        for i in range(n_disc):
            tname = discovery_list[i % len(discovery_list)]
            specs.append((_sample_discovery_spec(cartridge, tname, rng), True))
        for _ in range(n_seen):
            specs.append((_sample_seen_spec(cartridge, rng, exclude_tasks=discovery_set), False))
        rng.shuffle(specs)

        searcher = MCTS(
            evaluator=model.predict_state,
            config=search_cfg,
            seed=seed + it * 101,
            prior_temp=prior_temp,
            dirichlet_alpha=dirichlet_alpha,
            dirichlet_eps=dirichlet_epsilon,
            min_prior_prob=min_prior_prob,
            rollout_depth=rollout_depth,
            rollout_temp=rollout_temp,
        )

        disc_solved = disc_total = 0
        seen_solved = seen_total = 0
        new_wins = new_negs = 0

        for start in range(0, len(specs), max(1, mcts_batch_size)):
            chunk = specs[start : start + max(1, mcts_batch_size)]
            roots = []
            for sp_obj, _is_disc in chunk:
                r_state = cartridge.initial_state(sp_obj)
                if hasattr(r_state, "max_steps") and getattr(r_state, "max_steps") != effective_max_steps:
                    r_state = replace(r_state, max_steps=effective_max_steps)
                roots.append(r_state)

            results = searcher.search_batch(
                roots,
                num_simulations=simulations,
                batch_predict_fn=_batch_predict,
                add_dirichlet_noise=True,
            )

            for (sp_obj, is_disc), root_state, res in zip(chunk, roots, results):
                tname = str(getattr(sp_obj, "task_name", ""))
                if is_disc:
                    disc_total += 1
                else:
                    seen_total += 1

                if res.solved and res.final_state is not None:
                    v = cartridge.verify(res.final_state, sp_obj)
                    if v.solved:
                        if is_disc:
                            disc_solved += 1
                        else:
                            seen_solved += 1
                        src = "mcts_novel" if is_disc else "mcts"
                        hist = getattr(res.final_state, "history", ())
                        added_any = False
                        for rec in _trajectory_to_steps(
                            cartridge,
                            sp_obj,
                            hist,
                            source=src,
                            max_seq_len=model_cfg.max_seq_len,
                            value_discount=value_discount,
                        ):
                            if _add_record(rec):
                                added_any = True
                        if added_any:
                            new_wins += 1
                        continue

                # Failed/partial state -> value-only calibration record
                neg_state = res.final_state if res.final_state is not None else root_state
                nrec = _partial_state_to_value_record(
                    cartridge,
                    neg_state,
                    sp_obj,
                    max_seq_len=model_cfg.max_seq_len,
                    task_name=tname,
                )
                if nrec is not None and _add_record(nrec):
                    new_negs += 1

        # Build prioritized replay training list
        train_pool: list[RLVRStepRecord] = []
        novel_reps = max(1, int(round(novel_weight)))
        for rec in pos_buffer:
            if rec.source == "mcts_novel":
                train_pool.extend([rec] * novel_reps)
            else:
                train_pool.append(rec)
        if neg_buffer and neg_ratio > 0.0:
            max_negs = max(1, int(len(train_pool) * neg_ratio))
            if len(neg_buffer) <= max_negs:
                train_pool.extend(neg_buffer)
            else:
                train_pool.extend(rng.sample(neg_buffer, max_negs))

        # Train adapter weights ONLY
        avg_policy = avg_score = avg_total = 0.0
        n_batches = 0
        if train_pool:
            model.train()
            # Keep backbone layers strictly in eval mode / frozen
            model.backbone.eval()
            adapter.train()
            for _ep in range(train_epochs_per_iter):
                rng.shuffle(train_pool)
                for b_start in range(0, len(train_pool), max(1, batch_size)):
                    batch = train_pool[b_start : b_start + max(1, batch_size)]
                    (
                        tids,
                        deps,
                        parents,
                        attn_mask,
                        legal_mask,
                        target_idx,
                        score_tgts,
                        p_mask,
                    ) = _collate_rlvr_batch(batch, cartridge.manifest.num_rules, device)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        out = model(
                            token_ids=tids,
                            depths=deps,
                            parent_indices=parents,
                            attention_mask=attn_mask,
                            legal_mask=legal_mask,
                        )
                        loss, p_loss, s_loss = _compute_masked_policy_and_score_loss(
                            out.choice_logits,
                            out.score,
                            legal_mask,
                            target_idx,
                            score_tgts,
                            p_mask,
                            label_smoothing=label_smoothing,
                        )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                    optimizer.step()
                    avg_total += float(loss.item())
                    avg_policy += float(p_loss.item())
                    avg_score += float(s_loss.item())
                    n_batches += 1

        # Assert zero backbone drift
        cur_checksum = _sample_backbone_checksum(model)
        if cur_checksum != backbone_checksum_init:
            raise RuntimeError("Backbone weight drift detected during RLVR training!")

        disc_rate = disc_solved / disc_total if disc_total > 0 else 0.0
        seen_rate = seen_solved / seen_total if seen_total > 0 else 0.0
        cand_tuple = (disc_rate, seen_rate)
        is_best = cand_tuple >= best_score_tuple
        if is_best:
            best_score_tuple = cand_tuple

        it_metrics = {
            "iteration": it,
            "disc_solved": disc_solved,
            "disc_total": disc_total,
            "disc_rate": round(disc_rate, 4),
            "seen_solved": seen_solved,
            "seen_total": seen_total,
            "seen_rate": round(seen_rate, 4),
            "new_wins": new_wins,
            "new_negs": new_negs,
            "pos_buffer": len(pos_buffer),
            "neg_buffer": len(neg_buffer),
            "loss": round(avg_total / max(1, n_batches), 4),
            "policy_loss": round(avg_policy / max(1, n_batches), 4),
            "score_loss": round(avg_score / max(1, n_batches), 4),
            "best_discovery_rate": round(best_score_tuple[0], 4),
            "best_seen_rate": round(best_score_tuple[1], 4),
            "elapsed_s": round(time.perf_counter() - t_it, 2),
        }
        history.append(it_metrics)
        print(
            f"iter={it}/{iterations} disc={disc_solved}/{disc_total} ({disc_rate:.1%}) "
            f"seen={seen_solved}/{seen_total} ({seen_rate:.1%}) "
            f"wins=+{new_wins} negs=+{new_negs} buf=({len(pos_buffer)}p/{len(neg_buffer)}n) "
            f"loss={it_metrics['loss']:.4f} (p={it_metrics['policy_loss']:.4f} s={it_metrics['score_loss']:.4f}) "
            f"time={it_metrics['elapsed_s']:.1f}s"
        )

        # Atomic checkpointing
        save_replay_jsonl([*pos_buffer, *neg_buffer], replay_path)
        adapter_cpu_state = {k: v.detach().cpu() for k, v in adapter.state_dict().items()}
        _save_rlvr_ckpt_atomic(
            latest_path,
            adapter_cpu_state,
            optimizer.state_dict(),
            it,
            it_metrics,
            adapter.adapter_config(),
        )
        if is_best:
            _save_rlvr_ckpt_atomic(
                best_path,
                adapter_cpu_state,
                None,
                it,
                it_metrics,
                adapter.adapter_config(),
            )
            save_adapter(adapter, out_adapter_path, metadata={"rlvr": it_metrics})

    if not out_adapter_path.is_file():
        save_adapter(adapter, out_adapter_path, metadata={"rlvr": history[-1] if history else {}})

    return {
        "iterations_completed": iterations,
        "best_discovery_rate": best_score_tuple[0],
        "best_seen_rate": best_score_tuple[1],
        "pos_buffer": len(pos_buffer),
        "neg_buffer": len(neg_buffer),
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "history": history,
        "backbone_checksum": backbone_checksum_init,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cartridge-agnostic RLVR self-play adapter trainer.")
    p.add_argument("--config", type=Path, default=Path("configs/v5_multidomain.yaml"))
    p.add_argument("--base-ckpt", type=Path, default=Path("checkpoints/v5_core.pt"))
    p.add_argument("--cartridge", type=str, required=True)
    p.add_argument("--init-adapter", type=Path, required=True)
    p.add_argument("--out-adapter", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--iterations", type=int, default=8)
    p.add_argument("--problems-per-iter", type=int, default=40)
    p.add_argument("--simulations", type=int, default=512)
    p.add_argument("--mcts-batch-size", type=int, default=16)
    p.add_argument("--prior-temp", type=float, default=1.6)
    p.add_argument("--min-prior-prob", type=float, default=0.03)
    p.add_argument("--c-puct", type=float, default=2.6)
    p.add_argument("--dirichlet-alpha", type=float, default=0.3)
    p.add_argument("--dirichlet-epsilon", type=float, default=0.35)
    p.add_argument("--rollout-depth", type=int, default=8)
    p.add_argument("--rollout-temp", type=float, default=1.1)
    p.add_argument("--train-epochs-per-iter", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--novel-weight", type=float, default=3.0)
    p.add_argument("--neg-ratio", type=float, default=0.25)
    p.add_argument("--discovery-tasks", type=str, default="")
    p.add_argument("--teacher-warmup-problems", type=int, default=20)
    p.add_argument("--value-discount", type=float, default=0.92)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--amp-dtype", choices=("auto", "bf16", "fp16", "none"), default="bf16")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    discovery = [t.strip() for t in args.discovery_tasks.split(",") if t.strip()]
    res = train_adapter_rlvr(
        config_path=args.config,
        base_ckpt=args.base_ckpt,
        cartridge_name=args.cartridge,
        init_adapter_path=args.init_adapter,
        out_adapter_path=args.out_adapter,
        work_dir=args.work_dir,
        iterations=args.iterations,
        problems_per_iter=args.problems_per_iter,
        simulations=args.simulations,
        mcts_batch_size=args.mcts_batch_size,
        prior_temp=args.prior_temp,
        min_prior_prob=args.min_prior_prob,
        c_puct=args.c_puct,
        dirichlet_alpha=args.dirichlet_alpha,
        dirichlet_epsilon=args.dirichlet_epsilon,
        rollout_depth=args.rollout_depth,
        rollout_temp=args.rollout_temp,
        train_epochs_per_iter=args.train_epochs_per_iter,
        batch_size=args.batch_size,
        lr=args.lr,
        label_smoothing=args.label_smoothing,
        novel_weight=args.novel_weight,
        neg_ratio=args.neg_ratio,
        discovery_tasks=discovery,
        teacher_warmup_problems=args.teacher_warmup_problems,
        value_discount=args.value_discount,
        device_str=args.device,
        amp_dtype_str=args.amp_dtype,
        resume=args.resume,
        seed=args.seed,
    )
    print(
        f"RLVR complete in {res['elapsed_s']}s | best_disc={res['best_discovery_rate']:.1%} "
        f"| best_seen={res['best_seen_rate']:.1%} | buf=({res['pos_buffer']}p/{res['neg_buffer']}n)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
