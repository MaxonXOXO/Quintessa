"""CPU unit & smoke tests for Quintessa v3 Step 2 training, self-play, and eval."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import sympy as sp
import torch
import yaml

from data_code.generator import CodeProblemGenerator
from env.state import IntegralState
from env_code.rules import CodeRuleID
from env_code.state import CodeSynthesisState
from env_code.tokenizer import CODE_VOCAB
from model.heads import QuintessaSystemOne, SystemOneOutput
from model.transformer import ModelConfig
from scripts.eval_code_bench import main as eval_code_main
from scripts.generate_code_data import main as generate_code_main
from scripts.train_code_selfplay import (
    build_prioritized_sample_weights,
    main as selfplay_code_main,
)
from scripts.train_code_supervised import main as supervised_code_main
from training.code_dataset import (
    CodeStepDataset,
    CodeTrajectoryRecord,
    collate_code_batch,
    compute_code_loss,
    load_code_trajectories,
    save_code_trajectories,
)


def _write_tiny_v3_config(tmp_path: Path) -> Path:
    cfg_data = {
        "model": {
            "vocab_size": len(CODE_VOCAB),
            "num_rules": len(CodeRuleID),
            "d_model": 32,
            "n_heads": 2,
            "n_layers": 1,
            "d_ff": 64,
            "max_seq_len": 256,
            "max_depth": 16,
            "dropout": 0.0,
        },
        "training": {
            "batch_size": 4,
            "lr": 1.0e-3,
            "weight_decay": 1.0e-2,
            "score_loss_weight": 1.0,
            "value_discount": 0.92,
            "grad_clip": 1.0,
        },
        "search": {
            "num_simulations": 4,
            "c_puct": 1.5,
            "max_steps": 16,
        },
        "curriculum": {
            "tiers": [1, 2, 3],
        },
    }
    cfg_path = tmp_path / "v3_tiny.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
    return cfg_path


def test_predict_states_batch_parity_with_predict_state(tmp_path: Path) -> None:
    cfg_path = _write_tiny_v3_config(tmp_path)
    cfg = ModelConfig.from_yaml(cfg_path)
    torch.manual_seed(0)
    model = QuintessaSystemOne(cfg)
    model.eval()

    gen = CodeProblemGenerator(seed=7)
    p1 = gen.generate_problem(task_name="sum_list", num_examples=2)
    p2 = gen.generate_problem(task_name="filter_positive", num_examples=4)

    s1 = CodeSynthesisState.from_problem(p1)
    s2 = CodeSynthesisState.from_problem(p2).apply_action(p2.reference_actions[0])

    single_1 = model.predict_state(s1)
    single_2 = model.predict_state(s2)
    batched = model.predict_states_batch([s1, s2])

    assert len(batched) == 2
    for single, batch_out in ((single_1, batched[0]), (single_2, batched[1])):
        s_probs, s_score = single
        b_probs, b_score = batch_out
        assert b_score == pytest.approx(s_score, abs=1e-5)
        assert set(b_probs.keys()) == set(s_probs.keys())
        for act in s_probs:
            assert b_probs[act] == pytest.approx(s_probs[act], abs=1e-5)

    # Also verify IntegralState works in predict_states_batch
    x = sp.Symbol("x")
    int_st = IntegralState.from_integrand(x**2, var=x)
    int_single = model.predict_state(int_st)
    int_batch = model.predict_states_batch([int_st])[0]
    assert int_batch[1] == pytest.approx(int_single[1], abs=1e-5)
    assert model.predict_states_batch([]) == []


def test_code_step_dataset_negative_samples_and_loss(tmp_path: Path) -> None:
    cfg_path = _write_tiny_v3_config(tmp_path)
    cfg = ModelConfig.from_yaml(cfg_path)
    gen = CodeProblemGenerator(seed=19)
    prob = gen.generate_problem(task_name="sum_list", num_examples=3)

    pos_rec = CodeTrajectoryRecord(
        problem_id=prob.problem_id,
        tier=prob.tier,
        task_name=prob.task_name,
        io_examples=prob.io_examples,
        actions=[([int(i) for i in p], int(r)) for p, r in prob.reference_actions],
        solved=True,
        final_pass_ratio=1.0,
    )
    neg_rec = CodeTrajectoryRecord(
        problem_id="neg_001",
        tier=1,
        task_name="sum_list",
        io_examples=prob.io_examples,
        actions=[([0, 1, 0], int(CodeRuleID.STMT_ASSIGN_VAR1_ZERO))],
        solved=False,
        final_pass_ratio=0.5,
    )
    dead_end_rec = CodeTrajectoryRecord(
        problem_id="dead_001",
        tier=1,
        task_name="sum_list",
        io_examples=prob.io_examples,
        actions=[],
        solved=False,
        final_pass_ratio=0.0,
    )

    jsonl_path = tmp_path / "trajs.jsonl"
    save_code_trajectories(jsonl_path, [pos_rec, neg_rec, dead_end_rec])
    assert not jsonl_path.with_name(f"{jsonl_path.name}.tmp").exists()

    loaded = load_code_trajectories(jsonl_path)
    assert len(loaded) == 3

    ds = CodeStepDataset(
        loaded,
        max_seq_len=cfg.max_seq_len,
        num_rules=cfg.num_rules,
        value_discount=0.92,
    )
    assert len(ds) == len(prob.reference_actions) + 2

    neg_samples = [s for s in ds.samples if s["target_action_idx"] == -1]
    assert len(neg_samples) == 2
    assert neg_samples[0]["target_score"] == pytest.approx(0.25)
    assert neg_samples[1]["target_score"] == pytest.approx(0.0)

    # Purely negative batch must compute finite loss without NaNs
    model = QuintessaSystemOne(cfg)
    neg_batch = collate_code_batch(
        neg_samples, max_seq_len=cfg.max_seq_len, num_rules=cfg.num_rules
    )
    out = model(
        token_ids=neg_batch["token_ids"],
        depths=neg_batch["depths"],
        parent_indices=neg_batch["parent_indices"],
        attention_mask=neg_batch["attention_mask"],
        legal_mask=neg_batch["legal_mask"],
    )
    total_loss, choice_loss, score_loss, acc = compute_code_loss(
        out,
        target_action_idx=neg_batch["target_action_idx"],
        legal_mask=neg_batch["legal_mask"],
        target_score=neg_batch["target_score"],
        label_smoothing=0.05,
    )
    assert torch.isfinite(total_loss)
    assert float(choice_loss.item()) == pytest.approx(0.0)
    assert float(acc.item()) == pytest.approx(0.0)
    assert torch.isfinite(score_loss)

    # Positive samples with label_smoothing=0.05 produce finite loss distinct from 0.0
    pos_samples = [s for s in ds.samples if s["target_action_idx"] >= 0]
    pos_batch = collate_code_batch(
        pos_samples[:2], max_seq_len=cfg.max_seq_len, num_rules=cfg.num_rules
    )
    pos_out = model(
        token_ids=pos_batch["token_ids"],
        depths=pos_batch["depths"],
        parent_indices=pos_batch["parent_indices"],
        attention_mask=pos_batch["attention_mask"],
        legal_mask=pos_batch["legal_mask"],
    )
    _, c_no_smooth, _, _ = compute_code_loss(
        pos_out,
        target_action_idx=pos_batch["target_action_idx"],
        legal_mask=pos_batch["legal_mask"],
        target_score=pos_batch["target_score"],
        label_smoothing=0.0,
    )
    _, c_smooth, _, _ = compute_code_loss(
        pos_out,
        target_action_idx=pos_batch["target_action_idx"],
        legal_mask=pos_batch["legal_mask"],
        target_score=pos_batch["target_score"],
        label_smoothing=0.05,
    )
    assert torch.isfinite(c_smooth)
    assert float(c_smooth.item()) != pytest.approx(float(c_no_smooth.item()))


def test_generate_supervised_selfplay_and_eval_smoke(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = _write_tiny_v3_config(tmp_path)
    buf_path = tmp_path / "code_data.jsonl"

    # 1. generate_code_data with --exclude-tasks and --procedural-count
    generate_code_main(
        [
            "--out",
            str(buf_path),
            "--problems-per-tier",
            "2",
            "--seed",
            "42",
            "--exclude-tasks",
            "sum_of_squares,clamp_nonnegative,even_index_sum,max_element",
            "--procedural-count",
            "15",
            "--procedural-seed",
            "1337",
        ]
    )
    gen_out = capsys.readouterr().out
    assert "procedural=15" in gen_out
    records = load_code_trajectories(buf_path)
    assert len(records) == 21
    assert all(
        r.task_name not in ("sum_of_squares", "clamp_nonnegative", "even_index_sum", "max_element")
        for r in records
    )

    # 2. train_code_supervised (1 epoch + 1 resumed epoch)
    sup_ckpt_dir = tmp_path / "ckpt_sup"
    supervised_code_main(
        [
            "--config",
            str(cfg_path),
            "--ckpt-dir",
            str(sup_ckpt_dir),
            "--buffer-path",
            str(buf_path),
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--device",
            "cpu",
            "--amp-dtype",
            "none",
            "--label-smoothing",
            "0.05",
        ]
    )
    assert (sup_ckpt_dir / "latest.pt").is_file()
    assert (sup_ckpt_dir / "best.pt").is_file()

    supervised_code_main(
        [
            "--config",
            str(cfg_path),
            "--ckpt-dir",
            str(sup_ckpt_dir),
            "--buffer-path",
            str(buf_path),
            "--epochs",
            "2",
            "--batch-size",
            "8",
            "--device",
            "cpu",
            "--amp-dtype",
            "none",
            "--resume",
        ]
    )
    sup_out = capsys.readouterr().out
    assert "[Epoch 2/2]" in sup_out

    # 3. train_code_selfplay (1 iteration on CPU with exploration + buffer cap flags)
    sp_ckpt_dir = tmp_path / "ckpt_sp"
    sp_buf_dir = tmp_path / "buf_sp"
    selfplay_code_main(
        [
            "--config",
            str(cfg_path),
            "--ckpt-dir",
            str(sp_ckpt_dir),
            "--buffer-dir",
            str(sp_buf_dir),
            "--init-ckpt",
            str(sup_ckpt_dir / "best.pt"),
            "--init-buffer",
            str(buf_path),
            "--iterations",
            "1",
            "--problems-per-tier",
            "2",
            "--simulations",
            "4",
            "--mcts-batch-size",
            "2",
            "--train-epochs-per-iter",
            "1",
            "--batch-size",
            "8",
            "--device",
            "cpu",
            "--amp-dtype",
            "none",
            "--exclude-tasks",
            "max_element",
            "--prior-temp",
            "1.75",
            "--c-puct",
            "2.5",
            "--dirichlet-alpha",
            "0.3",
            "--dirichlet-eps",
            "0.25",
            "--min-prior-prob",
            "0.03",
            "--rollout-depth",
            "4",
            "--rollout-temp",
            "1.2",
            "--max-unsolved-per-iter",
            "2",
            "--novel-task-weight",
            "3",
        ]
    )
    sp_out = capsys.readouterr().out
    assert "solved_tasks=" in sp_out
    assert (sp_ckpt_dir / "latest.pt").is_file()
    assert (sp_buf_dir / "code_replay_buffer.jsonl").is_file()
    sp_records = load_code_trajectories(sp_buf_dir / "code_replay_buffer.jsonl")
    unsolved_added = [r for r in sp_records if not r.solved]
    assert len(unsolved_added) <= 2

    # 4. eval_code_bench with --prior-temp, --c-puct, --ood-tasks and --out-json
    report_path = tmp_path / "eval_report.json"
    eval_code_main(
        [
            "--config",
            str(cfg_path),
            "--ckpt",
            str(sp_ckpt_dir / "latest.pt"),
            "--eval-seed",
            "999999",
            "--problems-per-tier",
            "2",
            "--simulations",
            "4",
            "--mcts-batch-size",
            "2",
            "--device",
            "cpu",
            "--amp-dtype",
            "none",
            "--prior-temp",
            "2.0",
            "--c-puct",
            "2.5",
            "--min-prior-prob",
            "0.05",
            "--rollout-depth",
            "4",
            "--rollout-temp",
            "1.2",
            "--ood-tasks",
            "max_element",
            "--out-json",
            str(report_path),
        ]
    )
    eval_out = capsys.readouterr().out
    assert "Uniform MCTS" in eval_out
    assert "Quintessa v3" in eval_out
    assert "OOD Unseen" in eval_out
    assert "Per-Task Breakdown (Quintessa)" in eval_out
    assert report_path.is_file()
    report_data = json.loads(report_path.read_text(encoding="utf-8"))
    assert report_data["prior_temp"] == pytest.approx(2.0)
    assert report_data["c_puct"] == pytest.approx(2.5)
    assert report_data["min_prior_prob"] == pytest.approx(0.05)
    assert report_data["rollout_depth"] == 4
    assert report_data["rollout_temp"] == pytest.approx(1.2)
    assert "ood_unseen" in report_data["quintessa"]
    assert "by_task" in report_data["uniform"]
    assert "by_task" in report_data["quintessa"]
    assert "max_element" in report_data["quintessa"]["by_task"]
    assert report_data["quintessa"]["by_task"]["max_element"]["is_ood"] is True

    # 5. eval_code_bench with --skip-uniform
    skip_report_path = tmp_path / "eval_skip_uniform.json"
    eval_code_main(
        [
            "--config",
            str(cfg_path),
            "--ckpt",
            str(sp_ckpt_dir / "latest.pt"),
            "--eval-seed",
            "999999",
            "--problems-per-tier",
            "1",
            "--simulations",
            "2",
            "--mcts-batch-size",
            "2",
            "--device",
            "cpu",
            "--amp-dtype",
            "none",
            "--skip-uniform",
            "--out-json",
            str(skip_report_path),
        ]
    )
    skip_out = capsys.readouterr().out
    assert "[Eval:Quintessa v3]" in skip_out
    assert "Uniform MCTS" not in skip_out
    skip_data = json.loads(skip_report_path.read_text(encoding="utf-8"))
    assert skip_data["skip_uniform"] is True
    assert "uniform" not in skip_data
    assert "quintessa" in skip_data


def test_compute_code_loss_masked_label_smoothing_no_explosion() -> None:
    # Batch size 3, seq_len 4, num_rules 6 -> 24 total action slots with mixed legal counts
    # and padded/illegal slots.
    choice_logits = torch.tensor(
        [
            [
                [1.5, -0.5, 0.2, 2.0, -1.0, 0.0],
                [0.8, 0.3, -0.2, 0.1, 0.0, 0.0],
                [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],  # padded/illegal positions
                [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
            ],
            [
                [0.4, -0.3, 1.1, 0.0, 0.0, 0.0],
                [3.0, 3.0, 3.0, 3.0, 3.0, 3.0],
                [3.0, 3.0, 3.0, 3.0, 3.0, 3.0],
                [3.0, 3.0, 3.0, 3.0, 3.0, 3.0],
            ],
            [
                [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    score = torch.tensor([0.7, 0.4, 0.2], dtype=torch.float32, requires_grad=True)
    output = SystemOneOutput(
        choice_logits=choice_logits,
        choice_probs=torch.zeros((3, 24), dtype=torch.float32),
        score=score,
    )

    legal_mask = torch.zeros((3, 4, 6), dtype=torch.bool)
    # Row 0: 3 legal slots across nodes 0 and 1
    legal_mask[0, 0, 0] = True
    legal_mask[0, 0, 3] = True
    legal_mask[0, 1, 1] = True
    # Row 1: 1 legal slot
    legal_mask[1, 0, 2] = True
    # Row 2: negative sample (target_action_idx == -1) with 2 legal slots
    legal_mask[2, 0, 0] = True
    legal_mask[2, 0, 1] = True

    target_action_idx = torch.tensor([0, 2, -1], dtype=torch.long)
    target_score = torch.tensor([0.85, 0.5, 0.1], dtype=torch.float32)

    total_loss, choice_loss, score_loss, top1_acc = compute_code_loss(
        output=output,
        target_action_idx=target_action_idx,
        legal_mask=legal_mask,
        target_score=target_score,
        score_loss_weight=1.0,
        label_smoothing=0.05,
    )

    assert torch.isfinite(total_loss)
    assert torch.isfinite(choice_loss)
    assert torch.isfinite(score_loss)
    assert 0.0 <= float(choice_loss.item()) < 10.0
    assert float(top1_acc.item()) == pytest.approx(0.5)

    total_loss.backward()
    assert choice_logits.grad is not None
    assert score.grad is not None
    assert torch.isfinite(choice_logits.grad).all()
    assert torch.isfinite(score.grad).all()
    # Illegal/padded slots must receive zero gradient
    assert torch.all(choice_logits.grad[legal_mask == False] == 0.0)  # noqa: E712


def test_prioritized_novel_task_sampling_maintains_ratio() -> None:
    # Simulate 3600 base samples + 10 novel discovery samples
    sample_is_novel = [False] * 3600 + [True] * 10
    weights, eff_share = build_prioritized_sample_weights(
        sample_is_novel, novel_batch_ratio=0.25
    )
    assert eff_share == pytest.approx(0.25)

    novel_mass = sum(w for w, flag in zip(weights, sample_is_novel) if flag)
    total_mass = sum(weights)
    assert novel_mass / total_mass == pytest.approx(0.25)

    # Empirical draw check via WeightedRandomSampler
    torch.manual_seed(42)
    sampler = torch.utils.data.WeightedRandomSampler(
        weights=weights, num_samples=4000, replacement=True
    )
    drawn = list(sampler)
    empirical_ratio = sum(1 for idx in drawn if sample_is_novel[idx]) / len(drawn)
    assert 0.21 <= empirical_ratio <= 0.29
