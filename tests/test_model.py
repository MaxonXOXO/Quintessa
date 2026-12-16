"""Unit tests for configs/v1_integration.yaml, model/transformer.py, and model/heads.py."""

from __future__ import annotations

from pathlib import Path

import pytest
import sympy as sp
import torch
import yaml

from env.rules import RuleID, get_legal_actions
from env.state import IntegralState
from env.tokenizer import DEFAULT_VOCAB, encode_expr
from model.heads import QuintessaSystemOne, SystemOneOutput, masked_choice_probs
from model.transformer import ModelConfig

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "v1_integration.yaml"
V2_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "v2_integration.yaml"
X = sp.Symbol("x")


def _encode_batch(
    exprs: list[sp.Basic], pad_to: int | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    encoded = [encode_expr(e, add_cls=True) for e in exprs]
    max_len = max(len(t) for t in encoded) if pad_to is None else pad_to
    batch_size = len(encoded)

    token_ids = torch.full((batch_size, max_len), DEFAULT_VOCAB.pad_id, dtype=torch.long)
    depths = torch.zeros((batch_size, max_len), dtype=torch.long)
    parent_indices = torch.full((batch_size, max_len), -1, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)

    for b, tok in enumerate(encoded):
        n = len(tok)
        token_ids[b, :n] = torch.tensor(tok.token_ids, dtype=torch.long)
        depths[b, :n] = torch.tensor(tok.depths, dtype=torch.long)
        parent_indices[b, :n] = torch.tensor(tok.parent_indices, dtype=torch.long)
        attention_mask[b, :n] = True

    return token_ids, depths, parent_indices, attention_mask


def test_config_loading_and_parameter_count() -> None:
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    for section in ("model", "training", "search", "curriculum"):
        assert section in raw

    cfg = ModelConfig.from_yaml(CONFIG_PATH)
    assert cfg.vocab_size == 39
    assert cfg.num_rules == 18
    assert cfg.d_model == 256
    assert cfg.n_heads == 8
    assert cfg.n_layers == 6
    assert cfg.d_ff == 1024
    assert cfg.max_seq_len == 128
    assert cfg.max_depth == 32
    assert cfg.dropout == pytest.approx(0.1)

    model = QuintessaSystemOne(cfg)
    n_params = model.count_parameters()
    assert 4_000_000 <= n_params <= 6_000_000

    v2_cfg = ModelConfig.from_yaml(V2_CONFIG_PATH)
    assert v2_cfg.vocab_size == 43
    assert v2_cfg.num_rules == 22
    assert v2_cfg.max_seq_len == 160
    v2_model = QuintessaSystemOne(v2_cfg)
    assert 4_000_000 <= v2_model.count_parameters() <= 6_000_000


def test_forward_shapes_bounds_and_padding_invariance() -> None:
    torch.manual_seed(42)
    cfg = ModelConfig.from_yaml(CONFIG_PATH)
    model = QuintessaSystemOne(cfg)
    model.eval()

    exprs = [
        sp.Integral(X**2 + sp.sin(2 * X), X),
        sp.Integral(sp.exp(X) * sp.cos(X), X),
    ]
    token_ids, depths, parent_indices, attention_mask = _encode_batch(exprs)
    batch_size, seq_len = token_ids.shape

    with torch.no_grad():
        out = model(token_ids, depths, parent_indices, attention_mask)

    assert isinstance(out, SystemOneOutput)
    assert out.choice_logits.shape == (batch_size, seq_len, cfg.num_rules)
    assert out.choice_probs.shape == (batch_size, seq_len * cfg.num_rules)
    assert out.score.shape == (batch_size,)

    assert not torch.isnan(out.choice_logits).any()
    assert not torch.isnan(out.choice_probs).any()
    assert not torch.isnan(out.score).any()
    assert ((out.score >= 0.0) & (out.score <= 1.0)).all()

    # Mutate <PAD> positions in the shorter row and append extra <PAD> columns
    extra_pad = 4
    tok2 = torch.full((batch_size, seq_len + extra_pad), 17, dtype=torch.long)
    dep2 = torch.full((batch_size, seq_len + extra_pad), 99, dtype=torch.long)
    par2 = torch.full((batch_size, seq_len + extra_pad), 7, dtype=torch.long)
    mask2 = torch.zeros((batch_size, seq_len + extra_pad), dtype=torch.bool)

    tok2[:, :seq_len] = torch.where(attention_mask, token_ids, tok2[:, :seq_len])
    dep2[:, :seq_len] = torch.where(attention_mask, depths, dep2[:, :seq_len])
    par2[:, :seq_len] = torch.where(attention_mask, parent_indices, par2[:, :seq_len])
    mask2[:, :seq_len] = attention_mask

    with torch.no_grad():
        out2 = model(tok2, dep2, par2, mask2)

    assert torch.allclose(out2.score, out.score, atol=1e-6)
    for b in range(batch_size):
        valid_len = int(attention_mask[b].sum().item())
        assert torch.allclose(
            out2.choice_logits[b, :valid_len],
            out.choice_logits[b, :valid_len],
            atol=1e-5,
        )


def test_masked_choice_probs_zeroes_illegal_and_handles_empty_rows() -> None:
    logits = torch.tensor(
        [
            [[100.0, 1.0, 2.0], [50.0, 3.0, 1.0]],
            [[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]],
        ]
    )
    legal_mask = torch.tensor(
        [
            [[False, True, True], [False, True, False]],
            [[False, False, False], [False, False, False]],
        ]
    )

    probs = masked_choice_probs(logits, legal_mask)
    assert probs.shape == (2, 6)
    assert not torch.isnan(probs).any()

    # Row 0: illegal slots (even with logit=100) have exact 0.0 probability; legal slots sum to 1
    flat_mask_0 = legal_mask[0].reshape(-1)
    assert torch.all(probs[0, ~flat_mask_0] == 0.0)
    assert probs[0].sum().item() == pytest.approx(1.0, abs=1e-6)

    # Row 1: zero legal moves -> all zeros, no NaNs
    assert torch.all(probs[1] == 0.0)


def test_predict_state_integration_with_env() -> None:
    torch.manual_seed(7)
    cfg = ModelConfig.from_yaml(CONFIG_PATH)
    model = QuintessaSystemOne(cfg)
    model.train()

    state = IntegralState.from_integrand(X * sp.exp(X) + sp.sin(2 * X), var=X)
    legal_actions = get_legal_actions(state)
    assert len(legal_actions) > 0

    action_probs, score = model.predict_state(state)
    assert model.training is True  # predict_state must preserve training mode
    assert 0.0 <= score <= 1.0
    assert set(action_probs.keys()) == set(legal_actions)
    assert all(p >= 0.0 for p in action_probs.values())
    assert sum(action_probs.values()) == pytest.approx(1.0, abs=1e-6)

    # Terminal state with empty legal actions
    solved_state = state.next_state(X, action=((), RuleID.INTEGRATE_CONST), is_solved=True)
    empty_probs, solved_score = model.predict_state(solved_state, legal_actions=[])
    assert empty_probs == {}
    assert 0.0 <= solved_score <= 1.0


def test_backward_pass_gradients_flow_to_all_parameters() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig.from_yaml(CONFIG_PATH)
    model = QuintessaSystemOne(cfg)
    model.train()

    exprs = [
        sp.Integral((X + 1) ** 2 + sp.sin(2 * X), X),
        sp.Integral(sp.exp(X) * sp.cos(X), X),
    ]
    token_ids, depths, parent_indices, attention_mask = _encode_batch(exprs)
    batch_size, seq_len = token_ids.shape
    legal_mask = attention_mask.unsqueeze(-1).expand(-1, -1, cfg.num_rules)

    out = model(token_ids, depths, parent_indices, attention_mask, legal_mask=legal_mask)

    target_actions = torch.zeros(batch_size, dtype=torch.long)
    policy_loss = torch.nn.functional.nll_loss(
        torch.log(out.choice_probs.clamp(min=1e-12)), target_actions
    )
    value_loss = torch.nn.functional.mse_loss(
        out.score, torch.tensor([1.0, 0.5], dtype=out.score.dtype)
    )
    loss = policy_loss + value_loss
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"


def test_float16_masked_choice_probs_and_forward_autocast() -> None:
    logits_fp16 = torch.tensor(
        [
            [[12.0, 1.0, 2.0], [5.0, 3.0, 1.0]],
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        ],
        dtype=torch.float16,
    )
    legal_mask = torch.tensor(
        [
            [[False, True, True], [False, True, False]],
            [[False, False, False], [False, False, False]],
        ]
    )

    probs = masked_choice_probs(logits_fp16, legal_mask)
    assert probs.dtype == torch.float32
    assert torch.isfinite(probs).all()
    assert torch.all(probs[0, ~legal_mask[0].reshape(-1)] == 0.0)
    assert probs[0].sum().item() == pytest.approx(1.0, abs=1e-5)
    assert torch.all(probs[1] == 0.0)

    cfg = ModelConfig(
        vocab_size=39,
        num_rules=18,
        d_model=32,
        n_heads=2,
        n_layers=1,
        d_ff=64,
        max_seq_len=64,
        max_depth=16,
        dropout=0.0,
    )
    model = QuintessaSystemOne(cfg)
    model.eval()

    exprs = [sp.Integral(X**2 + sp.sin(X), X)]
    token_ids, depths, parent_indices, attention_mask = _encode_batch(exprs)
    seq_len = token_ids.shape[1]
    batch_legal_mask = torch.zeros((1, seq_len, cfg.num_rules), dtype=torch.bool)
    batch_legal_mask[0, 1, 0] = True
    batch_legal_mask[0, 1, 1] = True

    with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=torch.float16):
        out = model(
            token_ids,
            depths,
            parent_indices,
            attention_mask,
            legal_mask=batch_legal_mask,
        )

    assert out.choice_probs.dtype == torch.float32
    assert torch.isfinite(out.choice_logits).all()
    assert torch.isfinite(out.choice_probs).all()
    assert torch.isfinite(out.score).all()
    assert out.choice_probs.sum().item() == pytest.approx(1.0, abs=1e-5)
    assert torch.all(out.choice_probs[0, ~batch_legal_mask[0].reshape(-1)] == 0.0)
