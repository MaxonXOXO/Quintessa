"""Typed Choice and Score heads and combined QuintessaSystemOne model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from env.rules import RuleID, get_legal_actions
from env.state import IntegralState
from env.tokenizer import encode_expr
from env_code.tokenizer import encode_synthesis_state_with_paths
from model.transformer import ModelConfig, TreeAwarePrefixTransformer


class ChoiceHead(nn.Module):
    """2-layer GELU MLP scoring discrete rewrite rules at every AST token position."""

    def __init__(self, d_model: int, num_rules: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_rules),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project (B, L, d_model) -> (B, L, num_rules)."""
        return self.net(hidden_states)


def masked_choice_probs(
    logits: torch.Tensor,
    legal_mask: torch.Tensor,
) -> torch.Tensor:
    """Mask illegal (node, rule) entries in float32 and return flattened probs (B, L * R)."""
    if logits.ndim != 3:
        raise ValueError(f"Expected 3D logits (B, L, R), got shape {tuple(logits.shape)}")

    batch_size, seq_len, num_rules = logits.shape
    flat_logits = logits.float().reshape(batch_size, seq_len * num_rules)
    flat_mask = legal_mask.to(dtype=torch.bool, device=logits.device).reshape(
        batch_size, seq_len * num_rules
    )

    masked_logits = flat_logits.masked_fill(~flat_mask, -1e9)
    probs = F.softmax(masked_logits, dim=-1)
    probs = probs * flat_mask.to(dtype=probs.dtype)

    has_legal = flat_mask.any(dim=-1, keepdim=True)
    return torch.where(has_legal, probs, torch.zeros_like(probs))


class ScoreHead(nn.Module):
    """2-layer GELU MLP predicting calibrated [0, 1] solvability scores from <CLS>."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, cls_repr: torch.Tensor) -> torch.Tensor:
        """Project (B, d_model) -> (B,) in [0, 1]."""
        return torch.sigmoid(self.net(cls_repr).squeeze(-1))


@dataclass
class SystemOneOutput:
    """Structured output of QuintessaSystemOne forward pass."""

    choice_logits: torch.Tensor
    choice_probs: torch.Tensor
    score: torch.Tensor


class QuintessaSystemOne(nn.Module):
    """Combined System 1 model: TreeAwarePrefixTransformer + ChoiceHead + ScoreHead."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.backbone = TreeAwarePrefixTransformer(config)
        self.choice_head = ChoiceHead(config.d_model, config.num_rules)
        self.score_head = ScoreHead(config.d_model)

    def forward(
        self,
        token_ids: torch.Tensor,
        depths: torch.Tensor,
        parent_indices: torch.Tensor,
        attention_mask: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
    ) -> SystemOneOutput:
        """Compute policy logits/probs and value score for a batch of ASTs."""
        hidden_states, cls_repr = self.backbone(
            token_ids=token_ids,
            depths=depths,
            parent_indices=parent_indices,
            attention_mask=attention_mask,
        )
        choice_logits = self.choice_head(hidden_states)
        score = self.score_head(cls_repr)

        mask_bool = attention_mask.to(dtype=torch.bool, device=choice_logits.device)
        if legal_mask is None:
            effective_mask = mask_bool.unsqueeze(-1).expand(
                -1, -1, self.config.num_rules
            )
        else:
            effective_mask = legal_mask.to(
                dtype=torch.bool, device=choice_logits.device
            ) & mask_bool.unsqueeze(-1)

        choice_probs = masked_choice_probs(choice_logits, effective_mask)
        return SystemOneOutput(
            choice_logits=choice_logits,
            choice_probs=choice_probs,
            score=score,
        )

    def _encode_state_for_inference(
        self,
        state: Any,
        legal_actions: list[Any] | None = None,
    ) -> tuple[Any, Any, Any, dict[tuple[int, ...], int], list[tuple[tuple[int, ...], Any]]]:
        if isinstance(state, IntegralState):
            actions = get_legal_actions(state) if legal_actions is None else legal_actions
            tok = encode_expr(state.expr, add_cls=True)
            seq_len = len(tok)
            if seq_len > self.config.max_seq_len:
                raise ValueError(
                    f"Encoded state length {seq_len} exceeds max_seq_len {self.config.max_seq_len}"
                )
            path_to_pos: dict[tuple[int, ...], int] = {}
            for pos, ref in enumerate(tok.node_refs):
                if ref is not None:
                    path_to_pos[ref.ast_path] = pos
            filtered_actions = [
                (ast_path, RuleID(int(rule_id)))
                for ast_path, rule_id in actions
                if 0 <= int(rule_id) < self.config.num_rules
            ]
            return (
                tok.token_ids,
                tok.depths,
                tok.parent_indices,
                path_to_pos,
                filtered_actions,
            )

        actions = state.get_legal_actions() if legal_actions is None else legal_actions
        if hasattr(state, "to_tensors_with_paths") and not hasattr(state, "tree"):
            token_ids, depths, parent_indices, path_to_pos = state.to_tensors_with_paths(
                max_seq_len=self.config.max_seq_len
            )
            seq_len = len(token_ids)
            if seq_len > self.config.max_seq_len:
                raise ValueError(
                    f"Encoded state length {seq_len} exceeds max_seq_len {self.config.max_seq_len}"
                )
            filtered_actions = [
                (ast_path, rule_id)
                for ast_path, rule_id in actions
                if 0 <= int(rule_id) < self.config.num_rules
            ]
            return token_ids, depths, parent_indices, path_to_pos, filtered_actions

        token_ids, depths, parent_indices = state.to_tensors(
            max_seq_len=self.config.max_seq_len
        )
        seq_len = len(token_ids)
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Encoded state length {seq_len} exceeds max_seq_len {self.config.max_seq_len}"
            )
        _, _, _, path_to_pos = encode_synthesis_state_with_paths(
            io_examples=state.io_examples,
            partial_ast=state.tree,
        )
        filtered_actions = [
            (ast_path, rule_id)
            for ast_path, rule_id in actions
            if 0 <= int(rule_id) < self.config.num_rules
        ]
        return token_ids, depths, parent_indices, path_to_pos, filtered_actions

    def predict_state(
        self,
        state: Any,
        legal_actions: list[Any] | None = None,
    ) -> tuple[dict[tuple[tuple[int, ...], Any], float], float]:
        """Evaluate a single IntegralState or CodeSynthesisState and return (action_probs, score)."""
        if not isinstance(state, IntegralState):
            if legal_actions is None:
                return self.predict_states_batch([state])[0]
            # Respect explicit legal_actions override for single-state evaluation
            encoded = [self._encode_state_for_inference(state, legal_actions=legal_actions)]
            return self._run_batched_inference(encoded, amp_dtype=None)[0]

        actions = get_legal_actions(state) if legal_actions is None else legal_actions
        tok = encode_expr(state.expr, add_cls=True)
        seq_len = len(tok)
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Encoded state length {seq_len} exceeds max_seq_len {self.config.max_seq_len}"
            )

        path_to_pos: dict[tuple[int, ...], int] = {}
        for pos, ref in enumerate(tok.node_refs):
            if ref is not None:
                path_to_pos[ref.ast_path] = pos

        device = next(self.parameters()).device
        token_ids = torch.tensor(tok.token_ids, dtype=torch.long, device=device).unsqueeze(0)
        depths = torch.tensor(tok.depths, dtype=torch.long, device=device).unsqueeze(0)
        parent_indices = torch.tensor(
            tok.parent_indices, dtype=torch.long, device=device
        ).unsqueeze(0)
        attention_mask = torch.ones((1, seq_len), dtype=torch.bool, device=device)

        filtered_actions = [
            (ast_path, RuleID(int(rule_id)))
            for ast_path, rule_id in actions
            if 0 <= int(rule_id) < self.config.num_rules
        ]

        legal_mask = torch.zeros(
            (1, seq_len, self.config.num_rules), dtype=torch.bool, device=device
        )
        for ast_path, rid in filtered_actions:
            pos = path_to_pos.get(ast_path)
            if pos is not None:
                legal_mask[0, pos, int(rid)] = True

        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                out = self.forward(
                    token_ids=token_ids,
                    depths=depths,
                    parent_indices=parent_indices,
                    attention_mask=attention_mask,
                    legal_mask=legal_mask,
                )
        finally:
            self.train(was_training)

        score_val = float(out.score[0].item())
        if not filtered_actions:
            return {}, score_val

        probs_2d = out.choice_probs[0].view(seq_len, self.config.num_rules).detach().cpu()
        action_probs: dict[tuple[tuple[int, ...], Any], float] = {}
        for ast_path, rid in filtered_actions:
            pos = path_to_pos.get(ast_path)
            prob = float(probs_2d[pos, int(rid)].item()) if pos is not None else 0.0
            action_probs[(ast_path, rid)] = prob

        return action_probs, score_val

    def _run_batched_inference(
        self,
        encoded_items: list[
            tuple[Any, Any, Any, dict[tuple[int, ...], int], list[tuple[tuple[int, ...], Any]]]
        ],
        amp_dtype: torch.dtype | None = None,
    ) -> list[tuple[dict[tuple[tuple[int, ...], Any], float], float]]:
        batch_size = len(encoded_items)
        if batch_size == 0:
            return []

        max_len = max(len(item[0]) for item in encoded_items)
        device = next(self.parameters()).device

        token_ids = torch.zeros((batch_size, max_len), dtype=torch.long)
        depths = torch.zeros((batch_size, max_len), dtype=torch.long)
        parent_indices = torch.full((batch_size, max_len), -1, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
        legal_mask = torch.zeros(
            (batch_size, max_len, self.config.num_rules), dtype=torch.bool
        )

        for b, (tids, deps, parents, path_to_pos, filtered_actions) in enumerate(
            encoded_items
        ):
            seq_len = len(tids)
            token_ids[b, :seq_len] = torch.tensor(tids, dtype=torch.long)
            depths[b, :seq_len] = torch.tensor(deps, dtype=torch.long)
            parent_indices[b, :seq_len] = torch.tensor(parents, dtype=torch.long)
            attention_mask[b, :seq_len] = True
            for ast_path, rid in filtered_actions:
                pos = path_to_pos.get(ast_path)
                if pos is not None and pos < seq_len:
                    legal_mask[b, pos, int(rid)] = True

        token_ids = token_ids.to(device)
        depths = depths.to(device)
        parent_indices = parent_indices.to(device)
        attention_mask = attention_mask.to(device)
        legal_mask = legal_mask.to(device)

        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                if amp_dtype is not None and device.type == "cuda":
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        out = self.forward(
                            token_ids=token_ids,
                            depths=depths,
                            parent_indices=parent_indices,
                            attention_mask=attention_mask,
                            legal_mask=legal_mask,
                        )
                else:
                    out = self.forward(
                        token_ids=token_ids,
                        depths=depths,
                        parent_indices=parent_indices,
                        attention_mask=attention_mask,
                        legal_mask=legal_mask,
                    )
        finally:
            self.train(was_training)

        scores_cpu = out.score.float().detach().cpu()
        probs_cpu = (
            out.choice_probs.float()
            .view(batch_size, max_len, self.config.num_rules)
            .detach()
            .cpu()
        )

        results: list[tuple[dict[tuple[tuple[int, ...], Any], float], float]] = []
        for b, (_, _, _, path_to_pos, filtered_actions) in enumerate(encoded_items):
            score_val = float(scores_cpu[b].item())
            if not filtered_actions:
                results.append(({}, score_val))
                continue
            action_probs: dict[tuple[tuple[int, ...], Any], float] = {}
            for ast_path, rid in filtered_actions:
                pos = path_to_pos.get(ast_path)
                prob = (
                    float(probs_cpu[b, pos, int(rid)].item())
                    if pos is not None and pos < max_len
                    else 0.0
                )
                action_probs[(ast_path, rid)] = prob
            results.append((action_probs, score_val))

        return results

    def predict_states_batch(
        self,
        states: list[Any],
        amp_dtype: torch.dtype | None = None,
    ) -> list[tuple[dict[tuple[tuple[int, ...], Any], float], float]]:
        """Batch-evaluate IntegralState or CodeSynthesisState objects in one forward pass."""
        if not states:
            return []
        encoded_items = [self._encode_state_for_inference(st) for st in states]
        return self._run_batched_inference(encoded_items, amp_dtype=amp_dtype)

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
