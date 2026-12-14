"""Read-only neural network, AST, and MCTS telemetry inspector for Quintessa."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import sympy as sp
import torch

from env.canonicalizer import CANONICAL_VAR, canonicalize_expr
from env.rules import RuleID, get_legal_actions
from env.state import IntegralState
from env.tokenizer import DEFAULT_VOCAB, encode_expr
from interface.solver_api import QuintessaSolver, _normalize_integrand_str
from model.heads import masked_choice_probs


@dataclass(frozen=True)
class BrainInspection:
    """Structured snapshot of Quintessa System 1 + AST + System 2 MCTS telemetry."""

    ok: bool
    integrand: str
    integrand_latex: str
    canonical_expr: str
    canonical_latex: str
    variables: list[str]
    symbol_map: list[dict[str, str]]
    score_head: float
    seq_len: int
    max_seq_len: int
    ast_nodes: list[dict[str, Any]]
    top_actions: list[dict[str, Any]]
    rule_distribution: list[dict[str, Any]]
    mcts_summary: dict[str, Any]
    model_meta: dict[str, Any]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable dictionary representation."""
        return {
            "ok": self.ok,
            "integrand": self.integrand,
            "integrand_latex": self.integrand_latex,
            "canonical_expr": self.canonical_expr,
            "canonical_latex": self.canonical_latex,
            "variables": self.variables,
            "symbol_map": self.symbol_map,
            "score_head": self.score_head,
            "seq_len": self.seq_len,
            "max_seq_len": self.max_seq_len,
            "ast_nodes": self.ast_nodes,
            "top_actions": self.top_actions,
            "rule_distribution": self.rule_distribution,
            "mcts_summary": self.mcts_summary,
            "model_meta": self.model_meta,
            "error": self.error,
        }


def get_model_metadata(solver: QuintessaSolver) -> dict[str, Any]:
    """Extract architecture and search configuration metadata from QuintessaSolver."""
    cfg = solver.model_config
    scfg = solver.search_config
    return {
        "d_model": cfg.d_model,
        "n_heads": cfg.n_heads,
        "n_layers": cfg.n_layers,
        "d_ff": cfg.d_ff,
        "vocab_size": cfg.vocab_size,
        "num_rules": cfg.num_rules,
        "max_seq_len": cfg.max_seq_len,
        "max_depth": cfg.max_depth,
        "param_count": solver.model.count_parameters(),
        "device": str(solver.device),
        "num_simulations": scfg.num_simulations,
        "c_puct": scfg.c_puct,
        "max_steps": scfg.max_steps,
    }


def inspect_quintessa_brain(
    solver: QuintessaSolver,
    integrand_str: str,
    variables: list[str] | None = None,
) -> BrainInspection:
    """Inspect System 1 AST encodings, Choice/Score activations, and MCTS root stats."""
    var_names = ["x"] if not variables else [str(v).strip() for v in variables]
    meta = get_model_metadata(solver)

    def _fail(msg: str) -> BrainInspection:
        return BrainInspection(
            ok=False,
            integrand=str(integrand_str),
            integrand_latex=str(integrand_str),
            canonical_expr="",
            canonical_latex="",
            variables=var_names,
            symbol_map=[],
            score_head=0.0,
            seq_len=0,
            max_seq_len=solver.model_config.max_seq_len,
            ast_nodes=[],
            top_actions=[],
            rule_distribution=[],
            mcts_summary={},
            model_meta=meta,
            error=msg,
        )

    if not isinstance(integrand_str, str) or not integrand_str.strip():
        return _fail("Integrand must be a non-empty string")

    for name in var_names:
        if not name.isidentifier():
            return _fail(f"Invalid integration variable name: {name!r}")

    try:
        parsed = sp.sympify(_normalize_integrand_str(integrand_str))
    except Exception as exc:
        return _fail(f"Failed to parse integrand: {exc}")

    if not isinstance(parsed, sp.Basic):
        return _fail(f"Not a valid SymPy expression: {type(parsed).__name__}")

    inner_var = sp.Symbol(var_names[0])
    try:
        canon_expr, cmap = canonicalize_expr(parsed, inner_var)
    except Exception as exc:
        return _fail(f"Canonicalization error: {exc}")

    symbol_map = [
        {"original": str(orig), "canonical": str(canon)}
        for orig, canon in ((cmap.var, cmap.canonical_var),) + cmap.param_to_canonical
    ]

    state = IntegralState.from_integrand(
        canon_expr, var=CANONICAL_VAR, max_steps=solver.search_config.max_steps
    )
    tok = encode_expr(state.expr, add_cls=True)
    seq_len = len(tok)
    if seq_len > solver.model_config.max_seq_len:
        return _fail(
            f"Encoded AST length {seq_len} exceeds max_seq_len {solver.model_config.max_seq_len}"
        )

    legal_actions = get_legal_actions(state)
    filtered_actions = [
        (ast_path, RuleID(int(rid)))
        for ast_path, rid in legal_actions
        if 0 <= int(rid) < solver.model_config.num_rules
    ]

    path_to_pos: dict[tuple[int, ...], int] = {}
    for pos, ref in enumerate(tok.node_refs):
        if ref is not None:
            path_to_pos[ref.ast_path] = pos

    device = next(solver.model.parameters()).device
    token_ids = torch.tensor(tok.token_ids, dtype=torch.long, device=device).unsqueeze(0)
    depths = torch.tensor(tok.depths, dtype=torch.long, device=device).unsqueeze(0)
    parent_indices = torch.tensor(tok.parent_indices, dtype=torch.long, device=device).unsqueeze(0)
    attention_mask = torch.ones((1, seq_len), dtype=torch.bool, device=device)

    legal_mask = torch.zeros(
        (1, seq_len, solver.model_config.num_rules), dtype=torch.bool, device=device
    )
    for ast_path, rid in filtered_actions:
        pos = path_to_pos.get(ast_path)
        if pos is not None:
            legal_mask[0, pos, int(rid)] = True

    was_training = solver.model.training
    solver.model.eval()
    try:
        with torch.no_grad():
            hidden_states, cls_repr = solver.model.backbone(
                token_ids=token_ids,
                depths=depths,
                parent_indices=parent_indices,
                attention_mask=attention_mask,
            )
            choice_logits = solver.model.choice_head(hidden_states)
            score_tensor = solver.model.score_head(cls_repr)
            choice_probs = masked_choice_probs(choice_logits, legal_mask)
    finally:
        solver.model.train(was_training)

    score_val = float(score_tensor[0].item())
    probs_2d = choice_probs[0].view(seq_len, solver.model_config.num_rules).detach().cpu()
    logits_2d = choice_logits[0].detach().cpu()
    hidden_norms = torch.linalg.vector_norm(hidden_states[0], dim=-1).detach().cpu()
    max_norm = float(hidden_norms.max().item()) if seq_len > 0 else 1.0
    norm_scale = max_norm if max_norm > 0 else 1.0

    # Aggregate per-node legal actions and rule-level probability mass
    actions_by_pos: dict[int, list[dict[str, Any]]] = {}
    rule_totals: dict[int, float] = {}
    prior_lookup: dict[tuple[tuple[int, ...], int], dict[str, float]] = {}

    for ast_path, rid in filtered_actions:
        pos = path_to_pos.get(ast_path)
        if pos is None:
            continue
        p = float(probs_2d[pos, int(rid)].item())
        lg = float(logits_2d[pos, int(rid)].item())
        rule_totals[int(rid)] = rule_totals.get(int(rid), 0.0) + p
        prior_lookup[(ast_path, int(rid))] = {"prior": p, "logit": lg}
        actions_by_pos.setdefault(pos, []).append(
            {
                "rule_id": int(rid),
                "rule": rid.name,
                "prob": round(p, 6),
                "logit": round(lg, 4),
            }
        )

    for pos in actions_by_pos:
        actions_by_pos[pos].sort(key=lambda item: item["prob"], reverse=True)

    ast_nodes: list[dict[str, Any]] = []
    for pos in range(seq_len):
        tid = int(tok.token_ids[pos])
        tok_str = DEFAULT_VOCAB.id_to_token(tid)
        ref = tok.node_refs[pos]
        node_actions = actions_by_pos.get(pos, [])
        total_prob = sum(a["prob"] for a in node_actions)
        max_prob = node_actions[0]["prob"] if node_actions else 0.0
        top_rule = node_actions[0]["rule"] if node_actions else None

        if ref is None:
            ast_path_list: list[int] = []
            subexpr_str = "<CLS>"
            subexpr_latex = "\\text{CLS}"
        else:
            ast_path_list = list(ref.ast_path)
            subexpr_str = str(ref.expr)
            try:
                subexpr_latex = sp.latex(ref.expr)
            except Exception:
                subexpr_latex = subexpr_str

        ast_nodes.append(
            {
                "pos": pos,
                "token": tok_str,
                "depth": int(tok.depths[pos]),
                "parent_idx": int(tok.parent_indices[pos]),
                "ast_path": ast_path_list,
                "subexpr": subexpr_str,
                "subexpr_latex": subexpr_latex,
                "hidden_norm": round(float(hidden_norms[pos].item()), 4),
                "activation": round(float(hidden_norms[pos].item()) / norm_scale, 4),
                "total_prob": round(total_prob, 6),
                "max_prob": round(max_prob, 6),
                "top_rule": top_rule,
                "legal_actions": node_actions[:6],
            }
        )

    # Run MCTS root search to compare System 1 prior vs System 2 visits
    search_res = solver.mcts.search(state, add_dirichlet_noise=False)
    top_actions: list[dict[str, Any]] = []
    seen_keys: set[tuple[tuple[int, ...], int]] = set()

    # Merge actions visited by MCTS and top System 1 priors
    for (ast_path, rid), visits in search_res.root_action_visits.items():
        rid_int = int(rid)
        seen_keys.add((ast_path, rid_int))
        pos = path_to_pos.get(ast_path)
        node_tok = DEFAULT_VOCAB.id_to_token(int(tok.token_ids[pos])) if pos is not None else "?"
        stats = prior_lookup.get((ast_path, rid_int), {"prior": 0.0, "logit": 0.0})
        top_actions.append(
            {
                "ast_path": list(ast_path),
                "pos": pos,
                "node_token": node_tok,
                "rule_id": rid_int,
                "rule": RuleID(rid_int).name,
                "prior_prob": round(stats["prior"], 6),
                "logit": round(stats["logit"], 4),
                "mcts_visits": int(visits),
                "mcts_prob": round(float(search_res.root_action_probs.get((ast_path, rid), 0.0)), 6),
            }
        )

    for (ast_path, rid_int), stats in prior_lookup.items():
        if (ast_path, rid_int) in seen_keys:
            continue
        pos = path_to_pos.get(ast_path)
        node_tok = DEFAULT_VOCAB.id_to_token(int(tok.token_ids[pos])) if pos is not None else "?"
        top_actions.append(
            {
                "ast_path": list(ast_path),
                "pos": pos,
                "node_token": node_tok,
                "rule_id": rid_int,
                "rule": RuleID(rid_int).name,
                "prior_prob": round(stats["prior"], 6),
                "logit": round(stats["logit"], 4),
                "mcts_visits": 0,
                "mcts_prob": 0.0,
            }
        )

    top_actions.sort(key=lambda a: (a["mcts_visits"], a["prior_prob"]), reverse=True)

    rule_distribution = [
        {
            "rule_id": rid_int,
            "rule": RuleID(rid_int).name,
            "prob": round(prob, 6),
        }
        for rid_int, prob in sorted(rule_totals.items(), key=lambda kv: kv[1], reverse=True)
    ]

    mcts_summary = {
        "solved": bool(search_res.solved),
        "simulations_run": int(search_res.simulations_run),
        "nodes_expanded": int(search_res.nodes_expanded),
        "budget": int(solver.search_config.num_simulations),
        "c_puct": float(solver.search_config.c_puct),
        "legal_action_count": len(filtered_actions),
    }

    return BrainInspection(
        ok=True,
        integrand=str(parsed),
        integrand_latex=sp.latex(parsed),
        canonical_expr=str(state.expr),
        canonical_latex=sp.latex(state.expr),
        variables=var_names,
        symbol_map=symbol_map,
        score_head=round(score_val, 6),
        seq_len=seq_len,
        max_seq_len=solver.model_config.max_seq_len,
        ast_nodes=ast_nodes,
        top_actions=top_actions[:12],
        rule_distribution=rule_distribution[:10],
        mcts_summary=mcts_summary,
        model_meta=meta,
        error=None,
    )
