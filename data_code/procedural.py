"""Procedural compositional Python AST curriculum generator (zero PyTorch)."""

from __future__ import annotations

import ast
import copy
import random
from typing import Any, Sequence

from data_code.generator import CodeSynthesisProblem, _TASK_BY_NAME
from env_code.rules import (
    BOOL_RULES,
    CodeRuleID,
    EXPR_RULES,
    STMT_RULES,
    apply_code_rule,
    get_legal_code_actions,
)
from env_code.tokenizer import (
    HOLE_BOOL_TOKEN,
    HOLE_EXPR_TOKEN,
    HOLE_STMT_TOKEN,
    find_holes,
    has_holes,
    make_initial_program_ast,
    resolve_ast_node,
)
from env_code.verifier import _results_equal, evaluate_program, verify_program


def _is_valid_output(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, int):
        return -1000 <= val <= 1000
    if isinstance(val, list):
        if len(val) > 10:
            return False
        return all(
            not isinstance(item, bool)
            and isinstance(item, int)
            and -1000 <= item <= 1000
            for item in val
        )
    return False


def _expr_depth_at_path(tree: ast.AST, hole_path: tuple[int, ...]) -> int:
    """Count enclosing BinOp/Compare/UnaryOp/Subscript expression nesting depth."""
    depth = 0
    for k in range(1, len(hole_path)):
        node = resolve_ast_node(tree, hole_path[:k])
        if isinstance(node, (ast.BinOp, ast.Compare, ast.UnaryOp, ast.Subscript)):
            depth += 1
    return depth


def _stmt_context(tree: ast.AST, hole_path: tuple[int, ...]) -> dict[str, Any]:
    """Inspect enclosing AST ancestors and VAR_1/VAR_2 initialization context."""
    fn_def = resolve_ast_node(tree, (0,))
    var1_init = False
    var1_is_list = False
    has_for = False

    if isinstance(fn_def, ast.FunctionDef):
        for stmt in fn_def.body:
            if isinstance(stmt, ast.Assign):
                if any(
                    isinstance(t, ast.Name) and t.id == "VAR_1"
                    for t in stmt.targets
                ):
                    var1_init = True
                    if isinstance(stmt.value, ast.List):
                        var1_is_list = True
            elif isinstance(stmt, ast.For):
                has_for = True

    in_for = False
    for_mode: str | None = None
    in_if = False
    enclosing_block_len = 1
    is_last_in_block = True
    is_return_expr = False
    is_mod_rhs = False

    for k in range(1, len(hole_path)):
        node = resolve_ast_node(tree, hole_path[:k])
        if isinstance(node, ast.For):
            in_for = True
            if isinstance(node.iter, ast.Name) and node.iter.id == "VAR_0":
                for_mode = "elem"
            else:
                for_mode = "range_len"
        elif isinstance(node, ast.If):
            in_if = True
        elif isinstance(node, ast.Return):
            is_return_expr = True
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
            if k < len(hole_path) and hole_path[k] == 2:
                is_mod_rhs = True

    if len(hole_path) >= 2:
        parent_expr = resolve_ast_node(tree, hole_path[:-1])
        if isinstance(parent_expr, ast.Expr) and len(hole_path) >= 3:
            owner = resolve_ast_node(tree, hole_path[:-2])
            if isinstance(owner, ast.FunctionDef):
                enclosing_block_len = len(owner.body)
                is_last_in_block = (
                    hole_path[-2] - len(owner.args.args) == enclosing_block_len - 1
                )
            elif isinstance(owner, (ast.For, ast.If)):
                enclosing_block_len = len(owner.body) + len(owner.orelse)
                is_last_in_block = True

    return {
        "var1_init": var1_init,
        "var1_is_list": var1_is_list,
        "has_for": has_for,
        "in_for": in_for,
        "for_mode": for_mode,
        "in_if": in_if,
        "enclosing_block_len": enclosing_block_len,
        "is_last_in_block": is_last_in_block,
        "is_return_expr": is_return_expr,
        "is_mod_rhs": is_mod_rhs,
    }


class ProceduralCodeGenerator:
    """Grammar-weighted procedural sampler for diverse Tiers 1-3 synthesis tasks."""

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)

    def _sample_probe_inputs(self, randomize_io: bool = True) -> list[list[int]]:
        probes: list[list[int]] = []
        if not randomize_io:
            for idx in range(5):
                length = self._rng.randint(3, 6)
                xs = [self._rng.randint(-5, 5) for _ in range(length)]
                if idx == 0:
                    xs[0] = self._rng.randint(-5, -1)
                    xs[1] = 0
                    xs[2] = self._rng.randint(1, 5)
                probes.append(xs)
            return probes

        num_pairs = self._rng.randint(2, 6)
        include_empty = self._rng.random() < 0.4
        non_empty_count = num_pairs - (1 if include_empty else 0)
        for idx in range(non_empty_count):
            length = self._rng.randint(3, 6) if idx == 0 else self._rng.randint(1, 6)
            xs = [self._rng.randint(-5, 5) for _ in range(length)]
            if idx == 0:
                xs[0] = self._rng.randint(-5, -1)
                xs[1] = 0
                xs[2] = self._rng.randint(1, 5)
            probes.append(xs)
        if include_empty:
            probes.append([])
        self._rng.shuffle(probes)
        return probes

    def _weighted_choice(
        self, weighted_rules: list[tuple[CodeRuleID, float]]
    ) -> CodeRuleID:
        rules = [r for r, w in weighted_rules if w > 0.0]
        weights = [w for _, w in weighted_rules if w > 0.0]
        if not rules:
            return weighted_rules[0][0]
        return self._rng.choices(rules, weights=weights, k=1)[0]

    def _choose_rule(
        self,
        tree: ast.AST,
        hole_path: tuple[int, ...],
        hole_tok: str,
        legal_rules: list[CodeRuleID],
        steps_taken: int,
        max_steps: int,
    ) -> CodeRuleID:
        ctx = _stmt_context(tree, hole_path)
        remaining_steps = max_steps - steps_taken
        holes_left = len(find_holes(tree))

        if hole_tok == HOLE_STMT_TOKEN:
            # Must close cleanly if budget is tight
            if remaining_steps <= holes_left + 2:
                if ctx["in_for"] or ctx["in_if"]:
                    if ctx["enclosing_block_len"] > 1 and CodeRuleID.STMT_CLOSE in legal_rules:
                        return CodeRuleID.STMT_CLOSE
                    if ctx["var1_is_list"]:
                        return CodeRuleID.STMT_APPEND_VAR1
                    return CodeRuleID.STMT_AUG_ADD
                if ctx["var1_init"]:
                    return CodeRuleID.STMT_RETURN_EXPR

            # Root FunctionDef.body
            if not ctx["in_for"] and not ctx["in_if"]:
                if not ctx["var1_init"]:
                    return self._weighted_choice(
                        [
                            (CodeRuleID.STMT_ASSIGN_VAR1_ZERO, 3.0),
                            (CodeRuleID.STMT_ASSIGN_VAR1_EMPTY_LIST, 3.0),
                            (CodeRuleID.STMT_ASSIGN_VAR1_FIRST, 2.0),
                        ]
                    )
                if not ctx["has_for"] and remaining_steps >= 6:
                    return self._weighted_choice(
                        [
                            (CodeRuleID.STMT_FOR_ELEM, 3.0),
                            (CodeRuleID.STMT_FOR_RANGE_LEN, 2.0),
                        ]
                    )
                return CodeRuleID.STMT_RETURN_EXPR

            # Inside a loop or conditional block
            if ctx["enclosing_block_len"] > 1 and ctx["is_last_in_block"]:
                # Trailing __HOLE_STMT__ after an inner statement/if
                return CodeRuleID.STMT_CLOSE

            if ctx["in_for"] and not ctx["in_if"] and remaining_steps >= 6:
                candidates: list[tuple[CodeRuleID, float]] = [
                    (CodeRuleID.STMT_IF_GUARD, 3.0),
                    (CodeRuleID.STMT_IF_ELSE, 2.5),
                ]
                if ctx["var1_is_list"]:
                    candidates.append((CodeRuleID.STMT_APPEND_VAR1, 2.5))
                else:
                    candidates.append((CodeRuleID.STMT_AUG_ADD, 2.5))
                    candidates.append((CodeRuleID.STMT_ASSIGN_VAR1_EXPR, 1.0))
                return self._weighted_choice(candidates)

            # Inside If/Else or simple loop leaf
            if ctx["var1_is_list"]:
                return CodeRuleID.STMT_APPEND_VAR1
            return self._weighted_choice(
                [
                    (CodeRuleID.STMT_AUG_ADD, 2.5),
                    (CodeRuleID.STMT_ASSIGN_VAR1_EXPR, 1.5),
                ]
            )

        if hole_tok == HOLE_BOOL_TOKEN:
            return self._rng.choice(list(BOOL_RULES))

        if hole_tok == HOLE_EXPR_TOKEN:
            if ctx["is_return_expr"] and ctx["var1_init"]:
                if remaining_steps <= holes_left + 1 or self._rng.random() < 0.85:
                    return CodeRuleID.EXPR_VAR_1
                return self._weighted_choice(
                    [
                        (CodeRuleID.EXPR_BINOP_ADD, 1.0),
                        (CodeRuleID.EXPR_BINOP_MULT, 1.0),
                    ]
                )

            expr_depth = _expr_depth_at_path(tree, hole_path)
            leaf_weights: list[tuple[CodeRuleID, float]] = []
            if ctx["in_for"]:
                if ctx["for_mode"] == "range_len":
                    leaf_weights.append((CodeRuleID.EXPR_SUBSCRIPT_VAR0_VAR2, 3.5))
                    leaf_weights.append((CodeRuleID.EXPR_VAR_2, 2.0))
                else:
                    leaf_weights.append((CodeRuleID.EXPR_VAR_2, 3.5))
            if ctx["var1_init"] and not ctx["var1_is_list"]:
                leaf_weights.append((CodeRuleID.EXPR_VAR_1, 1.5))
            leaf_weights.append((CodeRuleID.EXPR_LEN_VAR0, 0.7))
            if not ctx["is_mod_rhs"]:
                leaf_weights.append((CodeRuleID.EXPR_INT_0, 1.2))
            leaf_weights.append((CodeRuleID.EXPR_INT_1, 1.2))
            leaf_weights.append((CodeRuleID.EXPR_INT_2, 1.5))

            if expr_depth < 2 and remaining_steps > holes_left + 3:
                leaf_weights.extend(
                    [
                        (CodeRuleID.EXPR_BINOP_ADD, 1.2),
                        (CodeRuleID.EXPR_BINOP_SUB, 1.0),
                        (CodeRuleID.EXPR_BINOP_MULT, 1.2),
                        (CodeRuleID.EXPR_BINOP_MOD, 0.8),
                    ]
                )
            return self._weighted_choice(leaf_weights)

        return self._rng.choice(legal_rules)

    def _sample_candidate_program(
        self, max_steps: int = 16
    ) -> tuple[ast.AST, list[tuple[tuple[int, ...], CodeRuleID]]] | None:
        tree: ast.AST = make_initial_program_ast()
        actions: list[tuple[tuple[int, ...], CodeRuleID]] = []

        for step_idx in range(max_steps):
            holes = find_holes(tree)
            if not holes:
                return tree, actions
            legal = get_legal_code_actions(tree, max_depth=12)
            if not legal:
                return None

            hole_path, hole_tok = holes[0]
            legal_rules = [rid for _, rid in legal]
            chosen = self._choose_rule(
                tree=tree,
                hole_path=hole_path,
                hole_tok=hole_tok,
                legal_rules=legal_rules,
                steps_taken=step_idx,
                max_steps=max_steps,
            )
            if chosen not in legal_rules:
                chosen = self._rng.choice(legal_rules)
            actions.append((hole_path, chosen))
            tree = apply_code_rule(tree, hole_path, chosen)

        if has_holes(tree):
            return None
        return tree, actions

    def generate(
        self,
        count: int,
        exclude_tasks: set[str] | None = None,
        max_attempts: int | None = None,
        randomize_io: bool = True,
    ) -> list[CodeSynthesisProblem]:
        """Procedurally synthesize `count` unique, verified, non-excluded problems."""
        if count <= 0:
            return []

        excluded_names = {t.strip() for t in (exclude_tasks or set()) if t.strip()}
        excluded_specs = [
            _TASK_BY_NAME[name] for name in excluded_names if name in _TASK_BY_NAME
        ]

        budget = max_attempts if max_attempts is not None else max(count * 40, 200)
        problems: list[CodeSynthesisProblem] = []
        seen_code: set[str] = set()

        for _ in range(budget):
            if len(problems) >= count:
                break

            sampled = self._sample_candidate_program(max_steps=16)
            if sampled is None:
                continue
            final_ast, actions = sampled

            probes = self._sample_probe_inputs(randomize_io=randomize_io)
            outputs, code_str, err = evaluate_program(
                final_ast, [(xs,) for xs in probes], max_exec_steps=5000
            )
            if err is not None or outputs is None:
                continue

            # (b) Range & list-length check
            if not all(_is_valid_output(y) for y in outputs):
                continue

            # (c) Reject constant or identity-to-VAR_0 programs
            if all(_results_equal(y, outputs[0]) for y in outputs[1:]):
                continue
            if all(_results_equal(y, inp) for y, inp in zip(outputs, probes)):
                continue

            # (d) Deduplicate canonical unparsed Python code
            if code_str in seen_code:
                continue

            # Strict OOD anti-leakage guard against excluded tasks
            leaked = False
            for spec in excluded_specs:
                try:
                    ref_outs = [spec.reference_fn(copy.deepcopy(xs)) for xs in probes]
                except Exception:
                    continue
                if all(
                    _results_equal(out, ref_out)
                    for out, ref_out in zip(outputs, ref_outs)
                ):
                    leaked = True
                    break
            if leaked:
                continue

            io_examples: list[tuple[tuple, object]] = [
                ((xs,), out) for xs, out in zip(probes, outputs)
            ]
            v_res = verify_program(final_ast, io_examples)
            if not v_res.is_solved:
                continue

            num_steps = len(actions)
            if num_steps <= 9:
                tier = 1
            elif num_steps <= 12:
                tier = 2
            else:
                tier = 3

            idx = len(problems)
            seen_code.add(code_str)
            problems.append(
                CodeSynthesisProblem(
                    problem_id=f"proc_t{tier}_{idx:06d}",
                    tier=tier,
                    task_name=f"proc_{idx}",
                    io_examples=io_examples,
                    reference_code=code_str,
                    reference_actions=actions,
                )
            )

        return problems
