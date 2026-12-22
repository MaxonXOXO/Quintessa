"""Deterministic typed AST grammar rules for Quintessa v3 program synthesis.

Zero PyTorch imports allowed in env_code/.
"""

from __future__ import annotations

import ast
import copy
from enum import IntEnum

from env_code.tokenizer import (
    HOLE_BOOL,
    HOLE_BOOL_TOKEN,
    HOLE_EXPR,
    HOLE_EXPR_TOKEN,
    HOLE_STMT,
    HOLE_STMT_TOKEN,
    find_holes,
    make_hole_expr,
    make_hole_stmt,
    resolve_ast_node,
)


class CodeRuleID(IntEnum):
    """Discrete typed grammar rules matching Quintessa v3 ChoiceHead outputs."""

    # Statement expansions (valid only on <HOLE_STMT>)
    STMT_RETURN_EXPR = 0
    STMT_ASSIGN_VAR1_ZERO = 1
    STMT_ASSIGN_VAR1_EMPTY_LIST = 2
    STMT_ASSIGN_VAR1_FIRST = 3
    STMT_ASSIGN_VAR1_EXPR = 4
    STMT_AUG_ADD = 5
    STMT_APPEND_VAR1 = 6
    STMT_FOR_ELEM = 7
    STMT_FOR_RANGE_LEN = 8
    STMT_IF_GUARD = 9
    STMT_IF_ELSE = 10
    STMT_CLOSE = 11

    # Expression expansions (valid only on <HOLE_EXPR>)
    EXPR_VAR_0 = 12
    EXPR_VAR_1 = 13
    EXPR_VAR_2 = 14
    EXPR_INT_0 = 15
    EXPR_INT_1 = 16
    EXPR_INT_2 = 17
    EXPR_SUBSCRIPT_VAR0_VAR2 = 18
    EXPR_LEN_VAR0 = 19
    EXPR_BINOP_ADD = 20
    EXPR_BINOP_SUB = 21
    EXPR_BINOP_MULT = 22
    EXPR_BINOP_MOD = 23

    # Boolean expansions (valid only on <HOLE_BOOL>)
    BOOL_CMP_GT = 24
    BOOL_CMP_LT = 25
    BOOL_CMP_EQ = 26
    BOOL_CMP_NEQ = 27


STMT_RULES: tuple[CodeRuleID, ...] = tuple(CodeRuleID(i) for i in range(0, 12))
EXPR_RULES: tuple[CodeRuleID, ...] = tuple(CodeRuleID(i) for i in range(12, 24))
BOOL_RULES: tuple[CodeRuleID, ...] = tuple(CodeRuleID(i) for i in range(24, 28))

_HOLE_TOKEN_TO_RULES: dict[str, tuple[CodeRuleID, ...]] = {
    HOLE_STMT_TOKEN: STMT_RULES,
    HOLE_EXPR_TOKEN: EXPR_RULES,
    HOLE_BOOL_TOKEN: BOOL_RULES,
}


def _var_load(name: str) -> ast.Name:
    return ast.Name(id=name, ctx=ast.Load())


def _var_store(name: str) -> ast.Name:
    return ast.Name(id=name, ctx=ast.Store())


def _build_stmt_expansion(rule_id: CodeRuleID) -> list[ast.stmt] | None:
    if rule_id == CodeRuleID.STMT_RETURN_EXPR:
        return [ast.Return(value=make_hole_expr(HOLE_EXPR))]
    if rule_id == CodeRuleID.STMT_ASSIGN_VAR1_ZERO:
        return [
            ast.Assign(targets=[_var_store("VAR_1")], value=ast.Constant(value=0)),
            make_hole_stmt(HOLE_STMT),
        ]
    if rule_id == CodeRuleID.STMT_ASSIGN_VAR1_EMPTY_LIST:
        return [
            ast.Assign(
                targets=[_var_store("VAR_1")],
                value=ast.List(elts=[], ctx=ast.Load()),
            ),
            make_hole_stmt(HOLE_STMT),
        ]
    if rule_id == CodeRuleID.STMT_ASSIGN_VAR1_FIRST:
        return [
            ast.Assign(
                targets=[_var_store("VAR_1")],
                value=ast.Subscript(
                    value=_var_load("VAR_0"),
                    slice=ast.Constant(value=0),
                    ctx=ast.Load(),
                ),
            ),
            make_hole_stmt(HOLE_STMT),
        ]
    if rule_id == CodeRuleID.STMT_ASSIGN_VAR1_EXPR:
        return [
            ast.Assign(targets=[_var_store("VAR_1")], value=make_hole_expr(HOLE_EXPR))
        ]
    if rule_id == CodeRuleID.STMT_AUG_ADD:
        return [
            ast.AugAssign(
                target=_var_store("VAR_1"),
                op=ast.Add(),
                value=make_hole_expr(HOLE_EXPR),
            )
        ]
    if rule_id == CodeRuleID.STMT_APPEND_VAR1:
        return [
            ast.Expr(
                value=ast.Call(
                    func=ast.Attribute(
                        value=_var_load("VAR_1"),
                        attr="append",
                        ctx=ast.Load(),
                    ),
                    args=[make_hole_expr(HOLE_EXPR)],
                    keywords=[],
                )
            )
        ]
    if rule_id == CodeRuleID.STMT_FOR_ELEM:
        return [
            ast.For(
                target=_var_store("VAR_2"),
                iter=_var_load("VAR_0"),
                body=[make_hole_stmt(HOLE_STMT)],
                orelse=[],
            ),
            make_hole_stmt(HOLE_STMT),
        ]
    if rule_id == CodeRuleID.STMT_FOR_RANGE_LEN:
        return [
            ast.For(
                target=_var_store("VAR_2"),
                iter=ast.Call(
                    func=_var_load("range"),
                    args=[
                        ast.Call(
                            func=_var_load("len"),
                            args=[_var_load("VAR_0")],
                            keywords=[],
                        )
                    ],
                    keywords=[],
                ),
                body=[make_hole_stmt(HOLE_STMT)],
                orelse=[],
            ),
            make_hole_stmt(HOLE_STMT),
        ]
    if rule_id == CodeRuleID.STMT_IF_GUARD:
        return [
            ast.If(
                test=make_hole_expr(HOLE_BOOL),
                body=[make_hole_stmt(HOLE_STMT)],
                orelse=[],
            ),
            make_hole_stmt(HOLE_STMT),
        ]
    if rule_id == CodeRuleID.STMT_IF_ELSE:
        return [
            ast.If(
                test=make_hole_expr(HOLE_BOOL),
                body=[make_hole_stmt(HOLE_STMT)],
                orelse=[make_hole_stmt(HOLE_STMT)],
            )
        ]
    if rule_id == CodeRuleID.STMT_CLOSE:
        return None
    raise ValueError(f"Unsupported statement rule: {rule_id!r}")


def _build_expr_expansion(rule_id: CodeRuleID) -> ast.expr:
    if rule_id == CodeRuleID.EXPR_VAR_0:
        return _var_load("VAR_0")
    if rule_id == CodeRuleID.EXPR_VAR_1:
        return _var_load("VAR_1")
    if rule_id == CodeRuleID.EXPR_VAR_2:
        return _var_load("VAR_2")
    if rule_id == CodeRuleID.EXPR_INT_0:
        return ast.Constant(value=0)
    if rule_id == CodeRuleID.EXPR_INT_1:
        return ast.Constant(value=1)
    if rule_id == CodeRuleID.EXPR_INT_2:
        return ast.Constant(value=2)
    if rule_id == CodeRuleID.EXPR_SUBSCRIPT_VAR0_VAR2:
        return ast.Subscript(
            value=_var_load("VAR_0"),
            slice=_var_load("VAR_2"),
            ctx=ast.Load(),
        )
    if rule_id == CodeRuleID.EXPR_LEN_VAR0:
        return ast.Call(
            func=_var_load("len"),
            args=[_var_load("VAR_0")],
            keywords=[],
        )
    if rule_id == CodeRuleID.EXPR_BINOP_ADD:
        return ast.BinOp(
            left=make_hole_expr(HOLE_EXPR),
            op=ast.Add(),
            right=make_hole_expr(HOLE_EXPR),
        )
    if rule_id == CodeRuleID.EXPR_BINOP_SUB:
        return ast.BinOp(
            left=make_hole_expr(HOLE_EXPR),
            op=ast.Sub(),
            right=make_hole_expr(HOLE_EXPR),
        )
    if rule_id == CodeRuleID.EXPR_BINOP_MULT:
        return ast.BinOp(
            left=make_hole_expr(HOLE_EXPR),
            op=ast.Mult(),
            right=make_hole_expr(HOLE_EXPR),
        )
    if rule_id == CodeRuleID.EXPR_BINOP_MOD:
        return ast.BinOp(
            left=make_hole_expr(HOLE_EXPR),
            op=ast.Mod(),
            right=make_hole_expr(HOLE_EXPR),
        )
    raise ValueError(f"Unsupported expression rule: {rule_id!r}")


def _build_bool_expansion(rule_id: CodeRuleID) -> ast.Compare:
    op_map: dict[CodeRuleID, ast.cmpop] = {
        CodeRuleID.BOOL_CMP_GT: ast.Gt(),
        CodeRuleID.BOOL_CMP_LT: ast.Lt(),
        CodeRuleID.BOOL_CMP_EQ: ast.Eq(),
        CodeRuleID.BOOL_CMP_NEQ: ast.NotEq(),
    }
    if rule_id not in op_map:
        raise ValueError(f"Unsupported boolean rule: {rule_id!r}")
    return ast.Compare(
        left=make_hole_expr(HOLE_EXPR),
        ops=[op_map[rule_id]],
        comparators=[make_hole_expr(HOLE_EXPR)],
    )


def _locate_stmt_block(
    block_owner: ast.AST, child_idx: int
) -> tuple[list[ast.stmt], int]:
    if isinstance(block_owner, ast.Module):
        return block_owner.body, child_idx
    if isinstance(block_owner, ast.FunctionDef):
        offset = len(block_owner.args.args)
        if child_idx < offset:
            raise ValueError("Cannot expand FunctionDef argument slot as a statement")
        return block_owner.body, child_idx - offset
    if isinstance(block_owner, ast.If):
        body_len = len(block_owner.body)
        if 1 <= child_idx <= body_len:
            return block_owner.body, child_idx - 1
        return block_owner.orelse, child_idx - 1 - body_len
    if isinstance(block_owner, ast.For):
        body_len = len(block_owner.body)
        if 2 <= child_idx < 2 + body_len:
            return block_owner.body, child_idx - 2
        return block_owner.orelse, child_idx - 2 - body_len
    if isinstance(block_owner, ast.While):
        body_len = len(block_owner.body)
        if 1 <= child_idx <= body_len:
            return block_owner.body, child_idx - 1
        return block_owner.orelse, child_idx - 1 - body_len
    raise ValueError(f"Node {type(block_owner).__name__} does not own a statement block")


def _replace_expr_in_parent(
    parent: ast.AST, child_idx: int, new_expr: ast.expr
) -> None:
    if isinstance(parent, ast.Return):
        parent.value = new_expr
        return
    if isinstance(parent, ast.Assign):
        if child_idx == len(parent.targets):
            parent.value = new_expr
            return
    elif isinstance(parent, ast.AugAssign):
        if child_idx == 2:
            parent.value = new_expr
            return
    elif isinstance(parent, (ast.If, ast.While)):
        if child_idx == 0:
            parent.test = new_expr
            return
    elif isinstance(parent, ast.For):
        if child_idx == 1:
            parent.iter = new_expr
            return
    elif isinstance(parent, ast.Expr):
        if child_idx == 0:
            parent.value = new_expr
            return
    elif isinstance(parent, ast.Call):
        if child_idx == 0:
            parent.func = new_expr
        else:
            parent.args[child_idx - 1] = new_expr
        return
    elif isinstance(parent, ast.Subscript):
        if child_idx == 0:
            parent.value = new_expr
        else:
            parent.slice = new_expr
        return
    elif isinstance(parent, ast.BinOp):
        if child_idx == 0:
            parent.left = new_expr
        elif child_idx == 2:
            parent.right = new_expr
        else:
            raise ValueError("Cannot replace BinOp operator slot with expression")
        return
    elif isinstance(parent, ast.UnaryOp):
        if child_idx == 1:
            parent.operand = new_expr
            return
    elif isinstance(parent, ast.BoolOp):
        if child_idx >= 1:
            parent.values[child_idx - 1] = new_expr
            return
    elif isinstance(parent, ast.Compare):
        if child_idx == 0:
            parent.left = new_expr
            return
        ops_len = len(parent.ops)
        if child_idx >= 1 + ops_len:
            parent.comparators[child_idx - 1 - ops_len] = new_expr
            return
    elif isinstance(parent, ast.List):
        parent.elts[child_idx] = new_expr
        return

    raise ValueError(
        f"Cannot replace child index {child_idx} on {type(parent).__name__}"
    )


def _redundant_prev_init_rule(
    tree: ast.AST, hole_path: tuple[int, ...]
) -> CodeRuleID | None:
    """Return the init rule already emitted as the immediately preceding statement, if any."""
    if len(hole_path) < 2:
        return None
    try:
        block_owner = resolve_ast_node(tree, hole_path[:-2])
        block, block_idx = _locate_stmt_block(block_owner, hole_path[-2])
    except (IndexError, ValueError):
        return None
    if block_idx <= 0:
        return None
    prev = block[block_idx - 1]
    if not (
        isinstance(prev, ast.Assign)
        and len(prev.targets) == 1
        and isinstance(prev.targets[0], ast.Name)
        and prev.targets[0].id == "VAR_1"
    ):
        return None
    val = prev.value
    if isinstance(val, ast.Constant) and type(val.value) is int and val.value == 0:
        return CodeRuleID.STMT_ASSIGN_VAR1_ZERO
    if isinstance(val, ast.List) and not val.elts:
        return CodeRuleID.STMT_ASSIGN_VAR1_EMPTY_LIST
    if (
        isinstance(val, ast.Subscript)
        and isinstance(val.value, ast.Name)
        and val.value.id == "VAR_0"
        and isinstance(val.slice, ast.Constant)
        and type(val.slice.value) is int
        and val.slice.value == 0
    ):
        return CodeRuleID.STMT_ASSIGN_VAR1_FIRST
    return None


def get_legal_code_actions(
    tree: ast.AST,
    max_depth: int = 12,
) -> list[tuple[tuple[int, ...], CodeRuleID]]:
    """Return legal (node_path, CodeRuleID) pairs for the leftmost unfilled hole."""
    holes = find_holes(tree)
    if not holes:
        return []

    hole_path, hole_token = holes[0]
    if len(hole_path) >= max_depth:
        return []

    rules = _HOLE_TOKEN_TO_RULES.get(hole_token, ())
    if hole_token == HOLE_STMT_TOKEN:
        skip_rule = _redundant_prev_init_rule(tree, hole_path)
        if skip_rule is not None:
            rules = tuple(rid for rid in rules if rid != skip_rule)
    return [(hole_path, rid) for rid in rules]


def apply_code_rule(
    tree: ast.AST,
    node_path: tuple[int, ...],
    rule_id: CodeRuleID,
) -> ast.AST:
    """Purely apply CodeRuleID at node_path and return a new repaired ast.AST."""
    rid = CodeRuleID(int(rule_id))
    cloned = copy.deepcopy(tree)
    target = resolve_ast_node(cloned, node_path)

    if not isinstance(target, ast.Name):
        raise ValueError(
            f"Target at {node_path} is {type(target).__name__}, expected hole ast.Name"
        )

    if target.id == HOLE_STMT:
        if rid not in STMT_RULES:
            raise ValueError(f"Rule {rid.name} is invalid for {HOLE_STMT}")
        if len(node_path) < 2:
            raise ValueError(f"Statement hole path too short: {node_path}")
        parent_expr = resolve_ast_node(cloned, node_path[:-1])
        if not isinstance(parent_expr, ast.Expr):
            raise ValueError(
                f"Expected ast.Expr wrapper for {HOLE_STMT}, got {type(parent_expr).__name__}"
            )
        block_owner = resolve_ast_node(cloned, node_path[:-2])
        block, block_idx = _locate_stmt_block(block_owner, node_path[-2])
        stmts = _build_stmt_expansion(rid)
        if stmts is None:
            # STMT_CLOSE: remove trailing/redundant hole if siblings exist, else pass
            if len(block) > 1:
                del block[block_idx]
            else:
                block[block_idx] = ast.Pass()
        else:
            block[block_idx : block_idx + 1] = stmts
        return ast.fix_missing_locations(cloned)

    if target.id == HOLE_EXPR:
        if rid not in EXPR_RULES:
            raise ValueError(f"Rule {rid.name} is invalid for {HOLE_EXPR}")
        if len(node_path) < 1:
            raise ValueError(f"Expression hole path too short: {node_path}")
        parent = resolve_ast_node(cloned, node_path[:-1])
        _replace_expr_in_parent(parent, node_path[-1], _build_expr_expansion(rid))
        return ast.fix_missing_locations(cloned)

    if target.id == HOLE_BOOL:
        if rid not in BOOL_RULES:
            raise ValueError(f"Rule {rid.name} is invalid for {HOLE_BOOL}")
        if len(node_path) < 1:
            raise ValueError(f"Boolean hole path too short: {node_path}")
        parent = resolve_ast_node(cloned, node_path[:-1])
        _replace_expr_in_parent(parent, node_path[-1], _build_bool_expansion(rid))
        return ast.fix_missing_locations(cloned)

    raise ValueError(f"Node at {node_path} is not a recognized hole: {target.id!r}")
