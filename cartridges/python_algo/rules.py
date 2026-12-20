"""Deterministic typed AST grammar rules & scope/type-aware masking for python_algo.

Zero PyTorch imports allowed in cartridges/.
"""

from __future__ import annotations

import ast
import copy
from enum import IntEnum
from typing import Sequence

from cartridges.python_algo.tokenizer import (
    CONST_0_NAME,
    CONST_1_NAME,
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


class AlgoRuleID(IntEnum):
    """Discrete typed grammar rules for multi-arg Python algorithmic synthesis."""

    # Statement rules (valid only on <HOLE_STMT>)
    STMT_RETURN_EXPR = 0
    STMT_RETURN_TRUE = 1
    STMT_RETURN_FALSE = 2
    STMT_RETURN_EMPTY_LIST = 3
    STMT_RETURN_EMPTY_DICT = 4
    STMT_RETURN_NEG1 = 5

    STMT_INIT_VAR3_ZERO = 6
    STMT_INIT_VAR3_EMPTY_LIST = 7
    STMT_INIT_VAR3_EMPTY_DICT = 8
    STMT_INIT_VAR3_FIRST = 9
    STMT_INIT_VAR3_TRUE = 10
    STMT_INIT_VAR3_FALSE = 11
    STMT_INIT_VAR4_ZERO = 12
    STMT_INIT_VAR4_EMPTY_LIST = 13
    STMT_INIT_VAR4_NEG1 = 14

    STMT_ASSIGN_VAR3_EXPR = 15
    STMT_AUG_ADD_VAR3 = 16
    STMT_APPEND_VAR3 = 17
    STMT_DICT_SET_VAR3 = 18
    STMT_DICT_INC_VAR3 = 19
    STMT_ASSIGN_VAR4_EXPR = 20
    STMT_AUG_ADD_VAR4 = 21

    STMT_FOR_VAR5_ELEM = 22
    STMT_FOR_VAR5_RANGE_LEN0 = 23
    STMT_FOR_VAR5_RANGE_LEN0_M1 = 24
    STMT_FOR_VAR5_RANGE_MIN_LEN = 25
    STMT_FOR_VAR6_RANGE_V5P1 = 26
    STMT_FOR_VAR6_RANGE_LEN1 = 27

    STMT_IF_GUARD = 28
    STMT_IF_ELSE = 29
    STMT_BREAK = 30
    STMT_CLOSE = 31

    # Expression rules (valid only on <HOLE_EXPR>)
    EXPR_VAR_0 = 32
    EXPR_VAR_1 = 33
    EXPR_VAR_2 = 34
    EXPR_VAR_3 = 35
    EXPR_VAR_4 = 36
    EXPR_VAR_5 = 37
    EXPR_VAR_6 = 38

    EXPR_INT_0 = 39
    EXPR_INT_1 = 40
    EXPR_INT_2 = 41
    EXPR_INT_NEG1 = 42
    EXPR_CONST_0 = 43
    EXPR_CONST_1 = 44

    EXPR_SUBSCRIPT_VAR0_VAR5 = 45
    EXPR_SUBSCRIPT_VAR0_VAR6 = 46
    EXPR_SUBSCRIPT_VAR0_VAR5P1 = 47
    EXPR_SUBSCRIPT_VAR1_VAR5 = 48
    EXPR_SUBSCRIPT_VAR1_VAR6 = 49
    EXPR_DICT_SUBSCRIPT_VAR3 = 50
    EXPR_DICT_GET_VAR3 = 51
    EXPR_LEN_VAR0 = 52
    EXPR_LEN_VAR1 = 53
    EXPR_LIST_PAIR_V5_V6 = 54
    EXPR_ABS = 55

    EXPR_BINOP_ADD = 56
    EXPR_BINOP_SUB = 57
    EXPR_BINOP_MULT = 58
    EXPR_BINOP_MOD = 59
    EXPR_BINOP_FLOORDIV = 60

    # Boolean rules (valid only on <HOLE_BOOL>)
    BOOL_CMP_GT = 61
    BOOL_CMP_LT = 62
    BOOL_CMP_GTE = 63
    BOOL_CMP_LTE = 64
    BOOL_CMP_EQ = 65
    BOOL_CMP_NEQ = 66
    BOOL_IN_VAR3 = 67
    BOOL_NOT_IN_VAR3 = 68
    BOOL_AND = 69
    BOOL_OR = 70


STMT_RULES: tuple[AlgoRuleID, ...] = tuple(AlgoRuleID(i) for i in range(0, 32))
EXPR_RULES: tuple[AlgoRuleID, ...] = tuple(AlgoRuleID(i) for i in range(32, 61))
BOOL_RULES: tuple[AlgoRuleID, ...] = tuple(AlgoRuleID(i) for i in range(61, 71))

_HOLE_TOKEN_TO_RULES: dict[str, tuple[AlgoRuleID, ...]] = {
    HOLE_STMT_TOKEN: STMT_RULES,
    HOLE_EXPR_TOKEN: EXPR_RULES,
    HOLE_BOOL_TOKEN: BOOL_RULES,
}


def _vload(name: str) -> ast.Name:
    return ast.Name(id=name, ctx=ast.Load())


def _vstore(name: str) -> ast.Name:
    return ast.Name(id=name, ctx=ast.Store())


def _len_call(var_name: str) -> ast.Call:
    return ast.Call(func=_vload("len"), args=[_vload(var_name)], keywords=[])


def _build_stmt_expansion(rule_id: AlgoRuleID) -> list[ast.stmt] | None:
    if rule_id == AlgoRuleID.STMT_RETURN_EXPR:
        return [ast.Return(value=make_hole_expr(HOLE_EXPR))]
    if rule_id == AlgoRuleID.STMT_RETURN_TRUE:
        return [ast.Return(value=ast.Constant(value=True))]
    if rule_id == AlgoRuleID.STMT_RETURN_FALSE:
        return [ast.Return(value=ast.Constant(value=False))]
    if rule_id == AlgoRuleID.STMT_RETURN_EMPTY_LIST:
        return [ast.Return(value=ast.List(elts=[], ctx=ast.Load()))]
    if rule_id == AlgoRuleID.STMT_RETURN_EMPTY_DICT:
        return [ast.Return(value=ast.Dict(keys=[], values=[]))]
    if rule_id == AlgoRuleID.STMT_RETURN_NEG1:
        return [ast.Return(value=ast.Constant(value=-1))]

    if rule_id == AlgoRuleID.STMT_INIT_VAR3_ZERO:
        return [ast.Assign(targets=[_vstore("VAR_3")], value=ast.Constant(0)), make_hole_stmt()]
    if rule_id == AlgoRuleID.STMT_INIT_VAR3_EMPTY_LIST:
        return [
            ast.Assign(targets=[_vstore("VAR_3")], value=ast.List(elts=[], ctx=ast.Load())),
            make_hole_stmt(),
        ]
    if rule_id == AlgoRuleID.STMT_INIT_VAR3_EMPTY_DICT:
        return [
            ast.Assign(targets=[_vstore("VAR_3")], value=ast.Dict(keys=[], values=[])),
            make_hole_stmt(),
        ]
    if rule_id == AlgoRuleID.STMT_INIT_VAR3_FIRST:
        return [
            ast.Assign(
                targets=[_vstore("VAR_3")],
                value=ast.Subscript(value=_vload("VAR_0"), slice=ast.Constant(0), ctx=ast.Load()),
            ),
            make_hole_stmt(),
        ]
    if rule_id == AlgoRuleID.STMT_INIT_VAR3_TRUE:
        return [ast.Assign(targets=[_vstore("VAR_3")], value=ast.Constant(True)), make_hole_stmt()]
    if rule_id == AlgoRuleID.STMT_INIT_VAR3_FALSE:
        return [ast.Assign(targets=[_vstore("VAR_3")], value=ast.Constant(False)), make_hole_stmt()]
    if rule_id == AlgoRuleID.STMT_INIT_VAR4_ZERO:
        return [ast.Assign(targets=[_vstore("VAR_4")], value=ast.Constant(0)), make_hole_stmt()]
    if rule_id == AlgoRuleID.STMT_INIT_VAR4_EMPTY_LIST:
        return [
            ast.Assign(targets=[_vstore("VAR_4")], value=ast.List(elts=[], ctx=ast.Load())),
            make_hole_stmt(),
        ]
    if rule_id == AlgoRuleID.STMT_INIT_VAR4_NEG1:
        return [ast.Assign(targets=[_vstore("VAR_4")], value=ast.Constant(-1)), make_hole_stmt()]

    if rule_id == AlgoRuleID.STMT_ASSIGN_VAR3_EXPR:
        return [ast.Assign(targets=[_vstore("VAR_3")], value=make_hole_expr()), make_hole_stmt()]
    if rule_id == AlgoRuleID.STMT_AUG_ADD_VAR3:
        return [
            ast.AugAssign(target=_vstore("VAR_3"), op=ast.Add(), value=make_hole_expr()),
            make_hole_stmt(),
        ]
    if rule_id == AlgoRuleID.STMT_APPEND_VAR3:
        return [
            ast.Expr(
                value=ast.Call(
                    func=ast.Attribute(value=_vload("VAR_3"), attr="append", ctx=ast.Load()),
                    args=[make_hole_expr()],
                    keywords=[],
                )
            ),
            make_hole_stmt(),
        ]
    if rule_id == AlgoRuleID.STMT_DICT_SET_VAR3:
        return [
            ast.Assign(
                targets=[
                    ast.Subscript(value=_vload("VAR_3"), slice=make_hole_expr(), ctx=ast.Store())
                ],
                value=make_hole_expr(),
            ),
            make_hole_stmt(),
        ]
    if rule_id == AlgoRuleID.STMT_DICT_INC_VAR3:
        return [
            ast.Assign(
                targets=[ast.Subscript(value=_vload("VAR_3"), slice=_vload("VAR_5"), ctx=ast.Store())],
                value=ast.BinOp(
                    left=ast.Call(
                        func=ast.Attribute(value=_vload("VAR_3"), attr="get", ctx=ast.Load()),
                        args=[_vload("VAR_5"), ast.Constant(0)],
                        keywords=[],
                    ),
                    op=ast.Add(),
                    right=ast.Constant(1),
                ),
            ),
            make_hole_stmt(),
        ]
    if rule_id == AlgoRuleID.STMT_ASSIGN_VAR4_EXPR:
        return [ast.Assign(targets=[_vstore("VAR_4")], value=make_hole_expr()), make_hole_stmt()]
    if rule_id == AlgoRuleID.STMT_AUG_ADD_VAR4:
        return [
            ast.AugAssign(target=_vstore("VAR_4"), op=ast.Add(), value=make_hole_expr()),
            make_hole_stmt(),
        ]

    if rule_id == AlgoRuleID.STMT_FOR_VAR5_ELEM:
        return [
            ast.For(target=_vstore("VAR_5"), iter=_vload("VAR_0"), body=[make_hole_stmt()], orelse=[]),
            make_hole_stmt(),
        ]
    if rule_id == AlgoRuleID.STMT_FOR_VAR5_RANGE_LEN0:
        return [
            ast.For(
                target=_vstore("VAR_5"),
                iter=ast.Call(func=_vload("range"), args=[_len_call("VAR_0")], keywords=[]),
                body=[make_hole_stmt()],
                orelse=[],
            ),
            make_hole_stmt(),
        ]
    if rule_id == AlgoRuleID.STMT_FOR_VAR5_RANGE_LEN0_M1:
        return [
            ast.For(
                target=_vstore("VAR_5"),
                iter=ast.Call(
                    func=_vload("range"),
                    args=[ast.BinOp(left=_len_call("VAR_0"), op=ast.Sub(), right=ast.Constant(1))],
                    keywords=[],
                ),
                body=[make_hole_stmt()],
                orelse=[],
            ),
            make_hole_stmt(),
        ]
    if rule_id == AlgoRuleID.STMT_FOR_VAR5_RANGE_MIN_LEN:
        return [
            ast.For(
                target=_vstore("VAR_5"),
                iter=ast.Call(
                    func=_vload("range"),
                    args=[
                        ast.Call(
                            func=_vload("min"),
                            args=[_len_call("VAR_0"), _len_call("VAR_1")],
                            keywords=[],
                        )
                    ],
                    keywords=[],
                ),
                body=[make_hole_stmt()],
                orelse=[],
            ),
            make_hole_stmt(),
        ]
    if rule_id == AlgoRuleID.STMT_FOR_VAR6_RANGE_V5P1:
        return [
            ast.For(
                target=_vstore("VAR_6"),
                iter=ast.Call(
                    func=_vload("range"),
                    args=[
                        ast.BinOp(left=_vload("VAR_5"), op=ast.Add(), right=ast.Constant(1)),
                        _len_call("VAR_0"),
                    ],
                    keywords=[],
                ),
                body=[make_hole_stmt()],
                orelse=[],
            ),
            make_hole_stmt(),
        ]
    if rule_id == AlgoRuleID.STMT_FOR_VAR6_RANGE_LEN1:
        return [
            ast.For(
                target=_vstore("VAR_6"),
                iter=ast.Call(func=_vload("range"), args=[_len_call("VAR_1")], keywords=[]),
                body=[make_hole_stmt()],
                orelse=[],
            ),
            make_hole_stmt(),
        ]

    if rule_id == AlgoRuleID.STMT_IF_GUARD:
        return [
            ast.If(test=make_hole_expr(HOLE_BOOL), body=[make_hole_stmt()], orelse=[]),
            make_hole_stmt(),
        ]
    if rule_id == AlgoRuleID.STMT_IF_ELSE:
        return [
            ast.If(
                test=make_hole_expr(HOLE_BOOL),
                body=[make_hole_stmt()],
                orelse=[make_hole_stmt()],
            ),
            make_hole_stmt(),
        ]
    if rule_id == AlgoRuleID.STMT_BREAK:
        return [ast.Break()]
    if rule_id == AlgoRuleID.STMT_CLOSE:
        return None
    raise ValueError(f"Unsupported statement rule: {rule_id!r}")


def _build_expr_expansion(rule_id: AlgoRuleID) -> ast.expr:
    if rule_id == AlgoRuleID.EXPR_VAR_0:
        return _vload("VAR_0")
    if rule_id == AlgoRuleID.EXPR_VAR_1:
        return _vload("VAR_1")
    if rule_id == AlgoRuleID.EXPR_VAR_2:
        return _vload("VAR_2")
    if rule_id == AlgoRuleID.EXPR_VAR_3:
        return _vload("VAR_3")
    if rule_id == AlgoRuleID.EXPR_VAR_4:
        return _vload("VAR_4")
    if rule_id == AlgoRuleID.EXPR_VAR_5:
        return _vload("VAR_5")
    if rule_id == AlgoRuleID.EXPR_VAR_6:
        return _vload("VAR_6")

    if rule_id == AlgoRuleID.EXPR_INT_0:
        return ast.Constant(0)
    if rule_id == AlgoRuleID.EXPR_INT_1:
        return ast.Constant(1)
    if rule_id == AlgoRuleID.EXPR_INT_2:
        return ast.Constant(2)
    if rule_id == AlgoRuleID.EXPR_INT_NEG1:
        return ast.Constant(-1)
    if rule_id == AlgoRuleID.EXPR_CONST_0:
        return _vload(CONST_0_NAME)
    if rule_id == AlgoRuleID.EXPR_CONST_1:
        return _vload(CONST_1_NAME)

    if rule_id == AlgoRuleID.EXPR_SUBSCRIPT_VAR0_VAR5:
        return ast.Subscript(value=_vload("VAR_0"), slice=_vload("VAR_5"), ctx=ast.Load())
    if rule_id == AlgoRuleID.EXPR_SUBSCRIPT_VAR0_VAR6:
        return ast.Subscript(value=_vload("VAR_0"), slice=_vload("VAR_6"), ctx=ast.Load())
    if rule_id == AlgoRuleID.EXPR_SUBSCRIPT_VAR0_VAR5P1:
        return ast.Subscript(
            value=_vload("VAR_0"),
            slice=ast.BinOp(left=_vload("VAR_5"), op=ast.Add(), right=ast.Constant(1)),
            ctx=ast.Load(),
        )
    if rule_id == AlgoRuleID.EXPR_SUBSCRIPT_VAR1_VAR5:
        return ast.Subscript(value=_vload("VAR_1"), slice=_vload("VAR_5"), ctx=ast.Load())
    if rule_id == AlgoRuleID.EXPR_SUBSCRIPT_VAR1_VAR6:
        return ast.Subscript(value=_vload("VAR_1"), slice=_vload("VAR_6"), ctx=ast.Load())
    if rule_id == AlgoRuleID.EXPR_DICT_SUBSCRIPT_VAR3:
        return ast.Subscript(value=_vload("VAR_3"), slice=make_hole_expr(), ctx=ast.Load())
    if rule_id == AlgoRuleID.EXPR_DICT_GET_VAR3:
        return ast.Call(
            func=ast.Attribute(value=_vload("VAR_3"), attr="get", ctx=ast.Load()),
            args=[make_hole_expr(), ast.Constant(0)],
            keywords=[],
        )
    if rule_id == AlgoRuleID.EXPR_LEN_VAR0:
        return _len_call("VAR_0")
    if rule_id == AlgoRuleID.EXPR_LEN_VAR1:
        return _len_call("VAR_1")
    if rule_id == AlgoRuleID.EXPR_LIST_PAIR_V5_V6:
        return ast.List(elts=[_vload("VAR_5"), _vload("VAR_6")], ctx=ast.Load())
    if rule_id == AlgoRuleID.EXPR_ABS:
        return ast.Call(func=_vload("abs"), args=[make_hole_expr()], keywords=[])

    binop_map: dict[AlgoRuleID, ast.operator] = {
        AlgoRuleID.EXPR_BINOP_ADD: ast.Add(),
        AlgoRuleID.EXPR_BINOP_SUB: ast.Sub(),
        AlgoRuleID.EXPR_BINOP_MULT: ast.Mult(),
        AlgoRuleID.EXPR_BINOP_MOD: ast.Mod(),
        AlgoRuleID.EXPR_BINOP_FLOORDIV: ast.FloorDiv(),
    }
    if rule_id in binop_map:
        return ast.BinOp(left=make_hole_expr(), op=binop_map[rule_id], right=make_hole_expr())
    raise ValueError(f"Unsupported expression rule: {rule_id!r}")


def _build_bool_expansion(rule_id: AlgoRuleID) -> ast.expr:
    cmp_map: dict[AlgoRuleID, ast.cmpop] = {
        AlgoRuleID.BOOL_CMP_GT: ast.Gt(),
        AlgoRuleID.BOOL_CMP_LT: ast.Lt(),
        AlgoRuleID.BOOL_CMP_GTE: ast.GtE(),
        AlgoRuleID.BOOL_CMP_LTE: ast.LtE(),
        AlgoRuleID.BOOL_CMP_EQ: ast.Eq(),
        AlgoRuleID.BOOL_CMP_NEQ: ast.NotEq(),
    }
    if rule_id in cmp_map:
        return ast.Compare(
            left=make_hole_expr(),
            ops=[cmp_map[rule_id]],
            comparators=[make_hole_expr()],
        )
    if rule_id == AlgoRuleID.BOOL_IN_VAR3:
        return ast.Compare(
            left=make_hole_expr(),
            ops=[ast.In()],
            comparators=[_vload("VAR_3")],
        )
    if rule_id == AlgoRuleID.BOOL_NOT_IN_VAR3:
        return ast.Compare(
            left=make_hole_expr(),
            ops=[ast.NotIn()],
            comparators=[_vload("VAR_3")],
        )
    if rule_id == AlgoRuleID.BOOL_AND:
        return ast.BoolOp(
            op=ast.And(),
            values=[make_hole_expr(HOLE_BOOL), make_hole_expr(HOLE_BOOL)],
        )
    if rule_id == AlgoRuleID.BOOL_OR:
        return ast.BoolOp(
            op=ast.Or(),
            values=[make_hole_expr(HOLE_BOOL), make_hole_expr(HOLE_BOOL)],
        )
    raise ValueError(f"Unsupported boolean rule: {rule_id!r}")


def _locate_stmt_block(block_owner: ast.AST, child_idx: int) -> tuple[list[ast.stmt], int]:
    if isinstance(block_owner, ast.Module):
        return block_owner.body, child_idx
    if isinstance(block_owner, ast.FunctionDef):
        offset = len(block_owner.args.args)
        if child_idx < offset:
            raise ValueError("Cannot expand FunctionDef argument slot as a statement")
        return block_owner.body, child_idx - offset
    if isinstance(block_owner, (ast.If, ast.While)):
        body_len = len(block_owner.body)
        if 1 <= child_idx <= body_len:
            return block_owner.body, child_idx - 1
        return block_owner.orelse, child_idx - 1 - body_len
    if isinstance(block_owner, ast.For):
        body_len = len(block_owner.body)
        if 2 <= child_idx < 2 + body_len:
            return block_owner.body, child_idx - 2
        return block_owner.orelse, child_idx - 2 - body_len
    raise ValueError(f"Node {type(block_owner).__name__} does not own a statement block")


def _replace_expr_in_parent(parent: ast.AST, child_idx: int, new_expr: ast.expr) -> None:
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

    raise ValueError(f"Cannot replace child index {child_idx} on {type(parent).__name__}")


def _analyze_scope(tree: ast.AST, hole_path: tuple[int, ...]) -> dict[str, object]:
    in_var5_loop = False
    in_var6_loop = False
    for k in range(1, len(hole_path)):
        node = resolve_ast_node(tree, hole_path[:k])
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            if node.target.id == "VAR_5":
                in_var5_loop = True
            elif node.target.id == "VAR_6":
                in_var6_loop = True

    direct_parent_is_for = False
    if len(hole_path) >= 2:
        parent_expr = resolve_ast_node(tree, hole_path[:-1])
        if isinstance(parent_expr, ast.Expr):
            block_owner = resolve_ast_node(tree, hole_path[:-2])
            if isinstance(block_owner, ast.For):
                direct_parent_is_for = True

    var3_kind: str | None = None
    var4_init = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "VAR_3":
                    if isinstance(node.value, ast.Dict):
                        var3_kind = "dict"
                    elif isinstance(node.value, ast.List):
                        var3_kind = "list"
                    elif var3_kind is None:
                        var3_kind = "scalar"
                elif isinstance(tgt, ast.Name) and tgt.id == "VAR_4":
                    var4_init = True

    return {
        "in_var5_loop": in_var5_loop,
        "in_var6_loop": in_var6_loop,
        "in_any_loop": in_var5_loop or in_var6_loop,
        "direct_parent_is_for": direct_parent_is_for,
        "var3_kind": var3_kind,
        "var4_init": var4_init,
    }


def get_legal_algo_actions(
    tree: ast.AST,
    arity: int = 1,
    arg_types: Sequence[str] = ("list[int]",),
    has_constants: int | tuple[bool, bool] = 0,
    max_depth: int = 14,
) -> list[tuple[tuple[int, ...], AlgoRuleID]]:
    """Return scope- and type-aware legal (node_path, AlgoRuleID) pairs for leftmost hole."""
    holes = find_holes(tree)
    if not holes:
        return []
    hole_path, hole_token = holes[0]
    if len(hole_path) >= max_depth:
        return []

    if isinstance(has_constants, tuple):
        has_c0, has_c1 = bool(has_constants[0]), bool(has_constants[1])
    else:
        n_c = int(has_constants)
        has_c0, has_c1 = n_c >= 1, n_c >= 2

    scope = _analyze_scope(tree, hole_path)
    in_v5 = bool(scope["in_var5_loop"])
    in_v6 = bool(scope["in_var6_loop"])
    in_loop = bool(scope["in_any_loop"])
    direct_parent_is_for = bool(scope["direct_parent_is_for"])
    v3_kind = scope["var3_kind"]
    v4_init = bool(scope["var4_init"])

    raw_rules = _HOLE_TOKEN_TO_RULES.get(hole_token, ())
    allowed: list[tuple[tuple[int, ...], AlgoRuleID]] = []

    for rid in raw_rules:
        # Disallow unconditional return directly inside a `for` loop body
        # (early returns remain legal inside `if`/`else` guards within loops).
        if direct_parent_is_for and rid in (
            AlgoRuleID.STMT_RETURN_EXPR,
            AlgoRuleID.STMT_RETURN_TRUE,
            AlgoRuleID.STMT_RETURN_FALSE,
            AlgoRuleID.STMT_RETURN_EMPTY_LIST,
            AlgoRuleID.STMT_RETURN_EMPTY_DICT,
            AlgoRuleID.STMT_RETURN_NEG1,
        ):
            continue

        # Arity masking
        if arity < 2 and rid in (
            AlgoRuleID.EXPR_VAR_1,
            AlgoRuleID.EXPR_LEN_VAR1,
            AlgoRuleID.EXPR_SUBSCRIPT_VAR1_VAR5,
            AlgoRuleID.EXPR_SUBSCRIPT_VAR1_VAR6,
            AlgoRuleID.STMT_FOR_VAR5_RANGE_MIN_LEN,
            AlgoRuleID.STMT_FOR_VAR6_RANGE_LEN1,
        ):
            continue
        if arity < 3 and rid == AlgoRuleID.EXPR_VAR_2:
            continue

        # Loop / scope masking
        if not in_loop and rid == AlgoRuleID.STMT_BREAK:
            continue
        if not in_v5 and rid in (
            AlgoRuleID.EXPR_VAR_5,
            AlgoRuleID.EXPR_SUBSCRIPT_VAR0_VAR5,
            AlgoRuleID.EXPR_SUBSCRIPT_VAR0_VAR5P1,
            AlgoRuleID.EXPR_SUBSCRIPT_VAR1_VAR5,
            AlgoRuleID.STMT_FOR_VAR6_RANGE_V5P1,
            AlgoRuleID.STMT_DICT_INC_VAR3,
        ):
            continue
        if not in_v6 and rid in (
            AlgoRuleID.EXPR_VAR_6,
            AlgoRuleID.EXPR_SUBSCRIPT_VAR0_VAR6,
            AlgoRuleID.EXPR_SUBSCRIPT_VAR1_VAR6,
            AlgoRuleID.EXPR_LIST_PAIR_V5_V6,
        ):
            continue
        if in_v5 and rid in (
            AlgoRuleID.STMT_FOR_VAR5_ELEM,
            AlgoRuleID.STMT_FOR_VAR5_RANGE_LEN0,
            AlgoRuleID.STMT_FOR_VAR5_RANGE_LEN0_M1,
            AlgoRuleID.STMT_FOR_VAR5_RANGE_MIN_LEN,
        ):
            continue
        if in_v6 and rid in (
            AlgoRuleID.STMT_FOR_VAR6_RANGE_V5P1,
            AlgoRuleID.STMT_FOR_VAR6_RANGE_LEN1,
        ):
            continue

        # Constant slot masking
        if not has_c0 and rid == AlgoRuleID.EXPR_CONST_0:
            continue
        if not has_c1 and rid == AlgoRuleID.EXPR_CONST_1:
            continue

        # Container/type masking for VAR_3 and VAR_4
        if rid in (
            AlgoRuleID.STMT_DICT_SET_VAR3,
            AlgoRuleID.STMT_DICT_INC_VAR3,
            AlgoRuleID.EXPR_DICT_SUBSCRIPT_VAR3,
            AlgoRuleID.EXPR_DICT_GET_VAR3,
        ) and v3_kind != "dict":
            continue
        if rid in (AlgoRuleID.BOOL_IN_VAR3, AlgoRuleID.BOOL_NOT_IN_VAR3) and v3_kind not in (
            "dict",
            "list",
        ):
            continue
        if rid == AlgoRuleID.STMT_APPEND_VAR3 and v3_kind != "list":
            continue
        if rid in (
            AlgoRuleID.EXPR_VAR_3,
            AlgoRuleID.STMT_ASSIGN_VAR3_EXPR,
            AlgoRuleID.STMT_AUG_ADD_VAR3,
        ) and v3_kind is None:
            continue
        if rid in (
            AlgoRuleID.EXPR_VAR_4,
            AlgoRuleID.STMT_ASSIGN_VAR4_EXPR,
            AlgoRuleID.STMT_AUG_ADD_VAR4,
        ) and not v4_init:
            continue

        # Avoid double-initializing VAR_3 / VAR_4 in the same function
        if v3_kind is not None and rid in (
            AlgoRuleID.STMT_INIT_VAR3_ZERO,
            AlgoRuleID.STMT_INIT_VAR3_EMPTY_LIST,
            AlgoRuleID.STMT_INIT_VAR3_EMPTY_DICT,
            AlgoRuleID.STMT_INIT_VAR3_FIRST,
            AlgoRuleID.STMT_INIT_VAR3_TRUE,
            AlgoRuleID.STMT_INIT_VAR3_FALSE,
        ):
            continue
        if v4_init and rid in (
            AlgoRuleID.STMT_INIT_VAR4_ZERO,
            AlgoRuleID.STMT_INIT_VAR4_EMPTY_LIST,
            AlgoRuleID.STMT_INIT_VAR4_NEG1,
        ):
            continue

        allowed.append((hole_path, rid))

    return allowed


def apply_algo_rule(
    tree: ast.AST,
    node_path: tuple[int, ...],
    rule_id: AlgoRuleID | int,
) -> ast.AST:
    """Purely apply AlgoRuleID at node_path and return a new repaired ast.AST."""
    rid = AlgoRuleID(int(rule_id))
    cloned = copy.deepcopy(tree)
    target = resolve_ast_node(cloned, node_path)

    if not isinstance(target, ast.Name):
        raise ValueError(
            f"Target at {node_path} is {type(target).__name__}, expected hole ast.Name"
        )

    if target.id == HOLE_STMT:
        if rid not in STMT_RULES:
            raise ValueError(f"Rule {rid.name} is invalid for {HOLE_STMT}")
        parent_expr = resolve_ast_node(cloned, node_path[:-1])
        if not isinstance(parent_expr, ast.Expr):
            raise ValueError(f"Expected ast.Expr wrapper for {HOLE_STMT}")
        block_owner = resolve_ast_node(cloned, node_path[:-2])
        block, block_idx = _locate_stmt_block(block_owner, node_path[-2])
        stmts = _build_stmt_expansion(rid)
        if stmts is None:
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
        parent = resolve_ast_node(cloned, node_path[:-1])
        _replace_expr_in_parent(parent, node_path[-1], _build_expr_expansion(rid))
        return ast.fix_missing_locations(cloned)

    if target.id == HOLE_BOOL:
        if rid not in BOOL_RULES:
            raise ValueError(f"Rule {rid.name} is invalid for {HOLE_BOOL}")
        parent = resolve_ast_node(cloned, node_path[:-1])
        _replace_expr_in_parent(parent, node_path[-1], _build_bool_expansion(rid))
        return ast.fix_missing_locations(cloned)

    raise ValueError(f"Node at {node_path} is not a recognized hole: {target.id!r}")
