"""Deterministic Python AST + I/O example prefix tokenizer for Quintessa v3.

Zero PyTorch imports allowed in env_code/.
"""

from __future__ import annotations

import ast
from typing import Any, Mapping, Sequence

PAD_TOKEN = "<PAD>"
CLS_TOKEN = "<CLS>"
SEP_TOKEN = "<SEP>"
UNK_TOKEN = "<UNK>"
IO_PAIR_TOKEN = "<IO_PAIR>"
IN_TOKEN = "<IN>"
OUT_TOKEN = "<OUT>"
LIST_START_TOKEN = "<LIST_START>"
LIST_END_TOKEN = "<LIST_END>"
NONE_TOKEN = "<NONE>"
TRUE_TOKEN = "<TRUE>"
FALSE_TOKEN = "<FALSE>"

HOLE_STMT_TOKEN = "<HOLE_STMT>"
HOLE_EXPR_TOKEN = "<HOLE_EXPR>"
HOLE_BOOL_TOKEN = "<HOLE_BOOL>"
HOLE_OP_TOKEN = "<HOLE_OP>"

HOLE_STMT = "__HOLE_STMT__"
HOLE_EXPR = "__HOLE_EXPR__"
HOLE_BOOL = "__HOLE_BOOL__"
HOLE_OP = "__HOLE_OP__"

HOLE_NAME_TO_TOKEN: Mapping[str, str] = {
    HOLE_STMT: HOLE_STMT_TOKEN,
    HOLE_EXPR: HOLE_EXPR_TOKEN,
    HOLE_BOOL: HOLE_BOOL_TOKEN,
    HOLE_OP: HOLE_OP_TOKEN,
}

SPECIAL_IO_TOKENS: tuple[str, ...] = (
    PAD_TOKEN,
    CLS_TOKEN,
    SEP_TOKEN,
    UNK_TOKEN,
    IO_PAIR_TOKEN,
    IN_TOKEN,
    OUT_TOKEN,
    LIST_START_TOKEN,
    LIST_END_TOKEN,
    NONE_TOKEN,
    TRUE_TOKEN,
    FALSE_TOKEN,
)

HOLE_TOKENS: tuple[str, ...] = (
    HOLE_STMT_TOKEN,
    HOLE_EXPR_TOKEN,
    HOLE_BOOL_TOKEN,
    HOLE_OP_TOKEN,
)

VAR_TOKENS: tuple[str, ...] = tuple(f"VAR_{i}" for i in range(8))

INT_TOKENS: tuple[str, ...] = (
    "INT_NEG1",
    "INT_0",
    "INT_1",
    "INT_2",
    "INT_3",
    "INT_4",
    "INT_5",
    "INT_10",
    "INT_OTHER",
)

INT_VALUE_TO_TOKEN: Mapping[int, str] = {
    -1: "INT_NEG1",
    0: "INT_0",
    1: "INT_1",
    2: "INT_2",
    3: "INT_3",
    4: "INT_4",
    5: "INT_5",
    10: "INT_10",
}

AST_NODE_OP_TOKENS: tuple[str, ...] = (
    "Module",
    "FunctionDef",
    "Return",
    "Assign",
    "AugAssign",
    "If",
    "For",
    "While",
    "Expr",
    "Call",
    "Subscript",
    "Slice",
    "BinOp",
    "UnaryOp",
    "BoolOp",
    "Compare",
    "List",
    "Add",
    "Sub",
    "Mult",
    "FloorDiv",
    "Mod",
    "USub",
    "Not",
    "And",
    "Or",
    "Eq",
    "NotEq",
    "Lt",
    "LtE",
    "Gt",
    "GtE",
    "len",
    "range",
    "min",
    "max",
    "abs",
    "sum",
    "append",
)

_BUILTIN_NAME_SET: frozenset[str] = frozenset(
    {"len", "range", "min", "max", "abs", "sum"}
)
_VAR_NAME_SET: frozenset[str] = frozenset(VAR_TOKENS)
_AST_TYPE_TOKEN_NAMES: frozenset[str] = frozenset(
    {
        "Module",
        "FunctionDef",
        "Return",
        "Assign",
        "AugAssign",
        "If",
        "For",
        "While",
        "Expr",
        "Call",
        "Subscript",
        "Slice",
        "BinOp",
        "UnaryOp",
        "BoolOp",
        "Compare",
        "List",
        "Add",
        "Sub",
        "Mult",
        "FloorDiv",
        "Mod",
        "USub",
        "Not",
        "And",
        "Or",
        "Eq",
        "NotEq",
        "Lt",
        "LtE",
        "Gt",
        "GtE",
    }
)


class CodeVocab:
    """Deterministic vocabulary for Python AST synthesis states and I/O examples."""

    def __init__(self) -> None:
        self.tokens: tuple[str, ...] = (
            SPECIAL_IO_TOKENS
            + HOLE_TOKENS
            + VAR_TOKENS
            + INT_TOKENS
            + AST_NODE_OP_TOKENS
        )
        self._token_to_id: dict[str, int] = {
            tok: idx for idx, tok in enumerate(self.tokens)
        }

    def __len__(self) -> int:
        return len(self.tokens)

    def __contains__(self, token: object) -> bool:
        return isinstance(token, str) and token in self._token_to_id

    @property
    def pad_id(self) -> int:
        return self._token_to_id[PAD_TOKEN]

    @property
    def cls_id(self) -> int:
        return self._token_to_id[CLS_TOKEN]

    @property
    def sep_id(self) -> int:
        return self._token_to_id[SEP_TOKEN]

    @property
    def unk_id(self) -> int:
        return self._token_to_id[UNK_TOKEN]

    def token_to_id(self, token: str) -> int:
        return self._token_to_id.get(token, self.unk_id)

    def id_to_token(self, token_id: int) -> str:
        idx = int(token_id)
        if 0 <= idx < len(self.tokens):
            return self.tokens[idx]
        raise IndexError(f"Token ID {token_id} out of range [0, {len(self.tokens)})")

    def encode_int(self, value: int) -> int:
        tok = INT_VALUE_TO_TOKEN.get(int(value), "INT_OTHER")
        return self._token_to_id[tok]

    def encode_scalar(self, value: Any) -> str:
        if value is None:
            return NONE_TOKEN
        if isinstance(value, bool):
            return TRUE_TOKEN if value else FALSE_TOKEN
        if isinstance(value, int):
            return INT_VALUE_TO_TOKEN.get(value, "INT_OTHER")
        return UNK_TOKEN


CODE_VOCAB = CodeVocab()


def make_hole_expr(hole_name: str = HOLE_EXPR) -> ast.Name:
    """Create a sentinel ast.Name node representing an expression/boolean/op hole."""
    if hole_name not in HOLE_NAME_TO_TOKEN:
        raise ValueError(f"Unknown hole sentinel: {hole_name!r}")
    return ast.Name(id=hole_name, ctx=ast.Load())


def make_hole_stmt(hole_name: str = HOLE_STMT) -> ast.Expr:
    """Create a sentinel ast.Expr(ast.Name(...)) node for statement position."""
    return ast.Expr(value=make_hole_expr(hole_name))


def make_initial_program_ast() -> ast.Module:
    """Return the initial partial program AST: def solve(VAR_0): __HOLE_STMT__."""
    mod = ast.Module(
        body=[
            ast.FunctionDef(
                name="solve",
                args=ast.arguments(
                    posonlyargs=[],
                    args=[ast.arg(arg="VAR_0")],
                    kwonlyargs=[],
                    kw_defaults=[],
                    defaults=[],
                ),
                body=[make_hole_stmt(HOLE_STMT)],
                decorator_list=[],
                type_params=[],
            )
        ],
        type_ignores=[],
    )
    return ast.fix_missing_locations(mod)


def iter_ast_children(node: ast.AST) -> list[ast.AST]:
    """Return deterministic ordered child AST nodes used for paths and serialization."""
    if isinstance(node, ast.Module):
        return list(node.body)
    if isinstance(node, ast.FunctionDef):
        return list(node.args.args) + list(node.body)
    if isinstance(node, ast.Return):
        return [node.value] if node.value is not None else []
    if isinstance(node, ast.Assign):
        return list(node.targets) + [node.value]
    if isinstance(node, ast.AugAssign):
        return [node.target, node.op, node.value]
    if isinstance(node, ast.If):
        return [node.test] + list(node.body) + list(node.orelse)
    if isinstance(node, ast.For):
        return [node.target, node.iter] + list(node.body) + list(node.orelse)
    if isinstance(node, ast.While):
        return [node.test] + list(node.body) + list(node.orelse)
    if isinstance(node, ast.Expr):
        return [node.value]
    if isinstance(node, ast.Call):
        return [node.func] + list(node.args)
    if isinstance(node, ast.Attribute):
        return [node.value]
    if isinstance(node, ast.Subscript):
        return [node.value, node.slice]
    if isinstance(node, ast.Slice):
        return [x for x in (node.lower, node.upper, node.step) if x is not None]
    if isinstance(node, ast.BinOp):
        return [node.left, node.op, node.right]
    if isinstance(node, ast.UnaryOp):
        return [node.op, node.operand]
    if isinstance(node, ast.BoolOp):
        return [node.op] + list(node.values)
    if isinstance(node, ast.Compare):
        return [node.left] + list(node.ops) + list(node.comparators)
    if isinstance(node, ast.List):
        return list(node.elts)
    return []


def resolve_ast_node(tree: ast.AST, node_path: tuple[int, ...]) -> ast.AST:
    """Resolve a deterministic DFS child-index path to an AST node."""
    cur = tree
    for idx in node_path:
        children = iter_ast_children(cur)
        if idx < 0 or idx >= len(children):
            raise IndexError(f"Invalid AST child index {idx} at path {node_path}")
        cur = children[idx]
    return cur


def ast_node_to_token(node: ast.AST, vocab: CodeVocab = CODE_VOCAB) -> str:
    """Map a single Python AST node to its CodeVocab token string."""
    if isinstance(node, ast.Name):
        if node.id in HOLE_NAME_TO_TOKEN:
            return HOLE_NAME_TO_TOKEN[node.id]
        if node.id in _VAR_NAME_SET or node.id in _BUILTIN_NAME_SET:
            return node.id
        return UNK_TOKEN
    if isinstance(node, ast.arg):
        return node.arg if node.arg in _VAR_NAME_SET else UNK_TOKEN
    if isinstance(node, ast.Attribute):
        return node.attr if node.attr == "append" else UNK_TOKEN
    if isinstance(node, ast.Constant):
        return vocab.encode_scalar(node.value)
    if isinstance(node, ast.Pass):
        return NONE_TOKEN

    type_name = type(node).__name__
    if type_name in _AST_TYPE_TOKEN_NAMES:
        return type_name
    return UNK_TOKEN


def find_holes(tree: ast.AST) -> list[tuple[tuple[int, ...], str]]:
    """Return all typed AST holes in deterministic DFS order as (node_path, hole_token)."""
    holes: list[tuple[tuple[int, ...], str]] = []

    def _visit(node: ast.AST, path: tuple[int, ...]) -> None:
        if isinstance(node, ast.Name) and node.id in HOLE_NAME_TO_TOKEN:
            holes.append((path, HOLE_NAME_TO_TOKEN[node.id]))
            return
        for idx, child in enumerate(iter_ast_children(node)):
            _visit(child, path + (idx,))

    _visit(tree, ())
    return holes


def has_holes(tree: ast.AST) -> bool:
    """Return True if tree contains any unfilled typed AST hole."""
    return len(find_holes(tree)) > 0


def encode_synthesis_state_with_paths(
    io_examples: Sequence[tuple[Sequence[Any], Any]],
    partial_ast: ast.AST,
    max_io_examples: int = 4,
    max_list_items: int = 8,
    vocab: CodeVocab = CODE_VOCAB,
) -> tuple[list[int], list[int], list[int], dict[tuple[int, ...], int]]:
    """Encode [<CLS>] + I/O examples + [<SEP>] + partial_ast, tracking AST path positions."""
    token_ids: list[int] = [vocab.cls_id]
    depths: list[int] = [0]
    parent_indices: list[int] = [-1]
    path_to_pos: dict[tuple[int, ...], int] = {}

    def _emit(tok: str, depth: int, parent_idx: int) -> int:
        pos = len(token_ids)
        token_ids.append(vocab.token_to_id(tok))
        depths.append(depth)
        parent_indices.append(parent_idx)
        return pos

    def _emit_io_value(val: Any, depth: int, parent_idx: int) -> None:
        if isinstance(val, (list, tuple)):
            list_pos = _emit(LIST_START_TOKEN, depth, parent_idx)
            for item in val[:max_list_items]:
                _emit_io_value(item, depth + 1, list_pos)
            _emit(LIST_END_TOKEN, depth + 1, list_pos)
            return
        _emit(vocab.encode_scalar(val), depth, parent_idx)

    for inputs, output in list(io_examples)[:max_io_examples]:
        io_pos = _emit(IO_PAIR_TOKEN, 1, 0)
        in_pos = _emit(IN_TOKEN, 2, io_pos)
        for arg in inputs:
            _emit_io_value(arg, 3, in_pos)
        out_pos = _emit(OUT_TOKEN, 2, io_pos)
        _emit_io_value(output, 3, out_pos)

    _emit(SEP_TOKEN, 1, 0)

    def _emit_ast(
        node: ast.AST,
        depth: int,
        parent_idx: int,
        path: tuple[int, ...],
    ) -> None:
        tok = ast_node_to_token(node, vocab=vocab)
        pos = _emit(tok, depth, parent_idx)
        path_to_pos[path] = pos
        for child_idx, child in enumerate(iter_ast_children(node)):
            _emit_ast(child, depth + 1, pos, path + (child_idx,))

    _emit_ast(partial_ast, 1, 0, ())
    return token_ids, depths, parent_indices, path_to_pos


def encode_synthesis_state(
    io_examples: list[tuple[tuple, object]],
    partial_ast: ast.AST,
    max_io_examples: int = 4,
    max_list_items: int = 8,
) -> tuple[list[int], list[int], list[int]]:
    """Encode I/O examples and partial AST into (token_ids, depths, parent_indices)."""
    token_ids, depths, parent_indices, _ = encode_synthesis_state_with_paths(
        io_examples=io_examples,
        partial_ast=partial_ast,
        max_io_examples=max_io_examples,
        max_list_items=max_list_items,
    )
    return token_ids, depths, parent_indices
