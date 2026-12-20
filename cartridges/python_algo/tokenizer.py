"""Deterministic Python algorithm AST + multi-arg/typed I/O prefix tokenizer.

Zero PyTorch imports allowed in cartridges/.
"""

from __future__ import annotations

import ast
from typing import Any, Mapping, Sequence

from cartridges.base import EncodedTree

PAD_TOKEN = "<PAD>"
CLS_TOKEN = "<CLS>"
SEP_TOKEN = "<SEP>"
UNK_TOKEN = "<UNK>"
IO_PAIR_TOKEN = "<IO_PAIR>"
IN_TOKEN = "<IN>"
OUT_TOKEN = "<OUT>"
ARG_SEP_TOKEN = "<ARG_SEP>"
LIST_START_TOKEN = "<LIST_START>"
LIST_END_TOKEN = "<LIST_END>"
DICT_START_TOKEN = "<DICT_START>"
DICT_END_TOKEN = "<DICT_END>"
KV_SEP_TOKEN = "<KV_SEP>"
NONE_TOKEN = "<NONE>"
TRUE_TOKEN = "<TRUE>"
FALSE_TOKEN = "<FALSE>"

TYPE_LIST_INT_TOKEN = "<TYPE_LIST_INT>"
TYPE_INT_TOKEN = "<TYPE_INT>"
TYPE_BOOL_TOKEN = "<TYPE_BOOL>"
TYPE_DICT_TOKEN = "<TYPE_DICT>"

HOLE_STMT_TOKEN = "<HOLE_STMT>"
HOLE_EXPR_TOKEN = "<HOLE_EXPR>"
HOLE_BOOL_TOKEN = "<HOLE_BOOL>"

HOLE_STMT = "__HOLE_STMT__"
HOLE_EXPR = "__HOLE_EXPR__"
HOLE_BOOL = "__HOLE_BOOL__"
CONST_0_NAME = "__CONST_0__"
CONST_1_NAME = "__CONST_1__"

HOLE_NAME_TO_TOKEN: Mapping[str, str] = {
    HOLE_STMT: HOLE_STMT_TOKEN,
    HOLE_EXPR: HOLE_EXPR_TOKEN,
    HOLE_BOOL: HOLE_BOOL_TOKEN,
}

TYPE_NAME_TO_TOKEN: Mapping[str, str] = {
    "list[int]": TYPE_LIST_INT_TOKEN,
    "list": TYPE_LIST_INT_TOKEN,
    "int": TYPE_INT_TOKEN,
    "bool": TYPE_BOOL_TOKEN,
    "dict[int, int]": TYPE_DICT_TOKEN,
    "dict[int,int]": TYPE_DICT_TOKEN,
    "dict": TYPE_DICT_TOKEN,
}

SPECIAL_IO_TOKENS: tuple[str, ...] = (
    PAD_TOKEN,
    CLS_TOKEN,
    SEP_TOKEN,
    UNK_TOKEN,
    IO_PAIR_TOKEN,
    IN_TOKEN,
    OUT_TOKEN,
    ARG_SEP_TOKEN,
    LIST_START_TOKEN,
    LIST_END_TOKEN,
    DICT_START_TOKEN,
    DICT_END_TOKEN,
    KV_SEP_TOKEN,
    NONE_TOKEN,
    TRUE_TOKEN,
    FALSE_TOKEN,
)

TYPE_HEADER_TOKENS: tuple[str, ...] = (
    TYPE_LIST_INT_TOKEN,
    TYPE_INT_TOKEN,
    TYPE_BOOL_TOKEN,
    TYPE_DICT_TOKEN,
)

HOLE_TOKENS: tuple[str, ...] = (
    HOLE_STMT_TOKEN,
    HOLE_EXPR_TOKEN,
    HOLE_BOOL_TOKEN,
)

VAR_TOKENS: tuple[str, ...] = tuple(f"VAR_{i}" for i in range(8))

CONST_TOKENS: tuple[str, ...] = ("CONST_0", "CONST_1")

INT_TOKENS: tuple[str, ...] = (
    "INT_NEG1",
    "INT_0",
    "INT_1",
    "INT_2",
    "INT_3",
    "INT_4",
    "INT_5",
    "INT_6",
    "INT_7",
    "INT_8",
    "INT_9",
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
    6: "INT_6",
    7: "INT_7",
    8: "INT_8",
    9: "INT_9",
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
    "Break",
    "Continue",
    "Pass",
    "Expr",
    "Call",
    "Attribute",
    "Subscript",
    "Slice",
    "BinOp",
    "UnaryOp",
    "BoolOp",
    "Compare",
    "List",
    "Dict",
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
    "In",
    "NotIn",
    "len",
    "range",
    "min",
    "max",
    "abs",
    "sum",
    "append",
    "get",
)

_BUILTIN_NAME_SET: frozenset[str] = frozenset(
    {"len", "range", "min", "max", "abs", "sum"}
)
_ATTR_NAME_SET: frozenset[str] = frozenset({"append", "get"})
_VAR_NAME_SET: frozenset[str] = frozenset(VAR_TOKENS)
_CONST_NAME_TO_TOKEN: Mapping[str, str] = {
    CONST_0_NAME: "CONST_0",
    CONST_1_NAME: "CONST_1",
    "CONST_0": "CONST_0",
    "CONST_1": "CONST_1",
}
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
        "Break",
        "Continue",
        "Pass",
        "Expr",
        "Call",
        "Attribute",
        "Subscript",
        "Slice",
        "BinOp",
        "UnaryOp",
        "BoolOp",
        "Compare",
        "List",
        "Dict",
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
        "In",
        "NotIn",
    }
)


class AlgoVocab:
    """Deterministic vocabulary for multi-arg algorithmic Python AST synthesis."""

    def __init__(self) -> None:
        self.tokens: tuple[str, ...] = (
            SPECIAL_IO_TOKENS
            + TYPE_HEADER_TOKENS
            + HOLE_TOKENS
            + VAR_TOKENS
            + CONST_TOKENS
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

    def encode_scalar(self, value: Any) -> str:
        if value is None:
            return NONE_TOKEN
        if isinstance(value, bool):
            return TRUE_TOKEN if value else FALSE_TOKEN
        if isinstance(value, int):
            return INT_VALUE_TO_TOKEN.get(value, "INT_OTHER")
        return UNK_TOKEN


ALGO_VOCAB = AlgoVocab()


def make_hole_expr(hole_name: str = HOLE_EXPR) -> ast.Name:
    """Create a sentinel ast.Name node representing an expression or boolean hole."""
    if hole_name not in HOLE_NAME_TO_TOKEN:
        raise ValueError(f"Unknown hole sentinel: {hole_name!r}")
    return ast.Name(id=hole_name, ctx=ast.Load())


def make_hole_stmt(hole_name: str = HOLE_STMT) -> ast.Expr:
    """Create a sentinel ast.Expr(ast.Name(...)) node for statement position."""
    return ast.Expr(value=make_hole_expr(hole_name))


def make_initial_algo_ast(arity: int = 1) -> ast.Module:
    """Return initial partial AST: def solve(VAR_0, ...): __HOLE_STMT__ (arity 1..3)."""
    if arity not in (1, 2, 3):
        raise ValueError(f"arity must be 1, 2, or 3, got {arity}")
    args = [ast.arg(arg=f"VAR_{i}") for i in range(arity)]
    mod = ast.Module(
        body=[
            ast.FunctionDef(
                name="solve",
                args=ast.arguments(
                    posonlyargs=[],
                    args=args,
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
    """Return deterministic ordered child AST nodes for paths and tree encoding."""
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
    if isinstance(node, ast.Dict):
        children: list[ast.AST] = []
        for k, v in zip(node.keys, node.values):
            if k is not None:
                children.append(k)
            children.append(v)
        return children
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


def ast_node_to_token(node: ast.AST, vocab: AlgoVocab = ALGO_VOCAB) -> str:
    """Map a single Python AST node to its AlgoVocab token string."""
    if isinstance(node, ast.Name):
        if node.id in HOLE_NAME_TO_TOKEN:
            return HOLE_NAME_TO_TOKEN[node.id]
        if node.id in _CONST_NAME_TO_TOKEN:
            return _CONST_NAME_TO_TOKEN[node.id]
        if node.id in _VAR_NAME_SET or node.id in _BUILTIN_NAME_SET:
            return node.id
        return UNK_TOKEN
    if isinstance(node, ast.arg):
        return node.arg if node.arg in _VAR_NAME_SET else UNK_TOKEN
    if isinstance(node, ast.Attribute):
        return node.attr if node.attr in _ATTR_NAME_SET else UNK_TOKEN
    if isinstance(node, ast.Constant):
        return vocab.encode_scalar(node.value)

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


def _type_to_token(type_str: str) -> str:
    normalized = type_str.strip().lower().replace(" ", "")
    for key, tok in TYPE_NAME_TO_TOKEN.items():
        if normalized == key.lower().replace(" ", ""):
            return tok
    return TYPE_INT_TOKEN


def encode_algo_state_with_paths(
    io_examples: Sequence[tuple[Sequence[Any], Any]],
    partial_ast: ast.AST,
    arg_types: Sequence[str] = ("list[int]",),
    return_type: str = "int",
    constants: Sequence[int] = (),
    max_seq_len: int = 384,
    max_list_items: int = 8,
    max_dict_items: int = 8,
    vocab: AlgoVocab = ALGO_VOCAB,
) -> tuple[list[int], list[int], list[int], dict[tuple[int, ...], int]]:
    """Encode [<CLS>] + type header + constants + I/O pairs + [<SEP>] + partial_ast.

    Dynamically caps the number of serialized I/O pairs so total length <= max_seq_len.
    """
    ast_tokens: list[int] = []
    ast_depths: list[int] = []
    ast_parents: list[int] = []
    ast_rel_paths: dict[tuple[int, ...], int] = {}

    def _emit_ast(node: ast.AST, depth: int, parent_idx: int, path: tuple[int, ...]) -> None:
        pos = len(ast_tokens)
        ast_tokens.append(vocab.token_to_id(ast_node_to_token(node, vocab=vocab)))
        ast_depths.append(depth)
        ast_parents.append(parent_idx)
        ast_rel_paths[path] = pos
        for child_idx, child in enumerate(iter_ast_children(node)):
            _emit_ast(child, depth + 1, pos, path + (child_idx,))

    _emit_ast(partial_ast, 1, -1, ())

    header_tokens: list[int] = [vocab.cls_id]
    header_depths: list[int] = [0]
    header_parents: list[int] = [-1]

    def _emit_header(tok: str, depth: int, parent: int) -> int:
        pos = len(header_tokens)
        header_tokens.append(vocab.token_to_id(tok))
        header_depths.append(depth)
        header_parents.append(parent)
        return pos

    for at in arg_types:
        _emit_header(_type_to_token(at), 1, 0)
    _emit_header(_type_to_token(return_type), 1, 0)

    for idx, cval in enumerate(constants[:2]):
        cpos = _emit_header(f"CONST_{idx}", 1, 0)
        _emit_header(vocab.encode_scalar(int(cval)), 2, cpos)

    def _serialize_io_pair(inputs: Sequence[Any], output: Any, base_pos: int) -> tuple[list[int], list[int], list[int]]:
        tids: list[int] = []
        deps: list[int] = []
        pars: list[int] = []

        def _e(tok: str, depth: int, parent: int) -> int:
            pos = base_pos + len(tids)
            tids.append(vocab.token_to_id(tok))
            deps.append(depth)
            pars.append(parent)
            return pos

        def _e_val(val: Any, depth: int, parent: int) -> None:
            if isinstance(val, (list, tuple)):
                lp = _e(LIST_START_TOKEN, depth, parent)
                for item in val[:max_list_items]:
                    _e_val(item, depth + 1, lp)
                _e(LIST_END_TOKEN, depth + 1, lp)
            elif isinstance(val, Mapping):
                dp = _e(DICT_START_TOKEN, depth, parent)
                for k, v in list(val.items())[:max_dict_items]:
                    _e_val(k, depth + 1, dp)
                    _e(KV_SEP_TOKEN, depth + 1, dp)
                    _e_val(v, depth + 1, dp)
                _e(DICT_END_TOKEN, depth + 1, dp)
            else:
                _e(vocab.encode_scalar(val), depth, parent)

        io_pos = _e(IO_PAIR_TOKEN, 1, 0)
        in_pos = _e(IN_TOKEN, 2, io_pos)
        for arg_idx, arg in enumerate(inputs):
            if arg_idx > 0:
                _e(ARG_SEP_TOKEN, 3, in_pos)
            _e_val(arg, 3, in_pos)
        out_pos = _e(OUT_TOKEN, 2, io_pos)
        _e_val(output, 3, out_pos)
        return tids, deps, pars

    token_ids = list(header_tokens)
    depths = list(header_depths)
    parent_indices = list(header_parents)

    # Reserve room for <SEP> + partial AST
    reserved = 1 + len(ast_tokens)
    for inputs, output in io_examples:
        p_tids, p_deps, p_pars = _serialize_io_pair(inputs, output, len(token_ids))
        if len(token_ids) + len(p_tids) + reserved > max_seq_len:
            break
        token_ids.extend(p_tids)
        depths.extend(p_deps)
        parent_indices.extend(p_pars)

    # Append <SEP>
    token_ids.append(vocab.sep_id)
    depths.append(1)
    parent_indices.append(0)

    # Append partial AST with shifted parent indices
    ast_offset = len(token_ids)
    token_ids.extend(ast_tokens)
    depths.extend(ast_depths)
    parent_indices.extend([0 if p == -1 else p + ast_offset for p in ast_parents])
    path_to_pos = {path: rel + ast_offset for path, rel in ast_rel_paths.items()}

    if len(token_ids) > max_seq_len:
        raise ValueError(
            f"Encoded algo state length {len(token_ids)} exceeds max_seq_len {max_seq_len}"
        )

    return token_ids, depths, parent_indices, path_to_pos


def encode_algo_state(
    io_examples: Sequence[tuple[Sequence[Any], Any]],
    partial_ast: ast.AST,
    arg_types: Sequence[str] = ("list[int]",),
    return_type: str = "int",
    constants: Sequence[int] = (),
    max_seq_len: int = 384,
) -> EncodedTree:
    """Encode an algorithmic synthesis state into an immutable EncodedTree."""
    tids, deps, parents, _ = encode_algo_state_with_paths(
        io_examples=io_examples,
        partial_ast=partial_ast,
        arg_types=arg_types,
        return_type=return_type,
        constants=constants,
        max_seq_len=max_seq_len,
    )
    return EncodedTree(
        tokens=tuple(tids),
        depths=tuple(deps),
        parent_indices=tuple(parents),
    )
