"""Deterministic SymPy AST prefix tokenizer for sym-reasoner.

Provides a PyTorch-free vocabulary and bidirectional prefix AST encoding/decoding
with per-token depth, parent index, and SymPy sub-expression path metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import sympy as sp

PAD_TOKEN = "<PAD>"
CLS_TOKEN = "<CLS>"
UNK_TOKEN = "<UNK>"
INT_POS_TOKEN = "<INT_POS>"
INT_NEG_TOKEN = "<INT_NEG>"

SPECIAL_TOKENS: tuple[str, ...] = (
    PAD_TOKEN,
    CLS_TOKEN,
    UNK_TOKEN,
    INT_POS_TOKEN,
    INT_NEG_TOKEN,
)

MIN_SMALL_INT = -10
MAX_SMALL_INT = 10
SMALL_INT_TOKENS: tuple[str, ...] = tuple(
    str(i) for i in range(MIN_SMALL_INT, MAX_SMALL_INT + 1)
)

SYMBOL_TOKENS: tuple[str, ...] = ("x", "p0", "p1")

OPERATOR_MAP: Mapping[type[sp.Basic], str] = {
    sp.Add: "Add",
    sp.Mul: "Mul",
    sp.Pow: "Pow",
    sp.Rational: "Rational",
    sp.Integral: "Integral",
    sp.Tuple: "Tuple",
    sp.sin: "sin",
    sp.cos: "cos",
    sp.tan: "tan",
    sp.exp: "exp",
    sp.log: "log",
    sp.Abs: "Abs",
    sp.atan: "atan",
    sp.asin: "asin",
}
OPERATOR_TOKENS: tuple[str, ...] = tuple(OPERATOR_MAP.values())

_UNARY_FUNCS: Mapping[str, type[sp.Basic]] = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "exp": sp.exp,
    "log": sp.log,
    "Abs": sp.Abs,
    "atan": sp.atan,
    "asin": sp.asin,
}

_NARY_FUNCS: Mapping[str, tuple[type[sp.Basic], int]] = {
    "Add": (sp.Add, 2),
    "Mul": (sp.Mul, 2),
    "Tuple": (sp.Tuple, 1),
    "Integral": (sp.Integral, 2),
}


class TokenVocab:
    """Deterministic vocabulary over special tokens, small ints, x, and AST ops."""

    def __init__(self) -> None:
        self.tokens: tuple[str, ...] = (
            SPECIAL_TOKENS + SMALL_INT_TOKENS + SYMBOL_TOKENS + OPERATOR_TOKENS
        )
        self._token_to_id: dict[str, int] = {
            tok: idx for idx, tok in enumerate(self.tokens)
        }
        self._special_set: frozenset[str] = frozenset(SPECIAL_TOKENS)
        self._operator_set: frozenset[str] = frozenset(OPERATOR_TOKENS)

    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def pad_id(self) -> int:
        return self._token_to_id[PAD_TOKEN]

    @property
    def cls_id(self) -> int:
        return self._token_to_id[CLS_TOKEN]

    @property
    def unk_id(self) -> int:
        return self._token_to_id[UNK_TOKEN]

    @property
    def int_pos_id(self) -> int:
        return self._token_to_id[INT_POS_TOKEN]

    @property
    def int_neg_id(self) -> int:
        return self._token_to_id[INT_NEG_TOKEN]

    def token_to_id(self, token: str) -> int:
        """Return token ID, falling back to <UNK> for unknown tokens."""
        return self._token_to_id.get(token, self.unk_id)

    def id_to_token(self, token_id: int | np.integer) -> str:
        """Return token string for a valid vocabulary index."""
        idx = int(token_id)
        if idx < 0 or idx >= len(self.tokens):
            raise IndexError(f"Token ID {idx} out of range [0, {len(self.tokens)})")
        return self.tokens[idx]

    def is_special(self, token_or_id: str | int | np.integer) -> bool:
        tok = (
            token_or_id
            if isinstance(token_or_id, str)
            else self.id_to_token(token_or_id)
        )
        return tok in self._special_set

    def is_operator(self, token_or_id: str | int | np.integer) -> bool:
        tok = (
            token_or_id
            if isinstance(token_or_id, str)
            else self.id_to_token(token_or_id)
        )
        return tok in self._operator_set

    def encode_node(self, expr: sp.Basic) -> int:
        """Map a single SymPy AST node (not its children) to a vocabulary ID."""
        if isinstance(expr, sp.Integer):
            val = int(expr)
            if MIN_SMALL_INT <= val <= MAX_SMALL_INT:
                return self._token_to_id[str(val)]
            return self.int_pos_id if val > 0 else self.int_neg_id

        if isinstance(expr, sp.Rational):
            return self._token_to_id["Rational"]

        if isinstance(expr, sp.Symbol):
            return self._token_to_id.get(expr.name, self.unk_id)

        op_token = OPERATOR_MAP.get(expr.func)
        if op_token is not None:
            return self._token_to_id[op_token]

        return self.unk_id


DEFAULT_VOCAB = TokenVocab()


@dataclass(frozen=True)
class NodeRef:
    """Reference linking a token position to a SymPy sub-expression and AST path."""

    expr: sp.Basic
    path: tuple[int, ...]

    @property
    def ast_path(self) -> tuple[int, ...]:
        """Alias for path used by rules and MCTS action addressing."""
        return self.path


@dataclass(frozen=True)
class TokenizedAST:
    """Prefix-serialized SymPy AST with structural tree metadata."""

    token_ids: np.ndarray
    depths: np.ndarray
    parent_indices: np.ndarray
    node_refs: tuple[NodeRef | None, ...]

    def __post_init__(self) -> None:
        token_ids = np.array(self.token_ids, dtype=np.int64, copy=True)
        depths = np.array(self.depths, dtype=np.int64, copy=True)
        parent_indices = np.array(self.parent_indices, dtype=np.int64, copy=True)
        node_refs = tuple(self.node_refs)

        if not (
            token_ids.ndim == 1
            and depths.ndim == 1
            and parent_indices.ndim == 1
        ):
            raise ValueError("token_ids, depths, and parent_indices must be 1D")

        n = len(token_ids)
        if not (len(depths) == n and len(parent_indices) == n and len(node_refs) == n):
            raise ValueError(
                "token_ids, depths, parent_indices, and node_refs must have equal length"
            )

        token_ids.setflags(write=False)
        depths.setflags(write=False)
        parent_indices.setflags(write=False)

        object.__setattr__(self, "token_ids", token_ids)
        object.__setattr__(self, "depths", depths)
        object.__setattr__(self, "parent_indices", parent_indices)
        object.__setattr__(self, "node_refs", node_refs)

    def __len__(self) -> int:
        return len(self.token_ids)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TokenizedAST):
            return NotImplemented
        return (
            np.array_equal(self.token_ids, other.token_ids)
            and np.array_equal(self.depths, other.depths)
            and np.array_equal(self.parent_indices, other.parent_indices)
            and self.node_refs == other.node_refs
        )


def resolve_ast_path(root: sp.Basic, path: tuple[int, ...]) -> sp.Basic:
    """Resolve a NodeRef path from the root SymPy expression."""
    cur: sp.Basic = root
    for step, child_idx in enumerate(path):
        if isinstance(cur, sp.Rational) and not isinstance(cur, sp.Integer):
            if step != len(path) - 1 or child_idx not in (0, 1):
                raise IndexError(f"Invalid Rational child path {path} on {root!r}")
            return sp.Integer(cur.p if child_idx == 0 else cur.q)
        cur = cur.args[child_idx]
    return cur


def _iter_children(node: sp.Basic) -> tuple[sp.Basic, ...]:
    """Return logical AST children for a SymPy node."""
    if isinstance(node, sp.Integer):
        return ()
    if isinstance(node, sp.Rational):
        return (sp.Integer(node.p), sp.Integer(node.q))
    return node.args


def encode_expr(
    expr: sp.Basic,
    vocab: TokenVocab | None = None,
    add_cls: bool = False,
) -> TokenizedAST:
    """Serialize a SymPy expression into a prefix-ordered TokenizedAST."""
    if not isinstance(expr, sp.Basic):
        raise TypeError(f"Expected sympy.Basic, got {type(expr).__name__}")

    active_vocab = vocab if vocab is not None else DEFAULT_VOCAB
    token_ids: list[int] = []
    depths: list[int] = []
    parent_indices: list[int] = []
    node_refs: list[NodeRef | None] = []

    root_depth = 0
    root_parent = -1
    if add_cls:
        token_ids.append(active_vocab.cls_id)
        depths.append(0)
        parent_indices.append(-1)
        node_refs.append(None)
        root_depth = 1
        root_parent = 0

    def _visit(
        node: sp.Basic,
        depth: int,
        parent_idx: int,
        path: tuple[int, ...],
    ) -> None:
        idx = len(token_ids)
        token_ids.append(active_vocab.encode_node(node))
        depths.append(depth)
        parent_indices.append(parent_idx)
        node_refs.append(NodeRef(expr=node, path=path))

        for child_i, child in enumerate(_iter_children(node)):
            _visit(child, depth + 1, idx, path + (child_i,))

    _visit(expr, root_depth, root_parent, ())

    return TokenizedAST(
        token_ids=np.asarray(token_ids, dtype=np.int64),
        depths=np.asarray(depths, dtype=np.int64),
        parent_indices=np.asarray(parent_indices, dtype=np.int64),
        node_refs=tuple(node_refs),
    )


def _active_ast_slice(tokenized: TokenizedAST, vocab: TokenVocab) -> tuple[int, int]:
    """Return [start, end) range of AST nodes after optional <CLS> and before <PAD>."""
    n = len(tokenized)
    if n == 0:
        raise ValueError("Cannot decode empty TokenizedAST")

    end = n
    while end > 0 and int(tokenized.token_ids[end - 1]) == vocab.pad_id:
        end -= 1

    start = 1 if end > 0 and int(tokenized.token_ids[0]) == vocab.cls_id else 0
    if start >= end:
        raise ValueError("TokenizedAST contains no AST tokens")

    for idx in range(start, end):
        tid = int(tokenized.token_ids[idx])
        if tid == vocab.pad_id:
            raise ValueError(f"Unexpected <PAD> token at index {idx}")
        if tid == vocab.cls_id:
            raise ValueError(f"Unexpected <CLS> token at index {idx}")

    return start, end


def _build_children_map(
    tokenized: TokenizedAST, start: int, end: int
) -> tuple[int, dict[int, list[int]]]:
    """Validate prefix parent pointers and build parent -> ordered children map."""
    children: dict[int, list[int]] = {i: [] for i in range(start, end)}
    root_idx: int | None = None
    valid_root_parent = 0 if start == 1 else -1

    for idx in range(start, end):
        parent = int(tokenized.parent_indices[idx])
        if idx == start:
            if parent not in (-1, valid_root_parent):
                raise ValueError(
                    f"Invalid root parent index {parent} at position {idx}"
                )
            root_idx = idx
            continue

        if parent < start or parent >= idx:
            raise ValueError(
                f"Invalid prefix parent index {parent} for token at position {idx}"
            )
        children[parent].append(idx)

    if root_idx is None:
        raise ValueError("No root AST node found")
    return root_idx, children


def _decode_leaf(
    tok: str,
    idx: int,
    node_ref: NodeRef | None,
) -> sp.Basic:
    """Decode a leaf token (integer literal, symbol x/p0/p1, or special integer/<UNK>)."""
    if tok in SYMBOL_TOKENS:
        return sp.Symbol(tok)

    if tok in (INT_POS_TOKEN, INT_NEG_TOKEN):
        if node_ref is None or not isinstance(node_ref.expr, sp.Integer):
            raise ValueError(
                f"Token {tok} at index {idx} requires an Integer NodeRef"
            )
        val = int(node_ref.expr)
        if tok == INT_POS_TOKEN and val <= MAX_SMALL_INT:
            raise ValueError(f"Invalid <INT_POS> value {val} at index {idx}")
        if tok == INT_NEG_TOKEN and val >= MIN_SMALL_INT:
            raise ValueError(f"Invalid <INT_NEG> value {val} at index {idx}")
        return node_ref.expr

    if tok == UNK_TOKEN:
        if node_ref is None:
            raise ValueError(f"<UNK> token at index {idx} requires a NodeRef")
        return node_ref.expr

    try:
        int_val = int(tok)
    except ValueError as exc:
        raise ValueError(f"Unknown leaf token {tok!r} at index {idx}") from exc

    if not (MIN_SMALL_INT <= int_val <= MAX_SMALL_INT):
        raise ValueError(f"Integer token {tok!r} out of literal range at index {idx}")
    return sp.Integer(int_val)


def _apply_operator(
    tok: str,
    idx: int,
    args: list[sp.Basic],
    node_ref: NodeRef | None,
) -> sp.Basic:
    """Reconstruct a SymPy node from an operator token and decoded child args."""
    if tok == UNK_TOKEN:
        if node_ref is None:
            raise ValueError(f"<UNK> operator at index {idx} requires a NodeRef")
        return node_ref.expr.func(*args)

    if tok in _UNARY_FUNCS:
        if len(args) != 1:
            raise ValueError(f"{tok} at index {idx} expects 1 child, got {len(args)}")
        return _UNARY_FUNCS[tok](args[0])

    if tok == "Pow":
        if len(args) != 2:
            raise ValueError(f"Pow at index {idx} expects 2 children, got {len(args)}")
        return sp.Pow(args[0], args[1])

    if tok == "Rational":
        if len(args) != 2:
            raise ValueError(
                f"Rational at index {idx} expects 2 children, got {len(args)}"
            )
        if not (isinstance(args[0], sp.Integer) and isinstance(args[1], sp.Integer)):
            raise ValueError(f"Rational at index {idx} requires Integer children")
        if int(args[1]) == 0:
            raise ValueError(f"Rational at index {idx} has zero denominator")
        return sp.Rational(int(args[0]), int(args[1]))

    if tok in _NARY_FUNCS:
        func, min_arity = _NARY_FUNCS[tok]
        if len(args) < min_arity:
            raise ValueError(
                f"{tok} at index {idx} expects at least {min_arity} children, got {len(args)}"
            )
        return func(*args)

    raise ValueError(f"Unexpected operator token {tok!r} at index {idx}")


def decode_tokens(
    tokenized: TokenizedAST,
    vocab: TokenVocab | None = None,
) -> sp.Basic:
    """Reconstruct the exact SymPy expression from a prefix-valid TokenizedAST."""
    active_vocab = vocab if vocab is not None else DEFAULT_VOCAB
    start, end = _active_ast_slice(tokenized, active_vocab)
    root_idx, children_map = _build_children_map(tokenized, start, end)

    cursor = start

    def _decode_subtree(idx: int) -> sp.Basic:
        nonlocal cursor
        if idx != cursor:
            raise ValueError(
                f"Non-prefix token order: expected index {cursor}, got {idx}"
            )
        cursor += 1

        tok = active_vocab.id_to_token(tokenized.token_ids[idx])
        child_indices = children_map[idx]
        node_ref = tokenized.node_refs[idx]

        if not child_indices:
            if active_vocab.is_operator(tok):
                raise ValueError(f"Operator {tok!r} at index {idx} has no children")
            return _decode_leaf(tok, idx, node_ref)

        if not active_vocab.is_operator(tok) and tok != UNK_TOKEN:
            raise ValueError(
                f"Leaf token {tok!r} at index {idx} cannot have children"
            )

        decoded_args = [_decode_subtree(c_idx) for c_idx in child_indices]
        return _apply_operator(tok, idx, decoded_args, node_ref)

    expr = _decode_subtree(root_idx)
    if cursor != end:
        raise ValueError(
            f"Prefix decoding stopped at index {cursor}, expected end {end}"
        )
    return expr
