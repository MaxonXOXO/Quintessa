"""Unit tests for env/tokenizer.py."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from env.tokenizer import (
    CLS_TOKEN,
    DEFAULT_VOCAB,
    INT_NEG_TOKEN,
    INT_POS_TOKEN,
    PAD_TOKEN,
    UNK_TOKEN,
    TokenVocab,
    TokenizedAST,
    decode_tokens,
    encode_expr,
    resolve_ast_path,
)

X = sp.Symbol("x")


def _assert_tree_metadata_valid(expr: sp.Basic, tok: TokenizedAST, *, has_cls: bool = False) -> None:
    """Assert structural invariants of depths, parent_indices, and node_refs."""
    n = len(tok)
    assert n > 0
    assert tok.token_ids.dtype == np.int64
    assert tok.depths.dtype == np.int64
    assert tok.parent_indices.dtype == np.int64

    assert tok.depths[0] == 0
    assert tok.parent_indices[0] == -1

    start = 0
    if has_cls:
        assert tok.token_ids[0] == DEFAULT_VOCAB.cls_id
        assert tok.node_refs[0] is None
        start = 1
        assert tok.depths[1] == 1
        assert tok.parent_indices[1] == 0

    for i in range(start, n):
        ref = tok.node_refs[i]
        assert ref is not None
        assert resolve_ast_path(expr, ref.path) == ref.expr

        if i > start:
            p = int(tok.parent_indices[i])
            assert start - (1 if has_cls else 0) <= p < i
            assert tok.depths[i] == tok.depths[p] + 1
            if not (has_cls and p == 0):
                p_ref = tok.node_refs[p]
                assert p_ref is not None
                assert ref.path[:-1] == p_ref.path


def test_no_torch_imports_in_env_tokenizer() -> None:
    tokenizer_path = Path(__file__).resolve().parent.parent / "env" / "tokenizer.py"
    tree = ast.parse(tokenizer_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    assert "torch" not in imported
    assert "numpy" in imported
    assert "sympy" in imported


def test_vocab_is_deterministic_and_complete() -> None:
    v1 = TokenVocab()
    v2 = TokenVocab()
    assert v1.tokens == v2.tokens
    assert len(v1) == 43

    for special in (PAD_TOKEN, CLS_TOKEN, UNK_TOKEN, INT_POS_TOKEN, INT_NEG_TOKEN):
        assert special in v1.tokens
        assert v1.is_special(special)
        assert v1.is_special(v1.token_to_id(special))

    for k in range(-10, 11):
        tok = str(k)
        assert tok in v1.tokens
        tid = v1.token_to_id(tok)
        assert v1.id_to_token(tid) == tok
        assert not v1.is_special(tid)
        assert not v1.is_operator(tid)

    for sym in ("x", "p0", "p1"):
        assert sym in v1.tokens
        assert v1.token_to_id(sym) != v1.unk_id
    for op in (
        "Add",
        "Mul",
        "Pow",
        "Rational",
        "Integral",
        "Tuple",
        "sin",
        "cos",
        "tan",
        "exp",
        "log",
        "Abs",
        "atan",
        "asin",
    ):
        assert op in v1.tokens
        assert v1.is_operator(op)
        assert v1.is_operator(v1.token_to_id(op))

    assert v1.token_to_id("nonexistent_op") == v1.unk_id
    with pytest.raises(IndexError):
        v1.id_to_token(-1)
    with pytest.raises(IndexError):
        v1.id_to_token(len(v1))


def test_encode_node_integer_boundaries_and_unknown_symbol() -> None:
    v = DEFAULT_VOCAB
    assert v.encode_node(sp.Integer(10)) == v.token_to_id("10")
    assert v.encode_node(sp.Integer(-10)) == v.token_to_id("-10")
    assert v.encode_node(sp.Integer(0)) == v.token_to_id("0")
    assert v.encode_node(sp.Integer(11)) == v.int_pos_id
    assert v.encode_node(sp.Integer(-11)) == v.int_neg_id
    assert v.encode_node(sp.Symbol("y")) == v.unk_id


@pytest.mark.parametrize(
    "expr",
    [
        sp.Integer(0),
        sp.Integer(-10),
        sp.Integer(10),
        sp.Integer(42),
        sp.Integer(-100),
        X,
        3 * X**2 - 5 * X + 1,
        (X + 1) ** 4 - 2 * X**3 + sp.Rational(3, 4) * X - sp.Rational(1, 2),
        42 * X**3 - 100 * X + 17,
        sp.Rational(-7, 13) * X**2 + sp.Rational(11, 5),
    ],
)
def test_polynomial_and_rational_round_trip(expr: sp.Basic) -> None:
    tok = encode_expr(expr)
    _assert_tree_metadata_valid(expr, tok)
    decoded = decode_tokens(tok)
    assert decoded == expr
    assert sp.simplify(decoded - expr) == 0


@pytest.mark.parametrize(
    "expr",
    [
        sp.sin(X),
        sp.cos(X),
        sp.tan(X),
        sp.exp(X),
        sp.log(X),
        sp.Abs(X),
        sp.atan(X / sp.Symbol("p0")) / sp.Symbol("p0"),
        sp.asin(X / sp.Symbol("p1")),
        1 / sp.sqrt(sp.Symbol("p0") ** 2 - X**2) + sp.Symbol("p1") * X,
        sp.sin(sp.cos(X)),
        sp.exp(-2 * X) * sp.sin(3 * X) + sp.log(sp.Abs(X**2 + 1)),
        sp.tan(sp.exp(sp.sin(X))) / (1 + sp.cos(X) ** 2),
        sp.sqrt(X + 1) + (X - 2) ** sp.Rational(3, 2),
    ],
)
def test_nested_trig_exp_log_abs_round_trip(expr: sp.Basic) -> None:
    tok = encode_expr(expr)
    _assert_tree_metadata_valid(expr, tok)
    assert DEFAULT_VOCAB.unk_id not in tok.token_ids
    decoded = decode_tokens(tok)
    assert decoded == expr
    assert sp.simplify(decoded - expr) == 0


@pytest.mark.parametrize(
    "expr",
    [
        sp.Integral(X, X),
        sp.Integral(X**2 * sp.sin(X), X),
        sp.Integral(sp.exp(-X) * sp.log(sp.Abs(X)) / (X**2 + 1), X),
        sp.Integral(sp.sin(X), (X, 0, 1)),
        sp.Integral(sp.cos(2 * X), (X, -1, 10)),
        sp.Integral(sp.Integral(X * sp.exp(X), X), X),
    ],
)
def test_unevaluated_integral_trees_round_trip(expr: sp.Basic) -> None:
    tok = encode_expr(expr)
    _assert_tree_metadata_valid(expr, tok)
    decoded = decode_tokens(tok)
    assert isinstance(decoded, sp.Integral)
    assert decoded == expr


def test_exact_prefix_parent_and_depth_structure() -> None:
    expr = sp.Integral(sp.sin(2 * X), X)
    tok = encode_expr(expr)
    tokens = [DEFAULT_VOCAB.id_to_token(tid) for tid in tok.token_ids]

    assert tokens == ["Integral", "sin", "Mul", "2", "x", "Tuple", "x"]
    assert tok.depths.tolist() == [0, 1, 2, 3, 3, 1, 2]
    assert tok.parent_indices.tolist() == [-1, 0, 1, 2, 2, 0, 5]

    assert tok.node_refs[0].expr == expr
    assert tok.node_refs[0].path == ()
    assert tok.node_refs[1].expr == sp.sin(2 * X)
    assert tok.node_refs[1].path == (0,)
    assert tok.node_refs[2].expr == 2 * X
    assert tok.node_refs[2].path == (0, 0)
    assert tok.node_refs[5].expr == sp.Tuple(X)
    assert tok.node_refs[5].path == (1,)
    assert tok.node_refs[6].expr == X
    assert tok.node_refs[6].path == (1, 0)


def test_add_cls_and_trailing_padding_decode() -> None:
    expr = sp.sin(X) + sp.Rational(3, 4) * X**2
    tok_cls = encode_expr(expr, add_cls=True)
    _assert_tree_metadata_valid(expr, tok_cls, has_cls=True)
    assert decode_tokens(tok_cls) == expr

    padded = TokenizedAST(
        token_ids=np.append(tok_cls.token_ids, [DEFAULT_VOCAB.pad_id, DEFAULT_VOCAB.pad_id]),
        depths=np.append(tok_cls.depths, [0, 0]),
        parent_indices=np.append(tok_cls.parent_indices, [-1, -1]),
        node_refs=tok_cls.node_refs + (None, None),
    )
    assert decode_tokens(padded) == expr


def test_manual_prefix_sequence_decodes_without_node_refs() -> None:
    v = DEFAULT_VOCAB
    manual = TokenizedAST(
        token_ids=[
            v.token_to_id("Add"),
            v.token_to_id("sin"),
            v.token_to_id("x"),
            v.token_to_id("Rational"),
            v.token_to_id("3"),
            v.token_to_id("4"),
        ],
        depths=[0, 1, 2, 1, 2, 2],
        parent_indices=[-1, 0, 1, 0, 3, 3],
        node_refs=[None] * 6,
    )
    assert decode_tokens(manual) == sp.sin(X) + sp.Rational(3, 4)


def test_unknown_constants_and_functions_round_trip() -> None:
    expr = sp.pi * sp.atan(X) + sp.Symbol("y")
    tok = encode_expr(expr)
    _assert_tree_metadata_valid(expr, tok)
    assert DEFAULT_VOCAB.unk_id in tok.token_ids
    assert decode_tokens(tok) == expr


def test_tokenized_ast_immutability_and_equality() -> None:
    expr = sp.cos(X) + 1
    tok1 = encode_expr(expr)
    tok2 = encode_expr(expr)
    assert tok1 == tok2
    assert tok1 != encode_expr(sp.sin(X) + 1)

    with pytest.raises(ValueError):
        tok1.token_ids[0] = 0
    with pytest.raises(ValueError):
        tok1.depths[0] = 99
    with pytest.raises(ValueError):
        tok1.parent_indices[0] = 0


def test_decode_rejects_invalid_sequences() -> None:
    v = DEFAULT_VOCAB

    with pytest.raises(ValueError):
        decode_tokens(TokenizedAST([], [], [], []))

    with pytest.raises(ValueError):
        decode_tokens(TokenizedAST([v.cls_id, v.pad_id], [0, 0], [-1, -1], [None, None]))

    # Mid-sequence PAD
    with pytest.raises(ValueError):
        decode_tokens(
            TokenizedAST(
                [v.token_to_id("sin"), v.pad_id, v.token_to_id("x")],
                [0, 1, 1],
                [-1, 0, 0],
                [None, None, None],
            )
        )

    # Wrong operator arity: sin with 2 children
    with pytest.raises(ValueError):
        decode_tokens(
            TokenizedAST(
                [v.token_to_id("sin"), v.token_to_id("x"), v.token_to_id("1")],
                [0, 1, 1],
                [-1, 0, 0],
                [None, None, None],
            )
        )

    # Non-prefix interleaved subtrees
    with pytest.raises(ValueError):
        decode_tokens(
            TokenizedAST(
                [
                    v.token_to_id("Add"),
                    v.token_to_id("sin"),
                    v.token_to_id("cos"),
                    v.token_to_id("x"),
                    v.token_to_id("x"),
                ],
                [0, 1, 1, 2, 2],
                [-1, 0, 0, 1, 2],
                [None] * 5,
            )
        )

    # <INT_POS> without NodeRef
    with pytest.raises(ValueError):
        decode_tokens(TokenizedAST([v.int_pos_id], [0], [-1], [None]))
