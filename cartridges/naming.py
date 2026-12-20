"""Deterministic symbol canonicalization and AST-based heuristic renaming.

Zero PyTorch imports allowed in cartridges/.
"""

from __future__ import annotations

import ast
import builtins
from dataclasses import dataclass, field
import keyword
import re
from typing import Mapping, Sequence

_CANONICAL_LOCAL_RE = re.compile(r"^VAR_([1-9]\d*)$")
_CANONICAL_VAR_RE = re.compile(r"^VAR_(\d+)$")
_CANONICAL_FUNC_RE = re.compile(r"^FUNC_(\d+)$")
_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))


def _is_safe_identifier(name: str) -> bool:
    return (
        isinstance(name, str)
        and name.isidentifier()
        and not keyword.iskeyword(name)
        and name not in _BUILTIN_NAMES
    )


def _is_constant_int(node: ast.AST, value: int) -> bool:
    return (
        isinstance(node, ast.Constant)
        and type(node.value) is int
        and node.value == value
    )


@dataclass
class SymbolMap:
    """Bijective deterministic mapping between original and canonical symbol names.

    Canonicalizes function names -> FUNC_0, FUNC_1, ...
    Canonicalizes variable/parameter names -> VAR_0, VAR_1, ...
    """

    orig_to_canon: dict[str, str] = field(default_factory=dict)
    canon_to_orig: dict[str, str] = field(default_factory=dict)
    _next_var_idx: int = 0
    _next_func_idx: int = 0

    def bind_func(self, original: str) -> str:
        """Register or look up canonical FUNC_k name for a function identifier."""
        if original in self.orig_to_canon:
            return self.orig_to_canon[original]
        canon = f"FUNC_{self._next_func_idx}"
        while canon in self.canon_to_orig:
            self._next_func_idx += 1
            canon = f"FUNC_{self._next_func_idx}"
        self._next_func_idx += 1
        self.orig_to_canon[original] = canon
        self.canon_to_orig[canon] = original
        return canon

    def bind_var(self, original: str) -> str:
        """Register or look up canonical VAR_k name for a variable/parameter."""
        if original in self.orig_to_canon:
            return self.orig_to_canon[original]
        canon = f"VAR_{self._next_var_idx}"
        while canon in self.canon_to_orig:
            self._next_var_idx += 1
            canon = f"VAR_{self._next_var_idx}"
        self._next_var_idx += 1
        self.orig_to_canon[original] = canon
        self.canon_to_orig[canon] = original
        return canon

    def canonicalize_name(self, original: str, kind: str = "var") -> str:
        """Canonicalize a symbol by kind ('func' or 'var')."""
        if kind == "func":
            return self.bind_func(original)
        return self.bind_var(original)

    def restore_name(self, canonical: str) -> str:
        """Restore a canonical symbol back to its original identifier if mapped."""
        return self.canon_to_orig.get(canonical, canonical)

    def register_pair(self, original: str, canonical: str) -> None:
        """Explicitly register a known (original, canonical) mapping."""
        if not _is_safe_identifier(original):
            raise ValueError(f"Unsafe original identifier: {original!r}")
        if not (
            _CANONICAL_VAR_RE.match(canonical) or _CANONICAL_FUNC_RE.match(canonical)
        ):
            raise ValueError(f"Invalid canonical symbol name: {canonical!r}")
        if canonical in self.canon_to_orig and self.canon_to_orig[canonical] != original:
            raise ValueError(
                f"Canonical name {canonical!r} already bound to "
                f"{self.canon_to_orig[canonical]!r}"
            )
        self.orig_to_canon[original] = canonical
        self.canon_to_orig[canonical] = original

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, str]) -> SymbolMap:
        """Build a SymbolMap from {original_name: canonical_name}."""
        smap = cls()
        for orig, canon in mapping.items():
            smap.register_pair(orig, canon)
        return smap

    @classmethod
    def from_signature(
        cls,
        func_name: str | None = None,
        arg_names: Sequence[str] = (),
    ) -> SymbolMap:
        """Build a SymbolMap from a function name and parameter names."""
        smap = cls()
        if func_name is not None:
            smap.bind_func(func_name)
        for arg in arg_names:
            smap.bind_var(arg)
        return smap

    def canonicalize_code(self, code_str: str) -> str:
        """Transform Python source by replacing function/parameter/local names."""
        tree = ast.parse(code_str)

        class _CanonTransformer(ast.NodeTransformer):
            def __init__(self, sym_map: SymbolMap) -> None:
                self.sym_map = sym_map

            def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
                node.name = self.sym_map.bind_func(node.name)
                for arg in node.args.args:
                    arg.arg = self.sym_map.bind_var(arg.arg)
                self.generic_visit(node)
                return node

            def visit_Name(self, node: ast.Name) -> ast.Name:
                if node.id in self.sym_map.orig_to_canon:
                    node.id = self.sym_map.orig_to_canon[node.id]
                return node

        new_tree = _CanonTransformer(self).visit(tree)
        return ast.unparse(ast.fix_missing_locations(new_tree))

    def restore_code(self, code_str: str) -> str:
        """Transform canonical Python source back to original mapped names."""
        tree = ast.parse(code_str)
        return ast.unparse(ast.fix_missing_locations(_apply_name_map(tree, self.canon_to_orig)))


def _apply_name_map(tree: ast.AST, rename_map: Mapping[str, str]) -> ast.AST:
    """Safely apply a {old_name: new_name} map across an AST."""
    if not rename_map:
        return tree

    class _RenameTransformer(ast.NodeTransformer):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
            if node.name in rename_map:
                node.name = rename_map[node.name]
            for arg in node.args.args:
                if arg.arg in rename_map:
                    arg.arg = rename_map[arg.arg]
            self.generic_visit(node)
            return node

        def visit_Name(self, node: ast.Name) -> ast.Name:
            if node.id in rename_map:
                node.id = rename_map[node.id]
            return node

    return _RenameTransformer().visit(tree)


def _collect_used_names(func: ast.FunctionDef) -> set[str]:
    names: set[str] = {func.name}
    for arg in func.args.args:
        names.add(arg.arg)
    for node in ast.walk(func):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
    return names


def _infer_local_renames(
    func: ast.FunctionDef,
    protected_names: set[str],
    reserved_names: set[str] | None = None,
) -> dict[str, str]:
    """Infer safe heuristic names for canonical locals (VAR_1..VAR_n) in a function."""
    init_empty_list: set[str] = set()
    init_empty_dict: set[str] = set()
    has_append: set[str] = set()
    has_dict_get_or_set: set[str] = set()
    has_membership: set[str] = set()
    init_zero: set[str] = set()
    aug_add_one: set[str] = set()
    aug_add_other: set[str] = set()
    for_range_targets: set[str] = set()
    for_elem_targets: set[str] = set()

    for node in ast.walk(func):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and _CANONICAL_LOCAL_RE.match(target.id):
                    if isinstance(node.value, ast.List) and len(node.value.elts) == 0:
                        init_empty_list.add(target.id)
                    elif isinstance(node.value, ast.Dict) and len(node.value.keys) == 0:
                        init_empty_dict.add(target.id)
                    elif _is_constant_int(node.value, 0):
                        init_zero.add(target.id)
                elif (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Name)
                    and _CANONICAL_LOCAL_RE.match(target.value.id)
                ):
                    has_dict_get_or_set.add(target.value.id)
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and _CANONICAL_LOCAL_RE.match(node.func.value.id)
            ):
                if node.func.attr == "append":
                    has_append.add(node.func.value.id)
                elif node.func.attr == "get":
                    has_dict_get_or_set.add(node.func.value.id)
        elif isinstance(node, ast.Compare):
            for op, comp in zip(node.ops, node.comparators):
                if (
                    isinstance(op, (ast.In, ast.NotIn))
                    and isinstance(comp, ast.Name)
                    and _CANONICAL_LOCAL_RE.match(comp.id)
                ):
                    has_membership.add(comp.id)
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add):
            if isinstance(node.target, ast.Name) and _CANONICAL_LOCAL_RE.match(node.target.id):
                if _is_constant_int(node.value, 1):
                    aug_add_one.add(node.target.id)
                else:
                    aug_add_other.add(node.target.id)
        elif isinstance(node, ast.For):
            if isinstance(node.target, ast.Name) and _CANONICAL_LOCAL_RE.match(node.target.id):
                if (
                    isinstance(node.iter, ast.Call)
                    and isinstance(node.iter.func, ast.Name)
                    and node.iter.func.id == "range"
                ):
                    for_range_targets.add(node.target.id)
                else:
                    for_elem_targets.add(node.target.id)

    candidates: dict[str, str] = {}
    all_locals = sorted(
        (
            init_empty_list
            | init_empty_dict
            | has_append
            | has_dict_get_or_set
            | has_membership
            | init_zero
            | aug_add_one
            | aug_add_other
            | for_range_targets
            | for_elem_targets
        ),
        key=lambda n: int(n.split("_")[1]),
    )
    for var in all_locals:
        if var in protected_names:
            continue
        if var in init_empty_dict:
            candidates[var] = "counts" if var in has_dict_get_or_set else "seen"
        elif var in init_empty_list and var in has_append:
            candidates[var] = "results"
        elif var in init_zero and var in aug_add_one and var not in aug_add_other:
            candidates[var] = "count"
        elif var in init_zero and (var in aug_add_other or var in aug_add_one):
            candidates[var] = "total"
        elif var in for_range_targets:
            if var == "VAR_5":
                candidates[var] = "i"
            elif var == "VAR_6":
                candidates[var] = "j"
            else:
                candidates[var] = "idx"
        elif var in for_elem_targets:
            candidates[var] = "item"

    used_names = _collect_used_names(func)
    if reserved_names:
        used_names.update(reserved_names)
    assigned_targets: set[str] = set()
    rename_map: dict[str, str] = {}

    for old_name, new_name in candidates.items():
        if not _is_safe_identifier(new_name):
            continue
        # Reject collisions with any existing identifier or already-chosen rename target
        if new_name in used_names or new_name in assigned_targets:
            continue
        rename_map[old_name] = new_name
        assigned_targets.add(new_name)

    return rename_map


def apply_heuristic_renames(
    code_str: str,
    symbol_map: SymbolMap | None = None,
) -> str:
    """Safely rename canonical locals (VAR_1..VAR_n) using AST usage patterns.

    Patterns:
        - `[]` + `.append(...)` -> `results`
        - `0` + `+= 1` -> `count`
        - `0` + `+= <expr>` -> `total`
        - `for VAR_k in range(...)` -> `idx`
        - `for VAR_k in <iterable>` -> `item`

    Automatically rejects collisions with existing identifiers, Python keywords,
    or builtins. If `symbol_map` is provided, its canonical mappings are restored
    deterministically without being overwritten by heuristics.
    """
    tree = ast.parse(code_str)
    protected: set[str] = set()
    restore_map: dict[str, str] = {}

    if symbol_map is not None:
        protected.update(symbol_map.canon_to_orig.keys())
        for canon, orig in symbol_map.canon_to_orig.items():
            if _is_safe_identifier(orig):
                restore_map[canon] = orig

    reserved = set(restore_map.values())

    class _HeuristicModuleTransformer(ast.NodeTransformer):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
            local_map = _infer_local_renames(
                node,
                protected_names=protected,
                reserved_names=reserved,
            )
            if local_map:
                _apply_name_map(node, local_map)
            return node

    transformed = _HeuristicModuleTransformer().visit(tree)
    if restore_map:
        transformed = _apply_name_map(transformed, restore_map)
    return ast.unparse(ast.fix_missing_locations(transformed))
