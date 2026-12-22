"""Unit tests for Quintessa v4.0 Cartridge Plugin SDK, python_core, and naming."""

from __future__ import annotations

import random
import subprocess
import sys

import pytest

from cartridges import (
    CartridgeManifest,
    CartridgeProtocol,
    CartridgeRegistry,
    EncodedTree,
    ProblemSpec,
    VerificationResult,
    get_manifest,
    list_cartridges,
    load_cartridge,
)
from cartridges.naming import SymbolMap, apply_heuristic_renames
from data_code.generator import _TASK_BY_NAME
from data_code.procedural import ProceduralCodeGenerator
from env_code.rules import CodeRuleID
from env_code.tokenizer import CODE_VOCAB
from scripts.solve_local import main as solve_main, parse_args


def _exec_and_call(code_str: str, func_name: str, arg: list[int]):
    ns: dict = {}
    exec(compile(code_str, "<test>", "exec"), ns, ns)
    return ns[func_name](list(arg))


def test_cartridges_import_is_strictly_pytorch_free() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import cartridges; "
                "import cartridges.naming; "
                "import cartridges.python_core; "
                "assert 'torch' not in sys.modules, 'torch was imported by cartridges!'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


def test_registry_discovers_python_core_and_manifest_matches_v35() -> None:
    discovered = list_cartridges()
    assert "python_core" in discovered

    manifest = get_manifest("python_core")
    assert isinstance(manifest, CartridgeManifest)
    assert manifest.name == "python_core"
    assert manifest.vocab_size == len(CODE_VOCAB) == 72
    assert manifest.num_rules == len(CodeRuleID) == 28
    assert manifest.max_seq_len == 384
    assert manifest.default_adapter_path == "checkpoints/v35_best.pt"

    with pytest.raises(KeyError):
        load_cartridge("nonexistent_cartridge_xyz")

    reg = CartridgeRegistry(search_dir=".")
    reg.register("dummy", lambda: load_cartridge("python_core"), manifest=manifest)
    assert "dummy" in reg.list_cartridges()


def test_python_core_cartridge_contract_compliance() -> None:
    cart = load_cartridge("python_core")
    assert isinstance(cart, CartridgeProtocol)

    io_examples = (
        (([1, 2, 3, 4],), [2, 4]),
        (([-3, -2, 0, 5],), [-2, 0]),
        (([],), []),
    )
    spec = ProblemSpec(
        problem_id="t_filter_even",
        tier=2,
        task_name="filter_even",
        io_examples=io_examples,
    )

    state = cart.initial_state(spec)
    assert not cart.is_terminal(state)

    encoded = cart.encode(state)
    assert isinstance(encoded, EncodedTree)
    assert len(encoded.tokens) == len(encoded.depths) == len(encoded.parent_indices) > 0
    assert all(isinstance(t, int) for t in encoded.tokens)

    # Replay filter_even rule sequence through Cartridge interface
    for rule_id in _TASK_BY_NAME["filter_even"].rule_sequence:
        actions = cart.legal_actions(state)
        assert actions
        matching = [a for a in actions if int(a[1]) == int(rule_id)]
        assert matching, f"Expected legal rule {rule_id.name} in {actions}"
        state = cart.step(state, matching[0])

    assert cart.is_terminal(state)
    rendered = cart.render(state)
    assert "def solve(VAR_0):" in rendered

    v_res = cart.verify(state, spec)
    assert isinstance(v_res, VerificationResult)
    assert v_res.solved is True
    assert isinstance(v_res.solved, bool)
    assert v_res.pass_ratio == pytest.approx(1.0)
    assert v_res.soft_score == pytest.approx(1.0)
    assert v_res.passed == v_res.total == 3

    # Also verify generate_problem returns a valid ProblemSpec
    gen_spec = cart.generate_problem(random.Random(123), tier=1)
    assert isinstance(gen_spec, ProblemSpec)
    assert 2 <= len(gen_spec.io_examples) <= 6


def test_verification_result_strict_bool() -> None:
    with pytest.raises(TypeError):
        VerificationResult(solved=1, pass_ratio=1.0, soft_score=1.0)  # type: ignore[arg-type]


def test_procedural_randomize_io_variance() -> None:
    gen_rand = ProceduralCodeGenerator(seed=7)
    problems = gen_rand.generate(count=30, randomize_io=True)
    assert len(problems) >= 20

    pair_counts = {len(p.io_examples) for p in problems}
    assert pair_counts.issubset({2, 3, 4, 5, 6})
    assert len(pair_counts) >= 3, f"Expected varied I/O pair counts, got {pair_counts}"

    has_empty = [
        any(inp[0] == [] for inp, _out in p.io_examples) for p in problems
    ]
    assert any(has_empty), "Expected some randomize_io problems to include []"
    assert not all(has_empty), "Expected some randomize_io problems to omit []"

    gen_fixed = ProceduralCodeGenerator(seed=7)
    fixed_problems = gen_fixed.generate(count=10, randomize_io=False)
    assert len(fixed_problems) >= 5
    assert all(len(p.io_examples) == 5 for p in fixed_problems)
    assert not any(
        inp[0] == [] for p in fixed_problems for inp, _out in p.io_examples
    )


def test_symbol_map_canonicalize_and_restore_equivalence() -> None:
    original = (
        "def filter_positive(numbers):\n"
        "    kept = []\n"
        "    for value in numbers:\n"
        "        if value > 0:\n"
        "            kept.append(value)\n"
        "    return kept\n"
    )
    smap = SymbolMap.from_signature("filter_positive", ["numbers"])
    canonical = smap.canonicalize_code(original)
    assert "def FUNC_0(VAR_0):" in canonical
    assert "numbers" not in canonical

    restored = smap.restore_code(canonical)
    assert "def filter_positive(numbers):" in restored

    sample = [-3, 0, 2, 5, -1]
    assert _exec_and_call(original, "filter_positive", sample) == _exec_and_call(
        restored, "filter_positive", sample
    )


def test_apply_heuristic_renames_patterns_and_equivalence() -> None:
    cases = [
        (
            "def solve(VAR_0):\n"
            "    VAR_1 = []\n"
            "    for VAR_2 in VAR_0:\n"
            "        if VAR_2 % 2 == 0:\n"
            "            VAR_1.append(VAR_2)\n"
            "    return VAR_1\n",
            ["results", "item"],
            [-2, -1, 0, 1, 2, 4],
        ),
        (
            "def solve(VAR_0):\n"
            "    VAR_1 = 0\n"
            "    for VAR_2 in VAR_0:\n"
            "        if VAR_2 > 0:\n"
            "            VAR_1 += 1\n"
            "    return VAR_1\n",
            ["count", "item"],
            [-3, 0, 1, 5, -1],
        ),
        (
            "def solve(VAR_0):\n"
            "    VAR_1 = 0\n"
            "    for VAR_2 in range(len(VAR_0)):\n"
            "        VAR_1 += VAR_2 * VAR_0[VAR_2]\n"
            "    return VAR_1\n",
            ["total", "idx"],
            [2, 3, 4],
        ),
    ]

    for raw_code, expected_names, sample in cases:
        renamed = apply_heuristic_renames(raw_code)
        for name in expected_names:
            assert name in renamed, f"Expected {name!r} in:\n{renamed}"
        assert _exec_and_call(raw_code, "solve", sample) == _exec_and_call(
            renamed, "solve", sample
        )


def test_apply_heuristic_renames_rejects_collisions() -> None:
    raw_code = (
        "def solve(VAR_0):\n"
        "    VAR_1 = []\n"
        "    for VAR_2 in VAR_0:\n"
        "        VAR_1.append(VAR_2)\n"
        "    return VAR_1\n"
    )
    # If VAR_0 is restored to 'results', VAR_1 must NOT also be renamed to 'results'
    smap = SymbolMap.from_mapping({"results": "VAR_0"})
    renamed = apply_heuristic_renames(raw_code, symbol_map=smap)
    assert "def solve(results):" in renamed
    assert "VAR_1 = []" in renamed
    assert _exec_and_call(raw_code, "solve", [1, 2, 3]) == _exec_and_call(
        renamed, "solve", [1, 2, 3]
    )


def test_solve_local_cartridge_cli_flags(capsys: pytest.CaptureFixture[str]) -> None:
    defaults = parse_args([])
    assert defaults.cartridge == "python_core"
    assert defaults.list_cartridges is False
    assert defaults.raw_names is False

    custom = parse_args(["--cartridge", "python_core", "--raw-names"])
    assert custom.cartridge == "python_core"
    assert custom.raw_names is True

    rc = solve_main(["--list-cartridges"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "python_core" in out
    assert "vocab=72" in out
    assert "rules=28" in out


def test_python_core_symbolic_pipeline_spec_and_safety() -> None:
    cart = load_cartridge("python_core")

    spec_sq = cart.parse_spec('{"spec": {"op": "sum", "map": "x * x"}}')
    assert len(spec_sq.io_examples) == 5
    for (xs,), out in spec_sq.io_examples:
        assert out == sum(x * x for x in xs)

    spec_ev = cart.parse_spec('{"spec": {"op": "filter", "filter": "x % 2 == 0"}}')
    assert any(xs == [] and out == [] for (xs,), out in spec_ev.io_examples)
    for (xs,), out in spec_ev.io_examples:
        assert out == [x for x in xs if x % 2 == 0]

    spec_max = cart.parse_spec('{"spec": {"op": "max"}}')
    assert not all(xs[0] == out for (xs,), out in spec_max.io_examples)

    # Raw pass-through still works identically
    raw = cart.parse_spec('[[[1, 2, 3], 6], [[], 0]]')
    assert raw.io_examples == ((([1, 2, 3],), 6), (([],), 0))

    # Reject unsafe AST expressions
    with pytest.raises(ValueError):
        cart.parse_spec('{"spec": {"op": "map", "map": "__import__(\\"os\\").system(\\"echo hi\\")"}}')
    with pytest.raises(ValueError):
        cart.parse_spec('{"spec": {"op": "filter", "filter": "x.bit_length() > 0"}}')
