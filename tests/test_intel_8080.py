"""Unit tests for Quintessa v4.1b Intel 8080 cartridge and authentic flag quirks."""

from __future__ import annotations

import random
import subprocess
import sys

import pytest
import torch

from cartridges import (
    CartridgeProtocol,
    EncodedTree,
    VerificationResult,
    get_manifest,
    list_cartridges,
    load_cartridge,
)
from cartridges.intel_8080 import (
    CPUState,
    OPCODE_TSTATES,
    OPCODES,
    run_program,
    step_opcode,
    verify_8080_program,
)
from model.adapter import CartridgeAdapter, attach_adapter, detach_adapter
from model.heads import QuintessaSystemOne
from model.transformer import ModelConfig


def test_intel_8080_import_is_strictly_pytorch_free() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import cartridges.intel_8080; "
                "assert 'torch' not in sys.modules, 'torch was imported by intel_8080!'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


def test_authentic_8080_flag_quirks() -> None:
    # 1. INR/DCR update Z/S/P and strictly PRESERVE CY
    s_wrap = CPUState(A=0xFF, CY=1)
    s_after_inr = step_opcode(s_wrap, "INR A")
    assert s_after_inr.A == 0
    assert s_after_inr.Z == 1 and s_after_inr.S == 0 and s_after_inr.P == 1
    assert s_after_inr.CY == 1  # preserved!

    s_wrap_zero = CPUState(A=0x00, CY=0)
    s_after_dcr = step_opcode(s_wrap_zero, "DCR A")
    assert s_after_dcr.A == 0xFF
    assert s_after_dcr.Z == 0 and s_after_dcr.S == 1 and s_after_dcr.P == 1
    assert s_after_dcr.CY == 0  # preserved!

    s_b = CPUState(B=0xFF, CY=1)
    assert step_opcode(s_b, "INR B").CY == 1
    assert step_opcode(CPUState(B=0x00, CY=1), "DCR B").CY == 1

    # 2. XRA A zeros A, clears CY, Z=1, S=0, P=1 in exactly 4 T-states
    s_xra = step_opcode(CPUState(A=0x5A, Z=0, S=1, P=0, CY=1), "XRA A")
    assert s_xra.A == 0
    assert s_xra.Z == 1 and s_xra.S == 0 and s_xra.P == 1 and s_xra.CY == 0
    assert s_xra.t_states == 4

    # 3. CMA inverts A and leaves ALL flags completely untouched
    s_cma_in = CPUState(A=0b1010_0101, Z=1, S=0, P=0, CY=1)
    s_cma_out = step_opcode(s_cma_in, "CMA")
    assert s_cma_out.A == 0b0101_1010
    assert (s_cma_out.Z, s_cma_out.S, s_cma_out.P, s_cma_out.CY) == (1, 0, 0, 1)

    # 4. RLC/RRC wrap bit 7 / bit 0 into CY and touch ONLY CY
    s_rlc = step_opcode(CPUState(A=0x81, Z=1, S=0, P=0, CY=0), "RLC")
    assert s_rlc.A == 0x03 and s_rlc.CY == 1
    assert (s_rlc.Z, s_rlc.S, s_rlc.P) == (1, 0, 0)

    s_rrc = step_opcode(CPUState(A=0x81, Z=0, S=1, P=1, CY=0), "RRC")
    assert s_rrc.A == 0xC0 and s_rrc.CY == 1
    assert (s_rrc.Z, s_rrc.S, s_rrc.P) == (0, 1, 1)

    # 5. RAL / RAR rotate through CY
    s_ral = step_opcode(CPUState(A=0x80, CY=1), "RAL")
    assert s_ral.A == 0x01 and s_ral.CY == 1
    s_rar = step_opcode(CPUState(A=0x01, CY=1), "RAR")
    assert s_rar.A == 0x80 and s_rar.CY == 1


def test_registry_discovers_both_cartridges_with_distinct_shapes() -> None:
    names = list_cartridges()
    assert "python_core" in names
    assert "intel_8080" in names

    py_m = get_manifest("python_core")
    i80_m = get_manifest("intel_8080")
    assert (py_m.vocab_size, py_m.num_rules) == (72, 28)
    assert (i80_m.vocab_size, i80_m.num_rules) == (67, 33)
    assert i80_m.max_seq_len == 384
    assert i80_m.default_adapter_path == "checkpoints/adapters/intel_8080.pt"
    assert len(OPCODES) == 33 and len(OPCODE_TSTATES) == 33


def test_intel_8080_parse_spec_and_contract() -> None:
    cart = load_cartridge("intel_8080")
    assert isinstance(cart, CartridgeProtocol)

    spec = cart.parse_spec('[{"A": 5, "B": 3}, {"A": 8}]; [{"A": 10, "B": 2}, {"A": 12}]')
    assert len(spec.io_examples) == 2

    state = cart.initial_state(spec)
    enc = cart.encode(state)
    assert isinstance(enc, EncodedTree)
    assert len(enc.tokens) == len(enc.depths) == len(enc.parent_indices)

    # Solve A + B manually via step()
    state = cart.step(state, ((0,), OPCODES.index("ADD B")))
    state = cart.step(state, ((1,), OPCODES.index("HLT")))
    assert cart.is_terminal(state)

    v = cart.verify(state, spec)
    assert isinstance(v, VerificationResult)
    assert v.solved is True
    assert v.pass_ratio == pytest.approx(1.0)
    assert v.soft_score == pytest.approx(1.0)
    assert "; 11 T-states" in cart.render(state)


def test_intel_8080_procedural_round_trip_all_tiers() -> None:
    cart = load_cartridge("intel_8080")
    rng = random.Random(2026)

    for tier in (1, 2, 3):
        for _ in range(5):
            spec = cart.generate_problem(rng, tier=tier)
            assert 2 <= len(spec.io_examples) <= 5
            state = cart.initial_state(spec)
            for action in spec.reference_actions:
                legal = cart.legal_actions(state)
                assert action in legal, f"Action {action} not in legal {legal[:5]}"
                state = cart.step(state, action)
            assert cart.is_terminal(state)
            v = cart.verify(state, spec)
            assert v.solved is True, f"Failed {spec.task_name}: {v.error}\n{v.output}"
            assert "T-states" in cart.render(state)


def test_intel_8080_soft_score_partial_credit() -> None:
    io = ((({"A": 5, "B": 3},), {"A": 8}), (({"A": 10, "B": 2},), {"A": 12}))
    # ADD B gives exact match; INR A gives close-ish wrong match
    v_wrong = verify_8080_program(("INR A", "HLT"), io)
    assert v_wrong.solved is False
    assert 0.0 < v_wrong.soft_score <= 0.85

    # Exact match gives 1.0
    v_ok = verify_8080_program(("ADD B", "HLT"), io)
    assert v_ok.solved is True
    assert v_ok.soft_score == pytest.approx(1.0)


def test_hot_swap_python_core_and_intel_8080_on_same_backbone() -> None:
    py_cart = load_cartridge("python_core")
    i80_cart = load_cartridge("intel_8080")

    cfg = ModelConfig(
        vocab_size=py_cart.manifest.vocab_size,
        num_rules=py_cart.manifest.num_rules,
        d_model=32,
        n_heads=2,
        n_layers=2,
        d_ff=64,
        max_seq_len=384,
        max_depth=16,
        dropout=0.0,
    )
    torch.manual_seed(0)
    backbone = QuintessaSystemOne(cfg).eval()
    for p in backbone.parameters():
        p.requires_grad = False

    py_adapter = CartridgeAdapter.from_model(
        backbone,
        vocab_size=py_cart.manifest.vocab_size,
        num_rules=py_cart.manifest.num_rules,
        rank=4,
        alpha=8.0,
        cartridge_name="python_core",
    )
    i80_adapter = CartridgeAdapter.from_model(
        backbone,
        vocab_size=i80_cart.manifest.vocab_size,
        num_rules=i80_cart.manifest.num_rules,
        rank=4,
        alpha=8.0,
        cartridge_name="intel_8080",
    )

    # Swap to python_core and predict on a python_core state
    attach_adapter(backbone, py_adapter)
    py_state = py_cart.initial_state(((([1, 2],), 3),))
    py_probs, py_score = backbone.predict_state(py_state)
    assert py_probs and 0.0 <= py_score <= 1.0
    assert abs(sum(py_probs.values()) - 1.0) < 1e-4

    # Hot-swap to intel_8080 and predict on an intel_8080 state
    attach_adapter(backbone, i80_adapter)
    i80_spec = i80_cart.parse_spec('[{"A": 5, "B": 3}, {"A": 8}]')
    i80_state = i80_cart.initial_state(i80_spec)
    i80_probs, i80_score = backbone.predict_state(i80_state)
    assert len(i80_probs) == 33
    assert 0.0 <= i80_score <= 1.0
    assert abs(sum(i80_probs.values()) - 1.0) < 1e-4

    detach_adapter(backbone)
    assert backbone.config.vocab_size == 72 and backbone.config.num_rules == 28


def test_intel_8080_parse_spec_pairs_flat_dict_list() -> None:
    cart = load_cartridge("intel_8080")
    flat = '[{"A": 5}, {"A": 251}, {"A": 10}, {"A": 246}]'
    spec = cart.parse_spec(flat)
    assert len(spec.io_examples) == 2
    assert spec.io_examples[0] == (({"A": 5},), {"A": 251})
    assert spec.io_examples[1] == (({"A": 10},), {"A": 246})


def test_intel_8080_symbolic_spec_compiler_and_safety() -> None:
    cart = load_cartridge("intel_8080")
    spec = cart.parse_spec('{"spec": {"inputs": ["A"], "expr": {"A": "(-A) & 0xFF"}}}')
    assert len(spec.io_examples) == 3
    for (in_env,), out_env in spec.io_examples:
        assert out_env["A"] == (-in_env["A"]) & 0xFF
    assert {in_env["A"] for (in_env,), _ in spec.io_examples} == {5, 114, 250}

    spec2 = cart.parse_spec('{"spec": {"inputs": ["A", "B"], "expr": {"A": "(A + B) & 0xFF"}}}')
    assert len(spec2.io_examples) == 3
    for (in_env,), out_env in spec2.io_examples:
        assert out_env["A"] == (in_env["A"] + in_env["B"]) & 0xFF
        assert in_env["A"] != in_env["B"]

    # Reject unsafe AST expressions
    with pytest.raises(ValueError):
        cart.parse_spec('{"spec": {"inputs": ["A"], "expr": {"A": "__import__(\\"os\\")"}}}')
    with pytest.raises(ValueError):
        cart.parse_spec('{"spec": {"inputs": ["A"], "expr": {"A": "A.bit_length()"}}}')
