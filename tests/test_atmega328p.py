"""Unit tests for Quintessa v4.3 — cartridges/atmega328p/."""

from __future__ import annotations

import subprocess
import sys

import pytest

from cartridges import (
    CartridgeProtocol,
    CartridgeRegistry,
    get_manifest,
    load_cartridge,
)
from cartridges.atmega328p import (
    AVR_VOCAB,
    AvrProblemGenerator,
    AvrRuleID,
    AvrSynthesisState,
    ProceduralAvrGenerator,
    get_legal_avr_actions,
    verify_avr_program,
)
from search.mcts import MCTS, SearchConfig

EXPECTED_15_AVR_TASKS = (
    "led_output_pb5",
    "led_high_pb5",
    "button_pullup_pd2",
    "dual_led_pb0_pb1",
    "portc_output_pc0",
    "fast_pwm_oc0a_50pct",
    "fast_pwm_oc0b_25pct",
    "adc_init_ch0_avcc",
    "adc_init_ch3_125khz",
    "i2c_master_100khz",
    "i2c_master_400khz_plus_led",
    "dual_pwm_timer0",
    "adc_ch0_plus_pwm_oc0a",
    "i2c_100khz_plus_adc_ch0",
    "full_board_pwm_adc_led",
)


def test_atmega328p_import_is_strictly_pytorch_free() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import cartridges.atmega328p; "
                "assert 'torch' not in sys.modules, 'torch was imported by atmega328p!'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


def test_registry_discovers_atmega328p_and_manifest_matches() -> None:
    reg = CartridgeRegistry()
    assert "atmega328p" in reg.list_cartridges()

    m = get_manifest("atmega328p")
    assert m.name == "atmega328p"
    assert m.vocab_size == len(AVR_VOCAB)
    assert m.num_rules == len(AvrRuleID)
    assert m.max_seq_len == 384
    assert m.default_adapter_path == "checkpoints/adapters/atmega328p_v43.pt"

    cart = load_cartridge("atmega328p")
    assert isinstance(cart, CartridgeProtocol)
    assert getattr(cart, "max_steps", 0) == 16


def test_all_15_avr_tasks_replay_cleanly_zero_unk() -> None:
    gen = AvrProblemGenerator(seed=42)
    cart = load_cartridge("atmega328p")
    unk_id = AVR_VOCAB.unk_id

    tasks = gen.list_tasks()
    assert len(tasks) == 15
    assert set(tasks) == set(EXPECTED_15_AVR_TASKS)

    for task_name in EXPECTED_15_AVR_TASKS:
        spec = gen.generate_problem(task_name=task_name)
        state = cart.initial_state(spec)
        assert isinstance(state, AvrSynthesisState)

        for action in spec.reference_actions:
            enc = cart.encode(state)
            assert len(enc.tokens) <= 384
            assert unk_id not in enc.tokens, f"{task_name} emitted <UNK> token!"
            legal = cart.legal_actions(state)
            assert (action[0], AvrRuleID(action[1])) in legal, (
                f"{task_name}: gold rule {AvrRuleID(action[1]).name} not legal"
            )
            state = cart.step(state, action)

        assert cart.is_terminal(state)
        assert state.is_solved is True, (
            f"{task_name} failed solve:\n{state.render_c()}\n{state.verify_result}"
        )
        assert state.pass_ratio == pytest.approx(1.0)
        assert "void avr_init(void)" in cart.render(state)


def test_hardware_pin_conflict_masks_and_invariants() -> None:
    # 1. TWEN / TWBR masks out ADC4, ADC5, PC4, PC5
    for i2c_rule in (
        AvrRuleID.TWCR_TWEN,
        AvrRuleID.TWBR_72_100KHZ,
        AvrRuleID.TWBR_12_400KHZ,
    ):
        legal = {r for _, r in get_legal_avr_actions([i2c_rule])}
        assert AvrRuleID.ADMUX_CH4 not in legal
        assert AvrRuleID.ADMUX_CH5 not in legal
        assert AvrRuleID.DDRC_SET_PC4 not in legal
        assert AvrRuleID.DDRC_SET_PC5 not in legal
        assert AvrRuleID.PORTC_SET_PC4 not in legal
        assert AvrRuleID.PORTC_SET_PC5 not in legal

    # 2. ADC4 or PC4 masks out TWEN / TWBR
    for conflict_rule in (AvrRuleID.ADMUX_CH4, AvrRuleID.DDRC_SET_PC4):
        legal = {r for _, r in get_legal_avr_actions([conflict_rule])}
        assert AvrRuleID.TWCR_TWEN not in legal
        assert AvrRuleID.TWBR_72_100KHZ not in legal
        assert AvrRuleID.TWBR_12_400KHZ not in legal

    # 3. COM0A1 masks out PORTD |= (1 << PD6) while keeping DDRD |= (1 << PD6) legal
    legal_pwm_a = {r for _, r in get_legal_avr_actions([AvrRuleID.TCCR0A_COM0A1])}
    assert AvrRuleID.PORTD_SET_PD6 not in legal_pwm_a
    assert AvrRuleID.DDRD_SET_PD6 in legal_pwm_a

    # 4. COM0B1 masks out PORTD |= (1 << PD5) while keeping DDRD |= (1 << PD5) legal
    legal_pwm_b = {r for _, r in get_legal_avr_actions([AvrRuleID.TCCR0A_COM0B1])}
    assert AvrRuleID.PORTD_SET_PD5 not in legal_pwm_b
    assert AvrRuleID.DDRD_SET_PD5 in legal_pwm_b

    # 5. Verifier rejects COM0A1 if DDRD bit 6 is NOT set
    bad_pwm = verify_avr_program(
        [AvrRuleID.TCCR0A_FAST_PWM, AvrRuleID.TCCR0A_COM0A1, AvrRuleID.END_INIT],
        {"TCCR0A": 0x83},
    )
    assert bad_pwm.solved is False
    assert bad_pwm.error is not None and "DDRD bit 6" in bad_pwm.error

    # 6. Single-choice mutual exclusion (OCR0A, TWBR, TCCR0B prescaler, ADC channel)
    assert AvrRuleID.OCR0A_128 not in {r for _, r in get_legal_avr_actions([AvrRuleID.OCR0A_64])}
    assert AvrRuleID.OCR0B_192 not in {r for _, r in get_legal_avr_actions([AvrRuleID.OCR0B_64])}
    assert AvrRuleID.TWBR_12_400KHZ not in {
        r for _, r in get_legal_avr_actions([AvrRuleID.TWBR_72_100KHZ])
    }
    assert AvrRuleID.TCCR0B_PRESCALE_8 not in {
        r for _, r in get_legal_avr_actions([AvrRuleID.TCCR0B_PRESCALE_64])
    }
    assert AvrRuleID.ADMUX_CH2 not in {r for _, r in get_legal_avr_actions([AvrRuleID.ADMUX_CH0])}


def test_parse_spec_exact_and_bitmask() -> None:
    cart = load_cartridge("atmega328p")
    spec1 = cart.parse_spec('{"registers": {"DDRB": 32, "PORTB": 32}}')
    st1 = cart.initial_state(spec1)
    assert ("DDRB", 0xFF, 32) in st1.constraints
    assert ("PORTB", 0xFF, 32) in st1.constraints

    spec2 = cart.parse_spec('{"DDRB": {"mask": 32, "value": 32}}')
    st2 = cart.initial_state(spec2)
    assert ("DDRB", 32, 32) in st2.constraints


def test_parse_spec_symbolic_directives_compile_exact_bytes() -> None:
    cart = load_cartridge("atmega328p")
    spec_list = cart.parse_spec(
        '{"directives": ["I2C_100KHZ", "ADC_AVCC", "ADC_CH0", "ADC_PRESCALE_128"]}'
    )
    st_list = cart.initial_state(spec_list)
    c_map = {reg: val for reg, _mask, val in st_list.constraints}
    assert c_map == {"ADCSRA": 135, "ADMUX": 64, "TWBR": 72, "TWCR": 4}
    assert st_list.features == ("I2C_EN", "I2C_100KHZ", "ADC_EN", "ADC_AVCC", "ADC_CH0", "ADC_PRESCALE_128")

    spec_kw = cart.parse_spec(
        '{"i2c_khz": 100, "adc_channel": 0, "adc_ref": "AVCC", "adc_prescaler": 128}'
    )
    c_map2 = {reg: val for reg, _mask, val in cart.initial_state(spec_kw).constraints}
    assert c_map2 == {"ADCSRA": 135, "ADMUX": 64, "TWBR": 72, "TWCR": 4}


def test_procedural_avr_generator_unique_and_exclude_tasks() -> None:
    proc = ProceduralAvrGenerator(seed=1337)
    problems = proc.generate(count=10, exclude_tasks={"led_output_pb5", "i2c_master_100khz"})
    assert len(problems) == 10
    sigs = [p.constraints for p in problems]
    assert len(set(sigs)) == len(sigs)

    excluded_gen = AvrProblemGenerator(seed=0)
    excl_sigs = {
        excluded_gen.generate_problem(task_name=n).constraints
        for n in ("led_output_pb5", "i2c_master_100khz")
    }
    for p in problems:
        assert p.constraints not in excl_sigs
        v = verify_avr_program([r for _, r in p.reference_actions], p.constraints)
        assert v.solved is True


def test_mcts_smoke_on_avr_state() -> None:
    spec = AvrProblemGenerator(seed=42).generate_problem(task_name="led_output_pb5")
    state = AvrSynthesisState.from_constraints(spec.constraints, features=spec.features)

    def _uniform_eval(st, legal_actions=None):
        actions = st.get_legal_actions() if legal_actions is None else legal_actions
        if not actions:
            return {}, 0.0
        p = 1.0 / len(actions)
        return {a: p for a in actions}, 0.5

    def _uniform_batch(states):
        return [_uniform_eval(s) for s in states]

    mcts = MCTS(
        evaluator=_uniform_eval,
        config=SearchConfig(num_simulations=8, c_puct=1.5, max_steps=16),
        seed=0,
    )
    res_single = mcts.search(state)
    assert res_single.simulations_run >= 1

    res_batch = mcts.search_batch([state], num_simulations=8, batch_predict_fn=_uniform_batch)
    assert len(res_batch) == 1
    assert res_batch[0].simulations_run >= 1


def test_avr_implied_directive_closure_and_conflict_rejection() -> None:
    cart = load_cartridge("atmega328p")

    # HIGH_PB5 -> auto-adds OUT_PB5 (DDRB |= 1<<5); ADC_CH0 -> auto-adds ADC_EN (ADCSRA |= 1<<7)
    spec_combo = cart.parse_spec('{"directives": ["HIGH_PB5", "ADC_CH0", "ADC_AVCC", "ADC_PRESCALE_128"]}')
    regs_combo = {r: v for r, _m, v in spec_combo.constraints}
    assert regs_combo["DDRB"] == 32
    assert regs_combo["PORTB"] == 32
    assert regs_combo["ADMUX"] == 64
    assert regs_combo["ADCSRA"] == 135
    assert "ADC_AVCC" in spec_combo.features
    assert "ADC_EN" in spec_combo.features
    assert "GPIO_HIGH" in spec_combo.features
    assert "PB5" in spec_combo.features

    # PWM_FAST_OC0A / OC0A_DUTY_50 -> auto-adds OUT_PD6 (DDRD |= 1<<6) and TCCR0A Fast PWM + COM0A1
    spec_pwm = cart.parse_spec('{"directives": ["OC0A_DUTY_50", "PRESCALE_64"]}')
    regs_pwm = {r: v for r, _m, v in spec_pwm.constraints}
    assert regs_pwm["DDRD"] == 64
    assert regs_pwm["TCCR0A"] == 131
    assert regs_pwm["OCR0A"] == 128
    assert regs_pwm["TCCR0B"] == 3

    # PULLUP_PD2 must emit BOTH PORTD=4 AND DDRD mask=4 val=0 (matching AvrProblemGenerator)
    spec_pullup = cart.parse_spec('{"directives": ["PULLUP_PD2"]}')
    assert ("PORTD", 0xFF, 4) in spec_pullup.constraints
    assert ("DDRD", 4, 0) in spec_pullup.constraints
    assert spec_pullup.features == ("GPIO_IN_PULLUP", "PD2")

    # Conflicts after closure must raise ValueError
    with pytest.raises(ValueError, match="conflict"):
        cart.parse_spec('{"directives": ["I2C_100KHZ", "ADC_CH4"]}')
    with pytest.raises(ValueError, match="conflict"):
        cart.parse_spec('{"directives": ["PWM_FAST_OC0A", "HIGH_PD6"]}')
