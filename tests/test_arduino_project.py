"""Unit tests for Cartridge #5: cartridges/arduino_project/."""

from __future__ import annotations

import random
import subprocess
import sys

import pytest

from cartridges import (
    CartridgeManifest,
    CartridgeProtocol,
    EncodedTree,
    VerificationResult,
    get_manifest,
    list_cartridges,
    load_cartridge,
)
from cartridges.arduino_project import (
    ARDUINO_UNO,
    ARDUINO_VOCAB,
    LIBRARIES,
    ArduinoProblemSpec,
    ArduinoRuleID,
    ProjectState,
    apply_rule,
    check_pin_allocation,
    get_legal_actions,
    is_analog_pin,
    is_digital_pin,
    is_pwm_pin,
    normalize_pin,
)


def test_arduino_project_is_strictly_pytorch_free() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import cartridges.arduino_project; "
                "assert 'torch' not in sys.modules, 'torch was imported!'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


def test_registry_discovers_arduino_project_and_manifest_matches() -> None:
    assert "arduino_project" in list_cartridges()
    manifest = get_manifest("arduino_project")
    assert isinstance(manifest, CartridgeManifest)
    assert manifest.name == "arduino_project"
    assert manifest.version == "0.1.0"
    assert manifest.vocab_size == len(ARDUINO_VOCAB)
    assert manifest.num_rules == len(ArduinoRuleID)
    assert manifest.default_adapter_path == "checkpoints/adapters/arduino_project_v50.pt"

    cart = load_cartridge("arduino_project")
    assert isinstance(cart, CartridgeProtocol)


def test_board_manifest_and_library_specs() -> None:
    assert ARDUINO_UNO.board_id == "arduino:avr:uno"
    assert ARDUINO_UNO.mcu == "ATmega328P"
    assert ARDUINO_UNO.digital_pins == tuple(f"D{i}" for i in range(2, 14))
    assert ARDUINO_UNO.analog_pins == tuple(f"A{i}" for i in range(6))
    assert ARDUINO_UNO.pwm_pins == ("D3", "D5", "D6", "D9", "D10", "D11")
    assert ARDUINO_UNO.i2c_pins == ("A4", "A5")
    assert ARDUINO_UNO.spi_pins == ("D10", "D11", "D12", "D13")

    for hdr in ("Arduino.h", "Wire.h", "DHT.h", "Servo.h", "LiquidCrystal_I2C.h"):
        assert hdr in LIBRARIES

    assert normalize_pin(13) == "D13"
    assert normalize_pin("sda") == "A4"
    assert normalize_pin("scl") == "A5"
    assert is_pwm_pin(9) is True
    assert is_pwm_pin(13) is False
    assert is_analog_pin("A0") is True
    assert is_digital_pin("D2") is True

    with pytest.raises(ValueError):
        normalize_pin("D1")  # reserved UART RX


def test_project_state_immutability_and_pin_contract() -> None:
    s1 = ProjectState().next_state(
        add_pins=(("D13", "LED_OUT"),),
        add_globals=("const int LED_PIN = 13;",),
        add_setup=("pinMode(LED_PIN, OUTPUT);",),
    )
    assert hash(s1) == hash(s1)
    assert s1.canonical_key == s1.canonical_key
    assert s1.occupied_map == {"D13": "LED_OUT"}

    with pytest.raises(ValueError, match="Pin conflict"):
        s1.next_state(add_pins=(("D13", "BUTTON_IN"),))

    with pytest.raises(ValueError, match="Pin conflict"):
        ProjectState(occupied_pins=(("D13", "LED_OUT"), ("13", "SERVO_PWM")))

    err = check_pin_allocation(ARDUINO_UNO, s1.occupied_map, "D13", "DHT_DATA")
    assert err is not None and "conflict" in err.lower()


def test_prerequisite_masking_and_duplicate_guards() -> None:
    empty = ProjectState()
    legal_rules = {r for _p, r in get_legal_actions(empty)}

    # Links & dependent rules must be masked out on empty state
    assert ArduinoRuleID.ADD_LED_BLINK_NONBLOCKING not in legal_rules
    assert ArduinoRuleID.LINK_BUTTON_TO_LED not in legal_rules
    assert ArduinoRuleID.LINK_SENSOR_THRESHOLD_TO_LED not in legal_rules
    assert ArduinoRuleID.LINK_POT_MAP_TO_PWM not in legal_rules
    assert ArduinoRuleID.LINK_SENSOR_TO_SERVO not in legal_rules
    assert ArduinoRuleID.ADD_SERIAL_LOG_VALUE not in legal_rules
    assert ArduinoRuleID.FINISH_TURN in legal_rules

    # Adding LED enables blink, prevents duplicate LED
    s_led = apply_rule(empty, ArduinoRuleID.ADD_LED_OUTPUT)
    rules_after_led = {r for _p, r in get_legal_actions(s_led)}
    assert ArduinoRuleID.ADD_LED_OUTPUT not in rules_after_led
    assert ArduinoRuleID.ADD_LED_BLINK_NONBLOCKING in rules_after_led
    assert ArduinoRuleID.LINK_SENSOR_THRESHOLD_TO_LED not in rules_after_led

    # Duplicate Serial.begin(9600) is masked out
    s_ser = apply_rule(s_led, ArduinoRuleID.ADD_SERIAL_INIT)
    assert ArduinoRuleID.ADD_SERIAL_INIT not in {r for _p, r in get_legal_actions(s_ser)}
    with pytest.raises(ValueError, match="Serial.begin"):
        apply_rule(s_ser, ArduinoRuleID.ADD_SERIAL_INIT)

    # Pin override targeting occupied D13 masks out ADD_BUTTON_INPUT_PULLUP
    conflict_spec = ArduinoProblemSpec(
        problem_id="conflict_test",
        tier=2,
        task_name="conflict_test",
        io_examples=(),
        pin_overrides=(("BUTTON_IN", "D13"),),
    )
    rules_conflict = {r for _p, r in get_legal_actions(s_ser, spec=conflict_spec)}
    assert ArduinoRuleID.ADD_BUTTON_INPUT_PULLUP not in rules_conflict
    with pytest.raises(ValueError):
        apply_rule(s_ser, ArduinoRuleID.ADD_BUTTON_INPUT_PULLUP, spec=conflict_spec)


def test_multiturn_delta_edit_and_render_ino() -> None:
    cart = load_cartridge("arduino_project")
    spec_t1 = ArduinoProblemSpec(
        problem_id="t1_led",
        tier=1,
        task_name="t1_led",
        io_examples=((("board",), "arduino:avr:uno"),),
        requirements={
            "roles": ("LED_OUT",),
            "setup_contains": ("Serial.begin(9600);",),
            "loop_contains": ("millis()",),
            "nonblocking": True,
        },
        features=("LED", "BLINK_NONBLOCKING", "SERIAL"),
    )

    state = cart.initial_state(spec_t1)
    state = apply_rule(state, ArduinoRuleID.ADD_LED_OUTPUT)
    state = apply_rule(state, ArduinoRuleID.ADD_LED_BLINK_NONBLOCKING)
    state = apply_rule(state, ArduinoRuleID.ADD_SERIAL_INIT)
    state = apply_rule(state, ArduinoRuleID.FINISH_TURN)

    v1 = cart.verify(state, spec_t1)
    assert isinstance(v1, VerificationResult)
    assert v1.solved is True

    # Turn 2: advance_turn preserves D13 LED & Serial, adds DHT + threshold link + log
    spec_t2 = ArduinoProblemSpec(
        problem_id="t2_dht",
        tier=2,
        task_name="t2_dht",
        io_examples=((("turn",), 2),),
        turn=2,
        requirements={
            "includes": ("DHT.h",),
            "roles": ("LED_OUT", "DHT_DATA"),
            "preserve_pins": (("D13", "LED_OUT"),),
            "loop_contains": ("dht.readTemperature()", "Serial.println(tempC);", "// sensor threshold -> LED"),
            "nonblocking": True,
        },
        features=("DHT", "LINK_THRESHOLD"),
    )
    state2 = cart.next_turn(state, spec_t2)
    assert state2.turn == 2
    assert not cart.is_terminal(state2)
    assert state2.occupied_map["D13"] == "LED_OUT"

    state2 = apply_rule(state2, ArduinoRuleID.ADD_DHT_SENSOR)
    state2 = apply_rule(state2, ArduinoRuleID.LINK_SENSOR_THRESHOLD_TO_LED)
    state2 = apply_rule(state2, ArduinoRuleID.ADD_SERIAL_LOG_VALUE)
    state2 = apply_rule(state2, ArduinoRuleID.FINISH_TURN)

    assert state2.occupied_map["D13"] == "LED_OUT"
    assert state2.occupied_map["D2"] == "DHT_DATA"
    v2 = cart.verify(state2, spec_t2)
    assert v2.solved is True

    ino = cart.render(state2)
    assert "#include <DHT.h>" in ino
    assert "void setup()" in ino
    assert "void loop()" in ino
    assert "Serial.begin(9600);" in ino
    assert "dht.begin();" in ino

    enc = cart.encode(state2)
    assert isinstance(enc, EncodedTree)
    assert len(enc.tokens) == len(enc.depths) == len(enc.parent_indices) > 0


def test_generator_round_trip_tiers_1_and_2() -> None:
    cart = load_cartridge("arduino_project")
    rng = random.Random(42)

    for tier in (1, 2):
        for _ in range(4):
            spec = cart.generate_problem(rng, tier=tier)
            state = cart.initial_state(spec)
            for action in spec.reference_actions:
                legal_ids = {int(r) for _p, r in cart.legal_actions(state, spec=spec)}
                assert int(action[1]) in legal_ids, f"Action {action} not legal in {spec.problem_id}"
                state = cart.step(state, action, spec=spec)
            assert cart.is_terminal(state)
            res = cart.verify(state, spec)
            assert res.solved is True, f"{spec.problem_id} failed: {res.error}"


def test_parse_spec_json() -> None:
    cart = load_cartridge("arduino_project")
    spec = cart.parse_spec(
        '{"board":"arduino:avr:uno","turn":2,"requirements":{"includes":["DHT.h"]},"pin_overrides":{"DHT_DATA":"D4"}}'
    )
    assert spec.board == "arduino:avr:uno"
    assert spec.turn == 2
    assert spec.requirements == {"includes": ["DHT.h"]}
    assert spec.pin_overrides == (("DHT_DATA", "D4"),)

    with pytest.raises(ValueError):
        cart.parse_spec("")


def test_tier3_chained_trajectories_and_parity() -> None:
    from cartridges.arduino_project.generator import ArduinoProblemGenerator

    cart = load_cartridge("arduino_project")
    gen = ArduinoProblemGenerator(seed=0)

    for chain_name in ("dht_led", "pot_pwm"):
        chain = gen.generate_tier3_chain(chain_name)
        assert len(chain) == 3
        carried: ProjectState | None = None
        for turn_idx, spec in enumerate(chain, start=1):
            assert spec.turn == turn_idx
            if carried is None:
                state = cart.initial_state(spec)
            else:
                state = cart.next_turn(carried, spec)
            for action in spec.reference_actions:
                legal = cart.legal_actions(state, spec=spec)
                legal_ids = {int(r) for _p, r in legal}
                assert int(action[1]) in legal_ids, f"{spec.problem_id} missing {action}"
                tids, deps, parents, path_to_pos = state.to_tensors_with_paths(max_seq_len=384)
                assert len(tids) == len(deps) == len(parents) > 0
                assert action[0] in path_to_pos
                assert 0 <= path_to_pos[action[0]] < len(tids)
                state = cart.step(state, action, spec=spec)
            assert cart.is_terminal(state)
            res = cart.verify(state, spec)
            assert res.solved is True, f"{spec.problem_id} failed: {res.error}"
            carried = state

    # Also test random tier=3 sampling
    rng = random.Random(123)
    for _ in range(6):
        spec = cart.generate_problem(rng, tier=3)
        assert spec.tier == 3
        state = cart.initial_state(spec)
        for action in spec.reference_actions:
            state = cart.step(state, action, spec=spec)
        assert cart.verify(state, spec).solved is True


def test_compile_check_graceful_skip_when_cli_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    from cartridges.arduino_project import ArduinoVerificationResult

    monkeypatch.setattr("cartridges.arduino_project.verifier.shutil.which", lambda _cmd: None)
    cart = load_cartridge("arduino_project")
    spec = cart.generate_problem(random.Random(1), tier=1)
    state = cart.initial_state(spec)
    for action in spec.reference_actions:
        state = cart.step(state, action, spec=spec)

    res = cart.verify(state, spec, compile_check=True)
    assert isinstance(res, ArduinoVerificationResult)
    assert res.solved is True
    assert res.compiled is None
    assert res.compile_stderr is None


def test_single_writer_led_ownership_across_turns() -> None:
    """Turn 3 LINK_SENSOR_THRESHOLD_TO_LED must replace Turn 1's autonomous blink writer."""
    cart = load_cartridge("arduino_project")
    s1 = ProjectState()
    s1 = apply_rule(s1, ArduinoRuleID.ADD_LED_OUTPUT)
    s1 = apply_rule(s1, ArduinoRuleID.ADD_LED_BLINK_NONBLOCKING)
    s1 = apply_rule(s1, ArduinoRuleID.FINISH_TURN)
    assert s1.has_loop("lastBlinkMs")
    assert s1.has_global("lastBlinkMs")

    s2 = cart.next_turn(s1)
    s2 = apply_rule(s2, ArduinoRuleID.ADD_DHT_SENSOR)
    s2 = apply_rule(s2, ArduinoRuleID.ADD_SERIAL_INIT)
    s2 = apply_rule(s2, ArduinoRuleID.FINISH_TURN)

    s3 = cart.next_turn(s2)
    s3 = apply_rule(s3, ArduinoRuleID.LINK_SENSOR_THRESHOLD_TO_LED)
    s3 = apply_rule(s3, ArduinoRuleID.ADD_SERIAL_LOG_VALUE)
    s3 = apply_rule(s3, ArduinoRuleID.FINISH_TURN)

    ino = s3.render_ino()
    assert ino.count("digitalWrite(LED_PIN,") == 1
    assert "lastBlinkMs" not in ino
    assert "ledState" not in ino
    assert s3.occupied_map["D13"] == "LED_OUT"
    assert s3.has_global("const int LED_PIN = 13;")
    assert s3.has_setup("pinMode(LED_PIN, OUTPUT);")

    res = cart.verify(
        s3,
        {
            "requirements": {
                "includes": ("DHT.h",),
                "roles": ("LED_OUT", "DHT_DATA"),
                "preserve_pins": (("D13", "LED_OUT"), ("D2", "DHT_DATA")),
                "loop_contains": ("// sensor threshold -> LED", "Serial.println(tempC);"),
                "nonblocking": True,
            }
        },
    )
    assert res.solved is True, f"Expected solved, got: {res.error}"


def test_verify_rejects_competing_led_writers() -> None:
    """Verifier must reject states where two independent loop statements write LED_PIN."""
    from cartridges.arduino_project import verify_project_state

    bad_state = ProjectState(
        occupied_pins=(("D13", "LED_OUT"),),
        globals_ast=("const int LED_PIN = 13;", "unsigned long lastBlinkMs = 0;", "bool ledState = false;"),
        setup_stmts=("pinMode(LED_PIN, OUTPUT);",),
        loop_stmts=(
            "unsigned long nowMs = millis();\n"
            "if (nowMs - lastBlinkMs >= 500UL) {\n"
            "    lastBlinkMs = nowMs;\n"
            "    ledState = !ledState;\n"
            "    digitalWrite(LED_PIN, ledState);\n"
            "}",
            "// sensor threshold -> LED\ndigitalWrite(LED_PIN, HIGH);",
        ),
    )
    res = verify_project_state(bad_state)
    assert res.solved is False
    assert res.error is not None
    assert "Competing writers to LED_PIN" in res.error


def test_verify_tolerates_flipped_role_to_pin_assignments() -> None:
    from cartridges.arduino_project import verify_project_state

    st = ProjectState(
        occupied_pins=(("D12", "US_TRIG"), ("D13", "US_ECHO")),
        globals_ast=("const int TRIG_PIN = 12;", "const int ECHO_PIN = 13;"),
        setup_stmts=("pinMode(TRIG_PIN, OUTPUT);", "pinMode(ECHO_PIN, INPUT);"),
        loop_stmts=("long d = pulseIn(ECHO_PIN, HIGH, 30000UL);",),
    )
    res = verify_project_state(
        st,
        {
            "requirements": {
                "pin_assignments": {"US_TRIG": "D12", "US_ECHO": "D13"},
                "preserve_pins": [("US_TRIG", "D12"), ("US_ECHO", "D13")],
            }
        },
    )
    assert res.solved is True, res.error


def test_verify_accepts_serial_in_roles_when_serial_initialized() -> None:
    from cartridges.arduino_project import verify_project_state

    st_with_serial = ProjectState(
        includes=("DHT.h",),
        occupied_pins=(("D13", "LED_OUT"), ("D2", "DHT_DATA")),
        globals_ast=("const int LED_PIN = 13;", "const int DHT_PIN = 2;", "DHT dht(DHT_PIN, DHT22);"),
        setup_stmts=("pinMode(LED_PIN, OUTPUT);", "dht.begin();", "Serial.begin(9600);"),
        loop_stmts=("float tempC = dht.readTemperature();", "Serial.println(tempC);"),
    )
    res_ok = verify_project_state(st_with_serial, {"requirements": {"roles": ["LED", "SERIAL", "DHT"]}})
    assert res_ok.solved is True, res_ok.error

    st_no_serial = ProjectState(
        includes=("DHT.h",),
        occupied_pins=(("D13", "LED_OUT"), ("D2", "DHT_DATA")),
        setup_stmts=("pinMode(LED_PIN, OUTPUT);", "dht.begin();"),
    )
    res_fail = verify_project_state(st_no_serial, {"requirements": {"roles": ["LED", "SERIAL", "DHT"]}})
    assert res_fail.solved is False
