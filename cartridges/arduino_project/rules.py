"""Delta-synthesis rules and legal-action masking for arduino_project.

Zero PyTorch imports allowed in cartridges/.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Any, Mapping, Sequence

from cartridges.arduino_project.boards import (
    BoardSpec,
    check_pin_allocation,
    get_board,
    is_analog_pin,
    is_digital_pin,
    is_pwm_pin,
    normalize_pin,
    pin_to_arduino_expr,
)
from cartridges.arduino_project.state import ProjectState


class ArduinoRuleID(IntEnum):
    """Discrete incremental edit rules for stateful multi-turn Arduino projects."""

    # Turn 1 primitives
    ADD_LED_OUTPUT = 0
    ADD_LED_BLINK_NONBLOCKING = 1
    ADD_LED_PWM_FADE = 2
    ADD_BUTTON_INPUT_PULLUP = 3
    ADD_SERIAL_INIT = 4

    # Turn 2+ hardware additions
    ADD_DHT_SENSOR = 5
    ADD_ULTRASONIC_HCSR04 = 6
    ADD_POTENTIOMETER_ANALOG = 7
    ADD_SERVO_OUTPUT = 8
    ADD_BUZZER_OUTPUT = 9

    # Turn 2+ wiring / linking rules
    LINK_BUTTON_TO_LED = 10
    LINK_SENSOR_THRESHOLD_TO_LED = 11
    LINK_POT_MAP_TO_PWM = 12
    LINK_SENSOR_TO_SERVO = 13
    ADD_SERIAL_LOG_VALUE = 14

    # Termination
    FINISH_TURN = 15


_DEFAULT_PIN_PREFERENCES: dict[str, tuple[str, ...]] = {
    "LED_OUT": ("D13", "D12", "D8", "D7", "D4", "D2"),
    "LED_PWM": ("D9", "D6", "D5", "D10", "D11", "D3"),
    "BUTTON_IN": ("D4", "D2", "D3", "D7", "D8", "D12"),
    "DHT_DATA": ("D2", "D4", "D7", "D8", "D12"),
    "US_TRIG": ("D7", "D8", "D4", "D2", "D12"),
    "US_ECHO": ("D8", "D7", "D4", "D2", "D12"),
    "POT_ADC": ("A0", "A1", "A2", "A3"),
    "SERVO_PWM": ("D9", "D10", "D11", "D6", "D5", "D3"),
    "BUZZER_OUT": ("D8", "D7", "D12", "D4", "D3", "D5"),
}

_SENSOR_ROLES: tuple[str, ...] = ("DHT_DATA", "US_ECHO", "POT_ADC")
_LED_ROLES: tuple[str, ...] = ("LED_OUT", "LED_PWM")


def _extract_pin_overrides(spec: Any) -> dict[str, str]:
    if spec is None:
        return {}
    raw = getattr(spec, "pin_overrides", None)
    if raw is None and isinstance(spec, Mapping):
        raw = spec.get("pin_overrides")
    if not raw:
        return {}
    if isinstance(raw, Mapping):
        return {str(k).upper(): str(v) for k, v in raw.items()}
    return {str(k).upper(): str(v) for k, v in raw}


def _extract_dht_variant(spec: Any) -> str:
    raw = getattr(spec, "dht_type", None)
    if raw is None and isinstance(spec, Mapping):
        raw = spec.get("dht_type")
    val = str(raw or "DHT22").upper()
    return val if val in ("DHT11", "DHT22") else "DHT22"


def _select_free_pin(
    state: ProjectState,
    role: str,
    *,
    require_pwm: bool = False,
    require_analog: bool = False,
    require_digital: bool = False,
    spec: Any = None,
    extra_occupied: Mapping[str, str] | None = None,
) -> str | None:
    """Pick a legal, unoccupied pin for role honoring explicit overrides first."""
    board: BoardSpec = get_board(state.board)
    occupied = state.occupied_map
    if extra_occupied:
        occupied.update(extra_occupied)

    overrides = _extract_pin_overrides(spec)
    override_pin = overrides.get(role.upper())
    if override_pin is not None:
        err = check_pin_allocation(board, occupied, override_pin, role)
        if err is not None:
            return None
        canon = normalize_pin(override_pin, board)
        if require_pwm and not is_pwm_pin(canon, board):
            return None
        if require_analog and not is_analog_pin(canon, board):
            return None
        if require_digital and not is_digital_pin(canon, board):
            return None
        return canon

    prefs = _DEFAULT_PIN_PREFERENCES.get(role, ())
    fallback = board.analog_pins if require_analog else (board.pwm_pins if require_pwm else board.digital_pins)
    for candidate in (*prefs, *fallback):
        if candidate in occupied:
            continue
        if require_pwm and not is_pwm_pin(candidate, board):
            continue
        if require_analog and not is_analog_pin(candidate, board):
            continue
        if require_digital and not is_digital_pin(candidate, board):
            continue
        return candidate
    return None


def _has_any_sensor(state: ProjectState) -> bool:
    return any(state.has_role(r) for r in _SENSOR_ROLES)


def _has_any_led(state: ProjectState) -> bool:
    return any(state.has_role(r) for r in _LED_ROLES)


def _primary_led_pin(state: ProjectState) -> str | None:
    for role in ("LED_OUT", "LED_PWM"):
        pin = state.pin_for_role(role)
        if pin is not None:
            return pin
    return None


def _primary_sensor_kind(state: ProjectState) -> str | None:
    if state.has_role("DHT_DATA"):
        return "DHT"
    if state.has_role("US_ECHO"):
        return "ULTRASONIC"
    if state.has_role("POT_ADC"):
        return "POT"
    return None


def _is_rule_legal(state: ProjectState, rule: ArduinoRuleID, spec: Any = None) -> bool:
    if state.is_terminal:
        return False

    if rule == ArduinoRuleID.FINISH_TURN:
        return True

    if rule == ArduinoRuleID.ADD_LED_OUTPUT:
        if state.has_role("LED_OUT"):
            return False
        return _select_free_pin(state, "LED_OUT", require_digital=True, spec=spec) is not None

    if rule == ArduinoRuleID.ADD_LED_BLINK_NONBLOCKING:
        if not state.has_role("LED_OUT"):
            return False
        if state.has_loop("millis() - lastBlinkMs"):
            return False
        return True

    if rule == ArduinoRuleID.ADD_LED_PWM_FADE:
        if state.has_role("LED_PWM"):
            return False
        return _select_free_pin(state, "LED_PWM", require_pwm=True, spec=spec) is not None

    if rule == ArduinoRuleID.ADD_BUTTON_INPUT_PULLUP:
        if state.has_role("BUTTON_IN"):
            return False
        return _select_free_pin(state, "BUTTON_IN", require_digital=True, spec=spec) is not None

    if rule == ArduinoRuleID.ADD_SERIAL_INIT:
        return not state.has_setup("Serial.begin(")

    if rule == ArduinoRuleID.ADD_DHT_SENSOR:
        if state.has_role("DHT_DATA") or state.has_include("DHT.h"):
            return False
        return _select_free_pin(state, "DHT_DATA", require_digital=True, spec=spec) is not None

    if rule == ArduinoRuleID.ADD_ULTRASONIC_HCSR04:
        if state.has_role("US_TRIG") or state.has_role("US_ECHO"):
            return False
        trig = _select_free_pin(state, "US_TRIG", require_digital=True, spec=spec)
        if trig is None:
            return False
        echo = _select_free_pin(
            state, "US_ECHO", require_digital=True, spec=spec, extra_occupied={trig: "US_TRIG"}
        )
        return echo is not None

    if rule == ArduinoRuleID.ADD_POTENTIOMETER_ANALOG:
        if state.has_role("POT_ADC"):
            return False
        return _select_free_pin(state, "POT_ADC", require_analog=True, spec=spec) is not None

    if rule == ArduinoRuleID.ADD_SERVO_OUTPUT:
        if state.has_role("SERVO_PWM") or state.has_include("Servo.h"):
            return False
        return _select_free_pin(state, "SERVO_PWM", require_pwm=True, spec=spec) is not None

    if rule == ArduinoRuleID.ADD_BUZZER_OUTPUT:
        if state.has_role("BUZZER_OUT"):
            return False
        return _select_free_pin(state, "BUZZER_OUT", require_digital=True, spec=spec) is not None

    if rule == ArduinoRuleID.LINK_BUTTON_TO_LED:
        if not (state.has_role("BUTTON_IN") and _has_any_led(state)):
            return False
        return not state.has_loop("digitalRead(BUTTON_PIN)")

    if rule == ArduinoRuleID.LINK_SENSOR_THRESHOLD_TO_LED:
        if not (_has_any_sensor(state) and _has_any_led(state)):
            return False
        return not state.has_loop("// sensor threshold -> LED")

    if rule == ArduinoRuleID.LINK_POT_MAP_TO_PWM:
        if not (state.has_role("POT_ADC") and state.has_role("LED_PWM")):
            return False
        return not state.has_loop("analogWrite(LED_PWM_PIN, pwmVal)")

    if rule == ArduinoRuleID.LINK_SENSOR_TO_SERVO:
        if not (_has_any_sensor(state) and state.has_role("SERVO_PWM")):
            return False
        return not state.has_loop("servo.write(servoAngle)")

    if rule == ArduinoRuleID.ADD_SERIAL_LOG_VALUE:
        if not (state.has_setup("Serial.begin(") and _has_any_sensor(state)):
            return False
        return not state.has_loop("Serial.println(")

    return False


def get_legal_actions(
    state: ProjectState,
    spec: Any = None,
) -> list[tuple[tuple[int, ...], ArduinoRuleID]]:
    """Return legal (node_path, rule_id) actions preserving pin and dependency invariants."""
    if state.is_terminal:
        return []
    node_path = (0,)
    return [(node_path, rule) for rule in ArduinoRuleID if _is_rule_legal(state, rule, spec=spec)]


def _strip_autonomous_led_writers(
    state: ProjectState,
    target_var: str,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Remove autonomous blink/fade writer blocks for target_var and prune unused blink globals."""
    kept_loop: list[str] = []
    for stmt in state.loop_stmts:
        is_blink_block = "lastBlinkMs" in stmt and f"digitalWrite({target_var}," in stmt
        is_fade_block = f"analogWrite({target_var}," in stmt and "map(potRaw" not in stmt
        if is_blink_block or is_fade_block:
            continue
        kept_loop.append(stmt)

    remaining_code = "\n".join(kept_loop)
    kept_globals: list[str] = []
    for g_stmt in state.globals_ast:
        if "lastBlinkMs" in g_stmt and "lastBlinkMs" not in remaining_code:
            continue
        if "ledState" in g_stmt and "ledState" not in remaining_code:
            continue
        kept_globals.append(g_stmt)

    return tuple(kept_globals), tuple(kept_loop)


def _replace_loop_and_globals(
    state: ProjectState,
    *,
    globals_ast: tuple[str, ...],
    loop_stmts: tuple[str, ...],
    add_loop: tuple[str, ...],
    action: tuple[int, int],
) -> ProjectState:
    merged_loop = tuple(dict.fromkeys((*loop_stmts, *add_loop)))
    return ProjectState(
        board=state.board,
        includes=state.includes,
        occupied_pins=state.occupied_pins,
        globals_ast=globals_ast,
        setup_stmts=state.setup_stmts,
        loop_stmts=merged_loop,
        turn=state.turn,
        history=(*state.history, action),
        spec_features=state.spec_features,
        is_terminal=state.is_terminal,
        max_steps=state.max_steps,
        max_seq_len=state.max_seq_len,
        is_solved=state.is_solved,
        pass_ratio=state.pass_ratio,
        soft_score=state.soft_score,
        verify_result=state.verify_result,
        turn_requirements=state.turn_requirements,
        pin_overrides=state.pin_overrides,
        dht_type=state.dht_type,
    )


def apply_rule(
    state: ProjectState,
    rule_id: ArduinoRuleID | int,
    spec: Any = None,
) -> ProjectState:
    """Purely apply an ArduinoRuleID delta to state, raising ValueError on illegal edits."""
    rule = ArduinoRuleID(int(rule_id))
    action_rec = (state.turn, int(rule))

    if state.is_terminal:
        raise ValueError(f"Cannot apply {rule.name} to a terminal ProjectState")

    if rule == ArduinoRuleID.FINISH_TURN:
        return state.next_state(action=action_rec, is_terminal=True)

    if rule == ArduinoRuleID.ADD_LED_OUTPUT:
        pin = _select_free_pin(state, "LED_OUT", require_digital=True, spec=spec)
        if pin is None:
            raise ValueError("No legal free digital pin available for LED_OUT (conflict or full)")
        if state.has_role("LED_OUT"):
            raise ValueError("LED_OUT is already configured in ProjectState")
        expr = pin_to_arduino_expr(pin, state.board)
        return state.next_state(
            add_pins=((pin, "LED_OUT"),),
            add_globals=(f"const int LED_PIN = {expr};",),
            add_setup=("pinMode(LED_PIN, OUTPUT);",),
            action=action_rec,
        )

    if rule == ArduinoRuleID.ADD_LED_BLINK_NONBLOCKING:
        if not state.has_role("LED_OUT"):
            raise ValueError("ADD_LED_BLINK_NONBLOCKING requires LED_OUT first")
        if state.has_loop("millis() - lastBlinkMs"):
            raise ValueError("Non-blocking LED blink is already present")
        blink_block = (
            "unsigned long nowMs = millis();\n"
            "if (nowMs - lastBlinkMs >= 500UL) {\n"
            "    lastBlinkMs = nowMs;\n"
            "    ledState = !ledState;\n"
            "    digitalWrite(LED_PIN, ledState);\n"
            "}"
        )
        return state.next_state(
            add_globals=("unsigned long lastBlinkMs = 0;", "bool ledState = false;"),
            add_loop=(blink_block,),
            action=action_rec,
        )

    if rule == ArduinoRuleID.ADD_LED_PWM_FADE:
        if state.has_role("LED_PWM"):
            raise ValueError("LED_PWM is already configured in ProjectState")
        pin = _select_free_pin(state, "LED_PWM", require_pwm=True, spec=spec)
        if pin is None:
            raise ValueError("No legal free PWM pin available for LED_PWM")
        expr = pin_to_arduino_expr(pin, state.board)
        return state.next_state(
            add_pins=((pin, "LED_PWM"),),
            add_globals=(f"const int LED_PWM_PIN = {expr};",),
            add_setup=("pinMode(LED_PWM_PIN, OUTPUT);",),
            action=action_rec,
        )

    if rule == ArduinoRuleID.ADD_BUTTON_INPUT_PULLUP:
        if state.has_role("BUTTON_IN"):
            raise ValueError("BUTTON_IN is already configured in ProjectState")
        pin = _select_free_pin(state, "BUTTON_IN", require_digital=True, spec=spec)
        if pin is None:
            raise ValueError("No legal free digital pin available for BUTTON_IN")
        expr = pin_to_arduino_expr(pin, state.board)
        return state.next_state(
            add_pins=((pin, "BUTTON_IN"),),
            add_globals=(f"const int BUTTON_PIN = {expr};",),
            add_setup=("pinMode(BUTTON_PIN, INPUT_PULLUP);",),
            action=action_rec,
        )

    if rule == ArduinoRuleID.ADD_SERIAL_INIT:
        if state.has_setup("Serial.begin("):
            raise ValueError("Serial.begin(9600) is already initialized")
        return state.next_state(
            add_setup=("Serial.begin(9600);",),
            action=action_rec,
        )

    if rule == ArduinoRuleID.ADD_DHT_SENSOR:
        if state.has_role("DHT_DATA") or state.has_include("DHT.h"):
            raise ValueError("DHT sensor is already configured")
        pin = _select_free_pin(state, "DHT_DATA", require_digital=True, spec=spec)
        if pin is None:
            raise ValueError("No legal free digital pin available for DHT_DATA")
        variant = _extract_dht_variant(spec)
        expr = pin_to_arduino_expr(pin, state.board)
        return state.next_state(
            includes=("DHT.h",),
            add_pins=((pin, "DHT_DATA"),),
            add_globals=(
                f"const int DHT_PIN = {expr};",
                f"DHT dht(DHT_PIN, {variant});",
            ),
            add_setup=("dht.begin();",),
            add_loop=("float tempC = dht.readTemperature();",),
            action=action_rec,
        )

    if rule == ArduinoRuleID.ADD_ULTRASONIC_HCSR04:
        if state.has_role("US_TRIG") or state.has_role("US_ECHO"):
            raise ValueError("HC-SR04 ultrasonic sensor is already configured")
        trig = _select_free_pin(state, "US_TRIG", require_digital=True, spec=spec)
        if trig is None:
            raise ValueError("No legal free digital pin available for US_TRIG")
        echo = _select_free_pin(
            state, "US_ECHO", require_digital=True, spec=spec, extra_occupied={trig: "US_TRIG"}
        )
        if echo is None:
            raise ValueError("No legal free digital pin available for US_ECHO")
        trig_expr = pin_to_arduino_expr(trig, state.board)
        echo_expr = pin_to_arduino_expr(echo, state.board)
        us_loop = (
            "digitalWrite(TRIG_PIN, LOW);\n"
            "delayMicroseconds(2);\n"
            "digitalWrite(TRIG_PIN, HIGH);\n"
            "delayMicroseconds(10);\n"
            "digitalWrite(TRIG_PIN, LOW);\n"
            "long durationUs = pulseIn(ECHO_PIN, HIGH, 30000UL);\n"
            "float distanceCm = durationUs * 0.0343f / 2.0f;"
        )
        return state.next_state(
            add_pins=((trig, "US_TRIG"), (echo, "US_ECHO")),
            add_globals=(
                f"const int TRIG_PIN = {trig_expr};",
                f"const int ECHO_PIN = {echo_expr};",
            ),
            add_setup=(
                "pinMode(TRIG_PIN, OUTPUT);",
                "pinMode(ECHO_PIN, INPUT);",
            ),
            add_loop=(us_loop,),
            action=action_rec,
        )

    if rule == ArduinoRuleID.ADD_POTENTIOMETER_ANALOG:
        if state.has_role("POT_ADC"):
            raise ValueError("POT_ADC is already configured")
        pin = _select_free_pin(state, "POT_ADC", require_analog=True, spec=spec)
        if pin is None:
            raise ValueError("No legal free analog pin available for POT_ADC")
        return state.next_state(
            add_pins=((pin, "POT_ADC"),),
            add_globals=(f"const int POT_PIN = {pin};",),
            add_loop=("int potRaw = analogRead(POT_PIN);",),
            action=action_rec,
        )

    if rule == ArduinoRuleID.ADD_SERVO_OUTPUT:
        if state.has_role("SERVO_PWM") or state.has_include("Servo.h"):
            raise ValueError("Servo is already configured")
        pin = _select_free_pin(state, "SERVO_PWM", require_pwm=True, spec=spec)
        if pin is None:
            raise ValueError("No legal free PWM pin available for SERVO_PWM")
        expr = pin_to_arduino_expr(pin, state.board)
        return state.next_state(
            includes=("Servo.h",),
            add_pins=((pin, "SERVO_PWM"),),
            add_globals=(f"const int SERVO_PIN = {expr};", "Servo servo;"),
            add_setup=("servo.attach(SERVO_PIN);",),
            action=action_rec,
        )

    if rule == ArduinoRuleID.ADD_BUZZER_OUTPUT:
        if state.has_role("BUZZER_OUT"):
            raise ValueError("BUZZER_OUT is already configured")
        pin = _select_free_pin(state, "BUZZER_OUT", require_digital=True, spec=spec)
        if pin is None:
            raise ValueError("No legal free digital pin available for BUZZER_OUT")
        expr = pin_to_arduino_expr(pin, state.board)
        return state.next_state(
            add_pins=((pin, "BUZZER_OUT"),),
            add_globals=(f"const int BUZZER_PIN = {expr};",),
            add_setup=("pinMode(BUZZER_PIN, OUTPUT);",),
            action=action_rec,
        )

    if rule == ArduinoRuleID.LINK_BUTTON_TO_LED:
        if not (state.has_role("BUTTON_IN") and _has_any_led(state)):
            raise ValueError("LINK_BUTTON_TO_LED requires both BUTTON_IN and an LED")
        if state.has_loop("digitalRead(BUTTON_PIN)"):
            raise ValueError("Button-to-LED link is already present")
        target = "LED_PIN" if state.has_role("LED_OUT") else "LED_PWM_PIN"
        new_globals, new_loop = _strip_autonomous_led_writers(state, target)
        return _replace_loop_and_globals(
            state,
            globals_ast=new_globals,
            loop_stmts=new_loop,
            add_loop=(f"digitalWrite({target}, digitalRead(BUTTON_PIN) == LOW ? HIGH : LOW);",),
            action=action_rec,
        )

    if rule == ArduinoRuleID.LINK_SENSOR_THRESHOLD_TO_LED:
        if not (_has_any_sensor(state) and _has_any_led(state)):
            raise ValueError("LINK_SENSOR_THRESHOLD_TO_LED requires both a sensor and an LED")
        if state.has_loop("// sensor threshold -> LED"):
            raise ValueError("Sensor threshold link is already present")
        target = "LED_PIN" if state.has_role("LED_OUT") else "LED_PWM_PIN"
        sensor = _primary_sensor_kind(state)
        if sensor == "DHT":
            cond = "!isnan(tempC) && tempC >= 28.0f"
        elif sensor == "ULTRASONIC":
            cond = "durationUs > 0 && distanceCm < 20.0f"
        else:
            cond = "potRaw > 512"
        block = (
            "// sensor threshold -> LED\n"
            f"digitalWrite({target}, ({cond}) ? HIGH : LOW);"
        )
        new_globals, new_loop = _strip_autonomous_led_writers(state, target)
        return _replace_loop_and_globals(
            state,
            globals_ast=new_globals,
            loop_stmts=new_loop,
            add_loop=(block,),
            action=action_rec,
        )

    if rule == ArduinoRuleID.LINK_POT_MAP_TO_PWM:
        if not (state.has_role("POT_ADC") and state.has_role("LED_PWM")):
            raise ValueError("LINK_POT_MAP_TO_PWM requires both POT_ADC and LED_PWM")
        if state.has_loop("analogWrite(LED_PWM_PIN, pwmVal)"):
            raise ValueError("Pot-to-PWM link is already present")
        block = (
            "int pwmVal = map(potRaw, 0, 1023, 0, 255);\n"
            "analogWrite(LED_PWM_PIN, pwmVal);"
        )
        new_globals, new_loop = _strip_autonomous_led_writers(state, "LED_PWM_PIN")
        return _replace_loop_and_globals(
            state,
            globals_ast=new_globals,
            loop_stmts=new_loop,
            add_loop=(block,),
            action=action_rec,
        )

    if rule == ArduinoRuleID.LINK_SENSOR_TO_SERVO:
        if not (_has_any_sensor(state) and state.has_role("SERVO_PWM")):
            raise ValueError("LINK_SENSOR_TO_SERVO requires both a sensor and SERVO_PWM")
        if state.has_loop("servo.write(servoAngle)"):
            raise ValueError("Sensor-to-Servo link is already present")
        sensor = _primary_sensor_kind(state)
        if sensor == "POT":
            expr = "map(potRaw, 0, 1023, 0, 180)"
        elif sensor == "ULTRASONIC":
            expr = "constrain((int)map((long)distanceCm, 5, 50, 0, 180), 0, 180)"
        else:
            expr = "isnan(tempC) ? 90 : constrain((int)map((long)tempC, 15, 40, 0, 180), 0, 180)"
        block = (
            f"int servoAngle = {expr};\n"
            "servo.write(servoAngle);"
        )
        return state.next_state(add_loop=(block,), action=action_rec)

    if rule == ArduinoRuleID.ADD_SERIAL_LOG_VALUE:
        if not (state.has_setup("Serial.begin(") and _has_any_sensor(state)):
            raise ValueError("ADD_SERIAL_LOG_VALUE requires Serial.begin() and a sensor")
        if state.has_loop("Serial.println("):
            raise ValueError("Serial logging is already present")
        sensor = _primary_sensor_kind(state)
        var = {"DHT": "tempC", "ULTRASONIC": "distanceCm", "POT": "potRaw"}[sensor or "POT"]
        return state.next_state(
            add_loop=(f"Serial.println({var});",),
            action=action_rec,
        )

    raise ValueError(f"Unhandled ArduinoRuleID: {rule!r}")
