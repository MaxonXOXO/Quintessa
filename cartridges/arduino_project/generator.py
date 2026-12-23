"""Multi-turn problem generator for the arduino_project cartridge.

Zero PyTorch imports allowed in cartridges/.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Any

from cartridges.arduino_project.rules import ArduinoRuleID
from cartridges.arduino_project.state import ProjectState
from cartridges.base import ProblemSpec


@dataclass(frozen=True)
class ArduinoProblemSpec(ProblemSpec):
    """ProblemSpec extended with multi-turn Arduino requirements and pin contracts."""

    board: str = "arduino:avr:uno"
    turn: int = 1
    base_state: ProjectState | None = None
    requirements: dict[str, Any] = field(default_factory=dict)
    pin_overrides: tuple[tuple[str, str], ...] = ()
    dht_type: str = "DHT22"
    features: tuple[str, ...] = ()


class ArduinoProblemGenerator:
    """Deterministic generator producing verifiable 1-, 2-, and 3-turn scenarios."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def generate_tier3_chain(
        self,
        chain_name: str = "dht_led",
    ) -> tuple[ArduinoProblemSpec, ArduinoProblemSpec, ArduinoProblemSpec]:
        """Return a verified 3-turn chained project trajectory."""
        if chain_name == "pot_pwm":
            t1 = ArduinoProblemSpec(
                problem_id="t3_pot_pwm_turn1",
                tier=3,
                task_name="t3_pot_pwm_turn1",
                io_examples=((("turn",), 1),),
                turn=1,
                reference_actions=(
                    ((0,), int(ArduinoRuleID.ADD_LED_PWM_FADE)),
                    ((0,), int(ArduinoRuleID.FINISH_TURN)),
                ),
                requirements={
                    "roles": ("LED_PWM",),
                    "pin_assignments": {"D9": "LED_PWM"},
                },
                pin_overrides=(("LED_PWM", "D9"),),
                features=("PWM_LED",),
            )
            base_t2 = ProjectState(
                board="arduino:avr:uno",
                occupied_pins=(("D9", "LED_PWM"),),
                globals_ast=("const int LED_PWM_PIN = 9;",),
                setup_stmts=("pinMode(LED_PWM_PIN, OUTPUT);",),
                turn=2,
                history=((1, int(ArduinoRuleID.ADD_LED_PWM_FADE)),),
            )
            t2 = ArduinoProblemSpec(
                problem_id="t3_pot_pwm_turn2",
                tier=3,
                task_name="t3_pot_pwm_turn2",
                io_examples=((("turn",), 2),),
                turn=2,
                base_state=base_t2,
                reference_actions=(
                    ((0,), int(ArduinoRuleID.ADD_POTENTIOMETER_ANALOG)),
                    ((0,), int(ArduinoRuleID.ADD_SERIAL_INIT)),
                    ((0,), int(ArduinoRuleID.FINISH_TURN)),
                ),
                requirements={
                    "roles": ("LED_PWM", "POT_ADC"),
                    "preserve_pins": (("D9", "LED_PWM"),),
                    "setup_contains": ("Serial.begin(9600);",),
                    "loop_contains": ("analogRead(POT_PIN);",),
                },
                pin_overrides=(("POT_ADC", "A0"),),
                features=("PWM_LED", "POT", "SERIAL"),
            )
            base_t3 = base_t2.next_state(
                add_pins=(("A0", "POT_ADC"),),
                add_globals=("const int POT_PIN = A0;",),
                add_setup=("Serial.begin(9600);",),
                add_loop=("int potRaw = analogRead(POT_PIN);",),
                turn=3,
            ).next_state(
                action=(2, int(ArduinoRuleID.ADD_POTENTIOMETER_ANALOG)),
            ).next_state(
                action=(2, int(ArduinoRuleID.ADD_SERIAL_INIT)),
            )
            t3 = ArduinoProblemSpec(
                problem_id="t3_pot_pwm_turn3",
                tier=3,
                task_name="t3_pot_pwm_turn3",
                io_examples=((("turn",), 3),),
                turn=3,
                base_state=base_t3,
                reference_actions=(
                    ((0,), int(ArduinoRuleID.LINK_POT_MAP_TO_PWM)),
                    ((0,), int(ArduinoRuleID.ADD_SERIAL_LOG_VALUE)),
                    ((0,), int(ArduinoRuleID.FINISH_TURN)),
                ),
                requirements={
                    "roles": ("LED_PWM", "POT_ADC"),
                    "preserve_pins": (("D9", "LED_PWM"), ("A0", "POT_ADC")),
                    "loop_contains": ("analogWrite(LED_PWM_PIN, pwmVal);", "Serial.println(potRaw);"),
                },
                features=("PWM_LED", "POT", "SERIAL", "LINK_MAP"),
            )
            return (t1, t2, t3)

        # Default: DHT22 + non-blocking LED blink chain
        t1 = ArduinoProblemSpec(
            problem_id="t3_dht_led_turn1",
            tier=3,
            task_name="t3_dht_led_turn1",
            io_examples=((("turn",), 1),),
            turn=1,
            reference_actions=(
                ((0,), int(ArduinoRuleID.ADD_LED_OUTPUT)),
                ((0,), int(ArduinoRuleID.ADD_LED_BLINK_NONBLOCKING)),
                ((0,), int(ArduinoRuleID.FINISH_TURN)),
            ),
            requirements={
                "roles": ("LED_OUT",),
                "pin_assignments": {"D13": "LED_OUT"},
                "loop_contains": ("millis()",),
                "nonblocking": True,
            },
            pin_overrides=(("LED_OUT", "D13"),),
            features=("LED", "BLINK_NONBLOCKING"),
        )
        base_t2 = ProjectState(
            board="arduino:avr:uno",
            occupied_pins=(("D13", "LED_OUT"),),
            globals_ast=(
                "const int LED_PIN = 13;",
                "unsigned long lastBlinkMs = 0;",
                "bool ledState = false;",
            ),
            setup_stmts=("pinMode(LED_PIN, OUTPUT);",),
            loop_stmts=(
                "unsigned long nowMs = millis();\n"
                "if (nowMs - lastBlinkMs >= 500UL) {\n"
                "    lastBlinkMs = nowMs;\n"
                "    ledState = !ledState;\n"
                "    digitalWrite(LED_PIN, ledState);\n"
                "}",
            ),
            turn=2,
            history=(
                (1, int(ArduinoRuleID.ADD_LED_OUTPUT)),
                (1, int(ArduinoRuleID.ADD_LED_BLINK_NONBLOCKING)),
            ),
        )
        t2 = ArduinoProblemSpec(
            problem_id="t3_dht_led_turn2",
            tier=3,
            task_name="t3_dht_led_turn2",
            io_examples=((("turn",), 2),),
            turn=2,
            base_state=base_t2,
            reference_actions=(
                ((0,), int(ArduinoRuleID.ADD_DHT_SENSOR)),
                ((0,), int(ArduinoRuleID.ADD_SERIAL_INIT)),
                ((0,), int(ArduinoRuleID.FINISH_TURN)),
            ),
            requirements={
                "includes": ("DHT.h",),
                "roles": ("LED_OUT", "DHT_DATA"),
                "preserve_pins": (("D13", "LED_OUT"),),
                "pin_assignments": {"D2": "DHT_DATA"},
                "setup_contains": ("dht.begin();", "Serial.begin(9600);"),
                "loop_contains": ("dht.readTemperature()",),
                "nonblocking": True,
            },
            pin_overrides=(("DHT_DATA", "D2"),),
            dht_type="DHT22",
            features=("LED", "BLINK_NONBLOCKING", "DHT", "SERIAL"),
        )
        base_t3 = base_t2.next_state(
            includes=("DHT.h",),
            add_pins=(("D2", "DHT_DATA"),),
            add_globals=("const int DHT_PIN = 2;", "DHT dht(DHT_PIN, DHT22);"),
            add_setup=("dht.begin();", "Serial.begin(9600);"),
            add_loop=("float tempC = dht.readTemperature();",),
            turn=3,
        ).next_state(
            action=(2, int(ArduinoRuleID.ADD_DHT_SENSOR)),
        ).next_state(
            action=(2, int(ArduinoRuleID.ADD_SERIAL_INIT)),
        )
        t3 = ArduinoProblemSpec(
            problem_id="t3_dht_led_turn3",
            tier=3,
            task_name="t3_dht_led_turn3",
            io_examples=((("turn",), 3),),
            turn=3,
            base_state=base_t3,
            reference_actions=(
                ((0,), int(ArduinoRuleID.LINK_SENSOR_THRESHOLD_TO_LED)),
                ((0,), int(ArduinoRuleID.ADD_SERIAL_LOG_VALUE)),
                ((0,), int(ArduinoRuleID.FINISH_TURN)),
            ),
            requirements={
                "includes": ("DHT.h",),
                "roles": ("LED_OUT", "DHT_DATA"),
                "preserve_pins": (("D13", "LED_OUT"), ("D2", "DHT_DATA")),
                "loop_contains": ("// sensor threshold -> LED", "Serial.println(tempC);"),
                "nonblocking": True,
            },
            features=("LED", "BLINK_NONBLOCKING", "DHT", "SERIAL", "LINK_THRESHOLD"),
        )
        return (t1, t2, t3)

    def generate_problem(self, tier: int = 1, rng: random.Random | None = None) -> ArduinoProblemSpec:
        r = rng if rng is not None else self._rng

        if tier <= 1:
            choices = [
                ArduinoProblemSpec(
                    problem_id="uno_blink_nonblocking",
                    tier=1,
                    task_name="uno_blink_nonblocking",
                    io_examples=((("board",), "arduino:avr:uno"),),
                    reference_actions=(
                        ((0,), int(ArduinoRuleID.ADD_LED_OUTPUT)),
                        ((0,), int(ArduinoRuleID.ADD_LED_BLINK_NONBLOCKING)),
                        ((0,), int(ArduinoRuleID.FINISH_TURN)),
                    ),
                    requirements={
                        "roles": ("LED_OUT",),
                        "loop_contains": ("millis()",),
                        "nonblocking": True,
                    },
                    features=("LED", "BLINK_NONBLOCKING"),
                ),
                ArduinoProblemSpec(
                    problem_id="uno_button_led_serial",
                    tier=1,
                    task_name="uno_button_led_serial",
                    io_examples=((("board",), "arduino:avr:uno"),),
                    reference_actions=(
                        ((0,), int(ArduinoRuleID.ADD_LED_OUTPUT)),
                        ((0,), int(ArduinoRuleID.ADD_BUTTON_INPUT_PULLUP)),
                        ((0,), int(ArduinoRuleID.LINK_BUTTON_TO_LED)),
                        ((0,), int(ArduinoRuleID.ADD_SERIAL_INIT)),
                        ((0,), int(ArduinoRuleID.FINISH_TURN)),
                    ),
                    requirements={
                        "roles": ("LED_OUT", "BUTTON_IN"),
                        "setup_contains": ("Serial.begin(9600);", "INPUT_PULLUP"),
                        "loop_contains": ("digitalRead(BUTTON_PIN)",),
                    },
                    features=("LED", "BUTTON", "SERIAL"),
                ),
            ]
            return r.choice(choices)

        if tier == 2:
            base = ProjectState(
                board="arduino:avr:uno",
                occupied_pins=(("D13", "LED_OUT"),),
                globals_ast=("const int LED_PIN = 13;",),
                setup_stmts=("pinMode(LED_PIN, OUTPUT);", "Serial.begin(9600);"),
                turn=2,
                history=((1, int(ArduinoRuleID.ADD_LED_OUTPUT)), (1, int(ArduinoRuleID.ADD_SERIAL_INIT))),
            )
            choices_t2 = [
                ArduinoProblemSpec(
                    problem_id="uno_t2_dht_threshold",
                    tier=2,
                    task_name="uno_t2_dht_threshold",
                    io_examples=((("turn",), 2),),
                    base_state=base,
                    reference_actions=(
                        ((0,), int(ArduinoRuleID.ADD_DHT_SENSOR)),
                        ((0,), int(ArduinoRuleID.LINK_SENSOR_THRESHOLD_TO_LED)),
                        ((0,), int(ArduinoRuleID.ADD_SERIAL_LOG_VALUE)),
                        ((0,), int(ArduinoRuleID.FINISH_TURN)),
                    ),
                    turn=2,
                    requirements={
                        "includes": ("DHT.h",),
                        "roles": ("LED_OUT", "DHT_DATA"),
                        "preserve_pins": (("D13", "LED_OUT"),),
                        "loop_contains": ("dht.readTemperature()", "Serial.println("),
                    },
                    features=("LED", "SERIAL", "DHT", "LINK_THRESHOLD"),
                ),
                ArduinoProblemSpec(
                    problem_id="uno_t2_ultrasonic_servo",
                    tier=2,
                    task_name="uno_t2_ultrasonic_servo",
                    io_examples=((("turn",), 2),),
                    base_state=base,
                    reference_actions=(
                        ((0,), int(ArduinoRuleID.ADD_ULTRASONIC_HCSR04)),
                        ((0,), int(ArduinoRuleID.ADD_SERVO_OUTPUT)),
                        ((0,), int(ArduinoRuleID.LINK_SENSOR_TO_SERVO)),
                        ((0,), int(ArduinoRuleID.FINISH_TURN)),
                    ),
                    turn=2,
                    requirements={
                        "includes": ("Servo.h",),
                        "roles": ("LED_OUT", "US_TRIG", "US_ECHO", "SERVO_PWM"),
                        "preserve_pins": (("D13", "LED_OUT"),),
                        "loop_contains": ("pulseIn(", "servo.write("),
                    },
                    features=("LED", "ULTRASONIC", "SERVO", "LINK_MAP"),
                ),
            ]
            return r.choice(choices_t2)

        # Tier 3: sample any step from the 3-turn chained trajectories
        chain = self.generate_tier3_chain(r.choice(("dht_led", "pot_pwm")))
        return r.choice(chain)
