"""Curated 15-task benchmark & procedural conflict-free generator for ATmega328P.

Zero PyTorch imports allowed in cartridges/.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

from cartridges.base import ProblemSpec
from cartridges.atmega328p.rules import AvrRuleID, get_legal_avr_actions, render_avr_c
from cartridges.atmega328p.verifier import simulate_registers, verify_avr_program


@dataclass(frozen=True)
class AvrProblemSpec(ProblemSpec):
    """ProblemSpec extended with target register constraints and feature tokens."""

    constraints: tuple[tuple[str, int, int], ...] = ()
    features: tuple[str, ...] = ()


@dataclass(frozen=True)
class _AvrTaskTemplate:
    tier: int
    name: str
    rules: tuple[AvrRuleID, ...]
    features: tuple[str, ...]


_R = AvrRuleID

_AVR_TASKS: tuple[_AvrTaskTemplate, ...] = (
    # ---------------- Tier 1: GPIO ----------------
    _AvrTaskTemplate(1, "led_output_pb5", (_R.DDRB_SET_PB5, _R.END_INIT), ("GPIO_OUT", "PB5")),
    _AvrTaskTemplate(
        1,
        "led_high_pb5",
        (_R.DDRB_SET_PB5, _R.PORTB_SET_PB5, _R.END_INIT),
        ("GPIO_OUT", "GPIO_HIGH", "PB5"),
    ),
    _AvrTaskTemplate(
        1,
        "button_pullup_pd2",
        (_R.DDRD_CLR_PD2, _R.PORTD_SET_PD2, _R.END_INIT),
        ("GPIO_IN_PULLUP", "PD2"),
    ),
    _AvrTaskTemplate(
        1,
        "dual_led_pb0_pb1",
        (_R.DDRB_SET_PB0, _R.DDRB_SET_PB1, _R.PORTB_SET_PB0, _R.PORTB_SET_PB1, _R.END_INIT),
        ("GPIO_OUT", "GPIO_HIGH", "PB0", "PB1"),
    ),
    _AvrTaskTemplate(
        1,
        "portc_output_pc0",
        (_R.DDRC_SET_PC0, _R.PORTC_SET_PC0, _R.END_INIT),
        ("GPIO_OUT", "GPIO_HIGH", "PC0"),
    ),
    # ---------------- Tier 2: Single Peripheral ----------------
    _AvrTaskTemplate(
        2,
        "fast_pwm_oc0a_50pct",
        (
            _R.DDRD_SET_PD6,
            _R.TCCR0A_FAST_PWM,
            _R.TCCR0A_COM0A1,
            _R.TCCR0B_PRESCALE_64,
            _R.OCR0A_128,
            _R.END_INIT,
        ),
        ("PWM_FAST_OC0A", "PD6", "DUTY_50", "PRESCALE_64"),
    ),
    _AvrTaskTemplate(
        2,
        "fast_pwm_oc0b_25pct",
        (
            _R.DDRD_SET_PD5,
            _R.TCCR0A_FAST_PWM,
            _R.TCCR0A_COM0B1,
            _R.TCCR0B_PRESCALE_64,
            _R.OCR0B_64,
            _R.END_INIT,
        ),
        ("PWM_FAST_OC0B", "PD5", "DUTY_25", "PRESCALE_64"),
    ),
    _AvrTaskTemplate(
        2,
        "adc_init_ch0_avcc",
        (
            _R.ADMUX_REFS0,
            _R.ADMUX_CH0,
            _R.ADCSRA_ADEN,
            _R.ADCSRA_PRESCALE_128,
            _R.END_INIT,
        ),
        ("ADC_EN", "ADC_AVCC", "ADC_CH0", "ADC_PRESCALE_128"),
    ),
    _AvrTaskTemplate(
        2,
        "adc_init_ch3_125khz",
        (
            _R.ADMUX_REFS0,
            _R.ADMUX_CH3,
            _R.ADCSRA_ADEN,
            _R.ADCSRA_PRESCALE_128,
            _R.END_INIT,
        ),
        ("ADC_EN", "ADC_AVCC", "ADC_CH3", "ADC_PRESCALE_128"),
    ),
    _AvrTaskTemplate(
        2,
        "i2c_master_100khz",
        (_R.TWBR_72_100KHZ, _R.TWCR_TWEN, _R.END_INIT),
        ("I2C_EN", "I2C_100KHZ"),
    ),
    # ---------------- Tier 3: Multi-Peripheral / Conflict-Safe ----------------
    _AvrTaskTemplate(
        3,
        "i2c_master_400khz_plus_led",
        (_R.TWBR_12_400KHZ, _R.TWCR_TWEN, _R.DDRB_SET_PB5, _R.PORTB_SET_PB5, _R.END_INIT),
        ("I2C_EN", "I2C_400KHZ", "GPIO_OUT", "GPIO_HIGH", "PB5"),
    ),
    _AvrTaskTemplate(
        3,
        "dual_pwm_timer0",
        (
            _R.DDRD_SET_PD6,
            _R.DDRD_SET_PD5,
            _R.TCCR0A_FAST_PWM,
            _R.TCCR0A_COM0A1,
            _R.TCCR0A_COM0B1,
            _R.TCCR0B_PRESCALE_64,
            _R.OCR0A_128,
            _R.OCR0B_192,
            _R.END_INIT,
        ),
        ("PWM_FAST_OC0A", "PWM_FAST_OC0B", "DUTY_50", "DUTY_75", "PRESCALE_64"),
    ),
    _AvrTaskTemplate(
        3,
        "adc_ch0_plus_pwm_oc0a",
        (
            _R.ADMUX_REFS0,
            _R.ADMUX_CH0,
            _R.ADCSRA_ADEN,
            _R.ADCSRA_PRESCALE_128,
            _R.DDRD_SET_PD6,
            _R.TCCR0A_FAST_PWM,
            _R.TCCR0A_COM0A1,
            _R.TCCR0B_PRESCALE_8,
            _R.OCR0A_192,
            _R.END_INIT,
        ),
        ("ADC_EN", "ADC_CH0", "PWM_FAST_OC0A", "DUTY_75", "PRESCALE_8"),
    ),
    _AvrTaskTemplate(
        3,
        "i2c_100khz_plus_adc_ch0",
        (
            _R.TWBR_72_100KHZ,
            _R.TWCR_TWEN,
            _R.ADMUX_REFS0,
            _R.ADMUX_CH0,
            _R.ADCSRA_ADEN,
            _R.ADCSRA_PRESCALE_128,
            _R.END_INIT,
        ),
        ("I2C_EN", "I2C_100KHZ", "ADC_EN", "ADC_CH0", "ADC_PRESCALE_128"),
    ),
    _AvrTaskTemplate(
        3,
        "full_board_pwm_adc_led",
        (
            _R.DDRB_SET_PB5,
            _R.PORTB_SET_PB5,
            _R.DDRD_SET_PD6,
            _R.TCCR0A_FAST_PWM,
            _R.TCCR0A_COM0A1,
            _R.TCCR0B_PRESCALE_64,
            _R.OCR0A_128,
            _R.ADMUX_REFS0,
            _R.ADMUX_CH2,
            _R.ADCSRA_ADEN,
            _R.ADCSRA_PRESCALE_128,
            _R.END_INIT,
        ),
        ("GPIO_OUT", "PB5", "PWM_FAST_OC0A", "DUTY_50", "ADC_EN", "ADC_CH2"),
    ),
)

_TASK_BY_NAME: dict[str, _AvrTaskTemplate] = {t.name: t for t in _AVR_TASKS}


def _constraints_from_regs(regs: dict[str, int]) -> tuple[tuple[str, int, int], ...]:
    items = [(name, 0xFF, val) for name, val in sorted(regs.items()) if val != 0]
    if not items:
        return (("DDRB", 0xFF, 0),)
    return tuple(items)


def _template_constraints(template: _AvrTaskTemplate) -> tuple[tuple[str, int, int], ...]:
    regs = simulate_registers(template.rules)
    items = [(name, 0xFF, val) for name, val in sorted(regs.items()) if val != 0]
    # Keep zero-value explicitly constrained registers (e.g. ADMUX_CH0 / DDRD_CLR_PD2)
    if _R.DDRD_CLR_PD2 in template.rules:
        items.append(("DDRD", 1 << 2, 0))
    if _R.ADMUX_CH0 in template.rules and regs["ADMUX"] == 0:
        items.append(("ADMUX", 0x0F, 0))
    return tuple(items)


class AvrProblemGenerator:
    """Generator for the 15 curated bare-metal ATmega328P benchmark tasks."""

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)
        self._counter = 0

    def list_tasks(self, tier: int | None = None) -> list[str]:
        if tier is None:
            return [t.name for t in _AVR_TASKS]
        return [t.name for t in _AVR_TASKS if t.tier == int(tier)]

    def generate_problem(
        self,
        tier: int | None = None,
        task_name: str | None = None,
        rng: random.Random | None = None,
    ) -> AvrProblemSpec:
        active_rng = rng if rng is not None else self._rng
        if task_name is not None:
            if task_name not in _TASK_BY_NAME:
                raise ValueError(f"Unknown atmega328p task: {task_name!r}")
            template = _TASK_BY_NAME[task_name]
        else:
            candidates = (
                [t for t in _AVR_TASKS if t.tier == int(tier)]
                if tier is not None
                else list(_AVR_TASKS)
            )
            if not candidates:
                raise ValueError(f"No atmega328p tasks for tier={tier!r}")
            template = active_rng.choice(candidates)

        constraints = _template_constraints(template)
        v_res = verify_avr_program(template.rules, constraints)
        if not v_res.solved:
            raise RuntimeError(
                f"Template {template.name!r} failed self-verification: {v_res.error}"
            )

        self._counter += 1
        actions = tuple(((i,), int(r)) for i, r in enumerate(template.rules))
        io_view = tuple(((c[0],), c[2]) for c in constraints)
        return AvrProblemSpec(
            problem_id=f"avr_t{template.tier}_{template.name}_{self._counter:06d}",
            tier=template.tier,
            task_name=template.name,
            io_examples=io_view,
            reference_code=render_avr_c(template.rules),
            reference_actions=actions,
            constraints=constraints,
            features=template.features,
        )


class ProceduralAvrGenerator:
    """Samples unique, hardware-conflict-free ATmega328P register-init tasks."""

    def __init__(self, seed: int = 1337) -> None:
        self._rng = random.Random(seed)

    def generate(
        self,
        count: int,
        exclude_tasks: set[str] | None = None,
        max_attempts: int | None = None,
    ) -> list[AvrProblemSpec]:
        if count <= 0:
            return []

        excluded_sigs = {
            _template_constraints(_TASK_BY_NAME[name.strip()])
            for name in (exclude_tasks or set())
            if name.strip() in _TASK_BY_NAME
        }
        budget = max_attempts if max_attempts is not None else max(count * 25, 100)
        results: list[AvrProblemSpec] = []
        seen_sigs: set[tuple[tuple[str, int, int], ...]] = set()

        for _ in range(budget):
            if len(results) >= count:
                break

            target_len = self._rng.randint(2, 8)
            emitted: list[AvrRuleID] = []

            for _step in range(target_len):
                legal = [r for _, r in get_legal_avr_actions(emitted, max_steps=16) if r != _R.END_INIT]
                if not legal:
                    break
                # Keep Timer0 PWM invariant satisfied automatically when COM0A1/COM0B1 picked
                chosen = self._rng.choice(legal)
                if chosen == _R.TCCR0A_COM0A1 and _R.DDRD_SET_PD6 not in emitted:
                    emitted.append(_R.DDRD_SET_PD6)
                elif chosen == _R.TCCR0A_COM0B1 and _R.DDRD_SET_PD5 not in emitted:
                    emitted.append(_R.DDRD_SET_PD5)
                emitted.append(chosen)

            emitted.append(_R.END_INIT)
            regs = simulate_registers(emitted)
            constraints = _constraints_from_regs(regs)

            if constraints in seen_sigs or constraints in excluded_sigs:
                continue

            v_res = verify_avr_program(emitted, constraints)
            if not v_res.solved:
                continue

            seen_sigs.add(constraints)
            n = len(emitted) - 1
            tier = 1 if n <= 3 else (2 if n <= 6 else 3)
            idx = len(results)
            actions = tuple(((i,), int(r)) for i, r in enumerate(emitted))
            results.append(
                AvrProblemSpec(
                    problem_id=f"avr_proc_t{tier}_{idx:06d}",
                    tier=tier,
                    task_name=f"avr_proc_{idx}",
                    io_examples=tuple(((c[0],), c[2]) for c in constraints),
                    reference_code=render_avr_c(emitted),
                    reference_actions=actions,
                    constraints=constraints,
                    features=(),
                )
            )

        return results
