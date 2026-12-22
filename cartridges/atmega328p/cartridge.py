"""Atmega328pCartridge implementing Quintessa's Cartridge SDK (strictly PyTorch-free)."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any, Mapping

from cartridges.base import (
    Cartridge,
    CartridgeManifest,
    EncodedTree,
    ProblemSpec,
    VerificationResult,
)
from cartridges.atmega328p.generator import (
    AvrProblemGenerator,
    AvrProblemSpec,
    ProceduralAvrGenerator,
)
from cartridges.atmega328p.rules import AvrRuleID, apply_rule_to_registers
from cartridges.atmega328p.state import AvrSynthesisState
from cartridges.atmega328p.tokenizer import encode_avr_state
from cartridges.atmega328p.verifier import normalize_constraints, verify_avr_program

_MANIFEST_PATH = Path(__file__).resolve().parent / "manifest.json"

_DIRECTIVE_TO_RULES: dict[str, tuple[AvrRuleID, ...]] = {
    "I2C_100KHZ": (AvrRuleID.TWBR_72_100KHZ, AvrRuleID.TWCR_TWEN),
    "I2C_400KHZ": (AvrRuleID.TWBR_12_400KHZ, AvrRuleID.TWCR_TWEN),
    "I2C_EN": (AvrRuleID.TWCR_TWEN,),
    "ADC_AVCC": (AvrRuleID.ADMUX_REFS0,),
    "ADC_EN": (AvrRuleID.ADCSRA_ADEN,),
    "ADC_PRESCALE_128": (AvrRuleID.ADCSRA_PRESCALE_128,),
    "ADC_CH0": (AvrRuleID.ADMUX_CH0,),
    "ADC_CH1": (AvrRuleID.ADMUX_CH1,),
    "ADC_CH2": (AvrRuleID.ADMUX_CH2,),
    "ADC_CH3": (AvrRuleID.ADMUX_CH3,),
    "ADC_CH4": (AvrRuleID.ADMUX_CH4,),
    "ADC_CH5": (AvrRuleID.ADMUX_CH5,),
    "PWM_FAST_OC0A": (AvrRuleID.DDRD_SET_PD6, AvrRuleID.TCCR0A_FAST_PWM, AvrRuleID.TCCR0A_COM0A1),
    "PWM_FAST_OC0B": (AvrRuleID.DDRD_SET_PD5, AvrRuleID.TCCR0A_FAST_PWM, AvrRuleID.TCCR0A_COM0B1),
    "OC0A_DUTY_25": (AvrRuleID.OCR0A_64,),
    "OC0A_DUTY_50": (AvrRuleID.OCR0A_128,),
    "OC0A_DUTY_75": (AvrRuleID.OCR0A_192,),
    "OC0B_DUTY_25": (AvrRuleID.OCR0B_64,),
    "OC0B_DUTY_50": (AvrRuleID.OCR0B_128,),
    "OC0B_DUTY_75": (AvrRuleID.OCR0B_192,),
    "PRESCALE_64": (AvrRuleID.TCCR0B_PRESCALE_64,),
    "PRESCALE_8": (AvrRuleID.TCCR0B_PRESCALE_8,),
}

_PIN_OUTPUT_RULES: dict[str, AvrRuleID] = {
    "PB0": AvrRuleID.DDRB_SET_PB0, "PB1": AvrRuleID.DDRB_SET_PB1,
    "PB2": AvrRuleID.DDRB_SET_PB2, "PB3": AvrRuleID.DDRB_SET_PB3,
    "PB4": AvrRuleID.DDRB_SET_PB4, "PB5": AvrRuleID.DDRB_SET_PB5,
    "PC0": AvrRuleID.DDRC_SET_PC0, "PC1": AvrRuleID.DDRC_SET_PC1,
    "PC2": AvrRuleID.DDRC_SET_PC2, "PC3": AvrRuleID.DDRC_SET_PC3,
    "PC4": AvrRuleID.DDRC_SET_PC4, "PC5": AvrRuleID.DDRC_SET_PC5,
    "PD2": AvrRuleID.DDRD_SET_PD2, "PD5": AvrRuleID.DDRD_SET_PD5,
    "PD6": AvrRuleID.DDRD_SET_PD6, "PD7": AvrRuleID.DDRD_SET_PD7,
}

_PIN_HIGH_RULES: dict[str, AvrRuleID] = {
    "PB0": AvrRuleID.PORTB_SET_PB0, "PB1": AvrRuleID.PORTB_SET_PB1,
    "PB2": AvrRuleID.PORTB_SET_PB2, "PB3": AvrRuleID.PORTB_SET_PB3,
    "PB4": AvrRuleID.PORTB_SET_PB4, "PB5": AvrRuleID.PORTB_SET_PB5,
    "PC0": AvrRuleID.PORTC_SET_PC0, "PC1": AvrRuleID.PORTC_SET_PC1,
    "PC2": AvrRuleID.PORTC_SET_PC2, "PC3": AvrRuleID.PORTC_SET_PC3,
    "PC4": AvrRuleID.PORTC_SET_PC4, "PC5": AvrRuleID.PORTC_SET_PC5,
    "PD2": AvrRuleID.PORTD_SET_PD2, "PD5": AvrRuleID.PORTD_SET_PD5,
    "PD6": AvrRuleID.PORTD_SET_PD6, "PD7": AvrRuleID.PORTD_SET_PD7,
}


def _infer_canonical_features(regs: Mapping[str, int]) -> tuple[str, ...]:
    """Derive canonical AvrVocab feature tokens from a simulated register bank."""
    feats: list[str] = []
    if regs.get("TWCR", 0) & 0x04:
        feats.append("I2C_EN")
        if regs.get("TWBR", 0) == 72:
            feats.append("I2C_100KHZ")
        elif regs.get("TWBR", 0) == 12:
            feats.append("I2C_400KHZ")
    if regs.get("ADCSRA", 0) & 0x80:
        feats.append("ADC_EN")
        if regs.get("ADMUX", 0) & 0x40:
            feats.append("ADC_AVCC")
        ch = regs.get("ADMUX", 0) & 0x0F
        if 0 <= ch <= 5:
            feats.append(f"ADC_CH{ch}")
        if (regs.get("ADCSRA", 0) & 0x07) == 0x07:
            feats.append("ADC_PRESCALE_128")
    if regs.get("TCCR0A", 0) & 0x80:
        feats.append("PWM_FAST_OC0A")
        if regs.get("DDRD", 0) & (1 << 6):
            feats.append("PD6")
        duty_map = {64: "DUTY_25", 128: "DUTY_50", 192: "DUTY_75"}
        if regs.get("OCR0A", 0) in duty_map:
            feats.append(duty_map[regs["OCR0A"]])
    if regs.get("TCCR0A", 0) & 0x20:
        feats.append("PWM_FAST_OC0B")
        if regs.get("DDRD", 0) & (1 << 5):
            feats.append("PD5")
        duty_map = {64: "DUTY_25", 128: "DUTY_50", 192: "DUTY_75"}
        if regs.get("OCR0B", 0) in duty_map:
            feats.append(duty_map[regs["OCR0B"]])
    if (regs.get("TCCR0B", 0) & 0x07) == 0x03:
        feats.append("PRESCALE_64")
    elif (regs.get("TCCR0B", 0) & 0x07) == 0x02:
        feats.append("PRESCALE_8")
    for port, ddr_k, port_k in (("PB", "DDRB", "PORTB"), ("PC", "DDRC", "PORTC"), ("PD", "DDRD", "PORTD")):
        ddr = regs.get(ddr_k, 0)
        prt = regs.get(port_k, 0)
        for bit in range(8):
            pin = f"{port}{bit}"
            if ddr & (1 << bit):
                if port == "PD" and bit == 6 and (regs.get("TCCR0A", 0) & 0x80):
                    continue
                if port == "PD" and bit == 5 and (regs.get("TCCR0A", 0) & 0x20):
                    continue
                if "GPIO_OUT" not in feats:
                    feats.append("GPIO_OUT")
                if (prt & (1 << bit)) and "GPIO_HIGH" not in feats:
                    feats.append("GPIO_HIGH")
                feats.append(pin)
            elif prt & (1 << bit):
                if "GPIO_IN_PULLUP" not in feats:
                    feats.append("GPIO_IN_PULLUP")
                feats.append(pin)
    return tuple(dict.fromkeys(feats))


def compile_avr_directives(spec: Mapping[str, Any]) -> tuple[tuple[tuple[str, int, int], ...], tuple[str, ...]]:
    """Deterministically compile high-level symbolic AVR directives into exact register bytes."""
    rules: list[AvrRuleID] = []
    features: list[str] = []

    raw_directives = spec.get("directives")
    if isinstance(raw_directives, list):
        for item in raw_directives:
            key = str(item).strip().upper()
            if key in _DIRECTIVE_TO_RULES:
                rules.extend(_DIRECTIVE_TO_RULES[key])
                features.append(key)
            elif key.startswith("OUT_") and key[4:] in _PIN_OUTPUT_RULES:
                pin = key[4:]
                rules.append(_PIN_OUTPUT_RULES[pin])
                features.extend(["GPIO_OUT", pin])
            elif key.startswith("HIGH_") and key[5:] in _PIN_HIGH_RULES:
                pin = key[5:]
                rules.append(_PIN_OUTPUT_RULES[pin])
                rules.append(_PIN_HIGH_RULES[pin])
                features.extend(["GPIO_OUT", "GPIO_HIGH", pin])
            elif key.startswith("PULLUP_") and key[7:] in _PIN_HIGH_RULES:
                pin = key[7:]
                if pin == "PD2":
                    rules.append(AvrRuleID.DDRD_CLR_PD2)
                elif pin == "PB0":
                    rules.append(AvrRuleID.DDRB_CLR_PB0)
                rules.append(_PIN_HIGH_RULES[pin])
                features.extend(["GPIO_IN_PULLUP", pin])

    # Structured keyword directives (e.g., {"i2c_khz": 100, "adc_channel": 0, ...})
    i2c_khz = spec.get("i2c_khz")
    if i2c_khz == 100:
        rules.extend(_DIRECTIVE_TO_RULES["I2C_100KHZ"])
        features.extend(["I2C_EN", "I2C_100KHZ"])
    elif i2c_khz == 400:
        rules.extend(_DIRECTIVE_TO_RULES["I2C_400KHZ"])
        features.extend(["I2C_EN", "I2C_400KHZ"])

    if "adc_channel" in spec and spec["adc_channel"] is not None:
        ch = int(spec["adc_channel"])
        if 0 <= ch <= 5:
            rules.append(AvrRuleID.ADCSRA_ADEN)
            rules.append(AvrRuleID(int(AvrRuleID.ADMUX_CH0) + ch))
            features.extend(["ADC_EN", f"ADC_CH{ch}"])
    if str(spec.get("adc_ref", "")).upper() == "AVCC":
        rules.append(AvrRuleID.ADMUX_REFS0)
        features.append("ADC_AVCC")
    if spec.get("adc_prescaler") == 128:
        rules.append(AvrRuleID.ADCSRA_PRESCALE_128)
        features.append("ADC_PRESCALE_128")

    for ch_key, base_key, duty_prefix in (
        ("pwm_oc0a_duty", "PWM_FAST_OC0A", "OC0A_DUTY_"),
        ("pwm_oc0b_duty", "PWM_FAST_OC0B", "OC0B_DUTY_"),
    ):
        if ch_key in spec and spec[ch_key] is not None:
            duty = int(spec[ch_key])
            dk = f"{duty_prefix}{duty}"
            if dk in _DIRECTIVE_TO_RULES:
                rules.extend(_DIRECTIVE_TO_RULES[base_key])
                rules.extend(_DIRECTIVE_TO_RULES[dk])
                features.extend([base_key, f"DUTY_{duty}"])

    if spec.get("pwm_prescaler") == 64:
        rules.append(AvrRuleID.TCCR0B_PRESCALE_64)
        features.append("PRESCALE_64")
    elif spec.get("pwm_prescaler") == 8:
        rules.append(AvrRuleID.TCCR0B_PRESCALE_8)
        features.append("PRESCALE_8")

    for pin in spec.get("outputs", ()) or ():
        p = str(pin).upper()
        if p in _PIN_OUTPUT_RULES:
            rules.append(_PIN_OUTPUT_RULES[p])
            features.extend(["GPIO_OUT", p])
    for pin in spec.get("high", ()) or ():
        p = str(pin).upper()
        if p in _PIN_HIGH_RULES:
            rules.append(_PIN_OUTPUT_RULES[p])
            rules.append(_PIN_HIGH_RULES[p])
            features.extend(["GPIO_OUT", "GPIO_HIGH", p])
    for pin in spec.get("pullups", ()) or ():
        p = str(pin).upper()
        if p == "PD2":
            rules.append(AvrRuleID.DDRD_CLR_PD2)
        elif p == "PB0":
            rules.append(AvrRuleID.DDRB_CLR_PB0)
        if p in _PIN_HIGH_RULES:
            rules.append(_PIN_HIGH_RULES[p])
            features.extend(["GPIO_IN_PULLUP", p])

    if not rules:
        return (), ()

    # Implied-directive closure (hardware prerequisites)
    if any(
        AvrRuleID.ADMUX_CH0 <= r <= AvrRuleID.ADMUX_CH5
        or r in (AvrRuleID.ADMUX_REFS0, AvrRuleID.ADCSRA_PRESCALE_128)
        for r in rules
    ):
        if AvrRuleID.ADCSRA_ADEN not in rules:
            rules.append(AvrRuleID.ADCSRA_ADEN)

    if any(
        r in (
            AvrRuleID.TCCR0A_COM0A1,
            AvrRuleID.OCR0A_64,
            AvrRuleID.OCR0A_128,
            AvrRuleID.OCR0A_192,
        )
        for r in rules
    ):
        for req in (AvrRuleID.DDRD_SET_PD6, AvrRuleID.TCCR0A_FAST_PWM, AvrRuleID.TCCR0A_COM0A1):
            if req not in rules:
                rules.append(req)

    if any(
        r in (
            AvrRuleID.TCCR0A_COM0B1,
            AvrRuleID.OCR0B_64,
            AvrRuleID.OCR0B_128,
            AvrRuleID.OCR0B_192,
        )
        for r in rules
    ):
        for req in (AvrRuleID.DDRD_SET_PD5, AvrRuleID.TCCR0A_FAST_PWM, AvrRuleID.TCCR0A_COM0B1):
            if req not in rules:
                rules.append(req)

    if any(r in (AvrRuleID.TWBR_72_100KHZ, AvrRuleID.TWBR_12_400KHZ) for r in rules):
        if AvrRuleID.TWCR_TWEN not in rules:
            rules.append(AvrRuleID.TWCR_TWEN)

    from cartridges.atmega328p.rules import REGISTER_NAMES
    from cartridges.atmega328p.verifier import check_hardware_invariants

    regs: dict[str, int] = {name: 0 for name in REGISTER_NAMES}
    seen_rules: set[AvrRuleID] = set()
    ordered_rules: list[AvrRuleID] = []
    for r in rules:
        if r not in seen_rules:
            apply_rule_to_registers(regs, r)
            seen_rules.add(r)
            ordered_rules.append(r)

    hw_errors = check_hardware_invariants(regs, ordered_rules)
    if hw_errors:
        raise ValueError("; ".join(hw_errors))

    constraints_list = [(name, 0xFF, val) for name, val in sorted(regs.items()) if val != 0]
    if AvrRuleID.DDRD_CLR_PD2 in seen_rules and not (regs["DDRD"] & (1 << 2)):
        constraints_list.append(("DDRD", 1 << 2, 0))
    if AvrRuleID.DDRB_CLR_PB0 in seen_rules and not (regs["DDRB"] & (1 << 0)):
        constraints_list.append(("DDRB", 1 << 0, 0))
    constraints = tuple(constraints_list)
    canonical_feats = _infer_canonical_features(regs)
    return constraints, canonical_feats


_DIRECTIVE_KEYS: frozenset[str] = frozenset(
    {
        "directives",
        "i2c_khz",
        "adc_channel",
        "adc_ref",
        "adc_prescaler",
        "pwm_oc0a_duty",
        "pwm_oc0b_duty",
        "pwm_prescaler",
        "outputs",
        "high",
        "pullups",
    }
)


def _extract_constraints_and_features(
    spec: Any,
) -> tuple[tuple[tuple[str, int, int], ...], tuple[str, ...]]:
    if hasattr(spec, "constraints") and spec.constraints:
        return tuple(spec.constraints), tuple(getattr(spec, "features", ()))
    if isinstance(spec, Mapping):
        if "registers" in spec and isinstance(spec["registers"], Mapping):
            feats = tuple(str(f) for f in spec.get("features", ()))
            return normalize_constraints(spec["registers"]), feats
        return normalize_constraints(spec), ()
    if hasattr(spec, "io_examples") and spec.io_examples:
        pairs = []
        for raw_in, raw_out in spec.io_examples:
            reg = raw_in[0] if isinstance(raw_in, (tuple, list)) else raw_in
            if isinstance(raw_out, Mapping):
                pairs.append(
                    (str(reg).upper(), int(raw_out.get("mask", 0xFF)), int(raw_out.get("value", 0)))
                )
            else:
                pairs.append((str(reg).upper(), 0xFF, int(raw_out)))
        return tuple(pairs), tuple(getattr(spec, "features", ()))
    raise ValueError(f"Cannot extract ATmega328P register constraints from {spec!r}")


class Atmega328pCartridge(Cartridge):
    """Cartridge adapter for bare-metal ATmega328P register-init synthesis."""

    def __init__(
        self,
        manifest: CartridgeManifest | None = None,
        max_steps: int = 16,
    ) -> None:
        self._manifest = (
            manifest if manifest is not None else CartridgeManifest.from_json(_MANIFEST_PATH)
        )
        self.max_steps = int(max_steps)

    @property
    def manifest(self) -> CartridgeManifest:
        return self._manifest

    def initial_state(self, spec: Any) -> AvrSynthesisState:
        constraints, features = _extract_constraints_and_features(spec)
        return AvrSynthesisState.from_constraints(
            spec_constraints=constraints,
            features=features,
            max_steps=self.max_steps,
            max_seq_len=self._manifest.max_seq_len,
        )

    def legal_actions(
        self, state: AvrSynthesisState
    ) -> list[tuple[tuple[int, ...], AvrRuleID]]:
        return state.get_legal_actions()

    def step(
        self, state: AvrSynthesisState, action: tuple[Any, int]
    ) -> AvrSynthesisState:
        return state.apply_action(action)

    def is_terminal(self, state: AvrSynthesisState) -> bool:
        return state.is_terminal

    def verify(self, state: AvrSynthesisState, spec: Any) -> VerificationResult:
        constraints, _ = _extract_constraints_and_features(spec)
        return verify_avr_program(state.emitted_rules, constraints)

    def encode(self, state: AvrSynthesisState) -> EncodedTree:
        return encode_avr_state(
            spec_constraints=state.constraints,
            emitted_rules=state.emitted_rules,
            features=state.features,
            max_seq_len=self._manifest.max_seq_len,
        )

    def render(self, state: AvrSynthesisState) -> str:
        return state.render_c()

    def generate_problem(self, rng: random.Random, tier: int = 1) -> AvrProblemSpec:
        seed = rng.getrandbits(32)
        if rng.random() < 0.6:
            return AvrProblemGenerator(seed=seed).generate_problem(tier=tier, rng=rng)
        cands = ProceduralAvrGenerator(seed=seed).generate(count=1, max_attempts=100)
        if cands:
            return cands[0]
        return AvrProblemGenerator(seed=seed).generate_problem(tier=tier, rng=rng)

    def parse_spec(self, raw_text: str) -> ProblemSpec:
        """Parse JSON register constraints into an AvrProblemSpec.

        Examples:
            '{"registers": {"DDRB": 32, "PORTB": 32}}'
            '{"DDRB": {"mask": 32, "value": 32}, "PORTB": 32}'
        """
        text = raw_text.strip()
        if not text:
            raise ValueError("No ATmega328P register specification provided")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid ATmega328P JSON spec: {exc}") from exc
        if not isinstance(parsed, Mapping):
            raise ValueError("ATmega328P spec must be a JSON object")

        if "registers" in parsed and isinstance(parsed["registers"], Mapping):
            constraints = normalize_constraints(parsed["registers"])
            raw_feats = tuple(str(f) for f in parsed.get("features", ()))
            if not raw_feats:
                reg_map = {r: v for r, _m, v in constraints}
                raw_feats = _infer_canonical_features(reg_map)
            features = raw_feats
        elif any(k in parsed for k in _DIRECTIVE_KEYS):
            constraints, features = compile_avr_directives(parsed)
        else:
            constraints = normalize_constraints(parsed)
            reg_map = {r: v for r, _m, v in constraints}
            features = _infer_canonical_features(reg_map)

        if not constraints:
            raise ValueError("ATmega328P spec must specify at least one register constraint")

        return AvrProblemSpec(
            problem_id="avr_cli_spec",
            tier=0,
            task_name="cli_spec",
            io_examples=tuple(((c[0],), c[2]) for c in constraints),
            constraints=constraints,
            features=features,
        )


def load_cartridge() -> Atmega328pCartridge:
    """Factory entry point used by CartridgeRegistry."""
    return Atmega328pCartridge()
