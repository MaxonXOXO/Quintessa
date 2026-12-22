"""Datasheet-accurate ATmega328P register-init rules & pin-multiplexing masks.

Zero PyTorch imports allowed in cartridges/.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Sequence

REGISTER_NAMES: tuple[str, ...] = (
    "DDRB",
    "PORTB",
    "DDRC",
    "PORTC",
    "DDRD",
    "PORTD",
    "TCCR0A",
    "TCCR0B",
    "OCR0A",
    "OCR0B",
    "ADMUX",
    "ADCSRA",
    "TWCR",
    "TWBR",
)

# ATmega328P datasheet bit positions
WGM00, WGM01, COM0B1, COM0A1 = 0, 1, 5, 7
CS00, CS01, CS02 = 0, 1, 2
REFS0 = 6
ADPS0, ADPS1, ADPS2, ADEN = 0, 1, 2, 7
TWEN = 2


class AvrRuleID(IntEnum):
    """Discrete bare-metal ATmega328P register initialization rules."""

    # GPIO DDRB (PB0..PB5)
    DDRB_SET_PB0 = 0
    DDRB_SET_PB1 = 1
    DDRB_SET_PB2 = 2
    DDRB_SET_PB3 = 3
    DDRB_SET_PB4 = 4
    DDRB_SET_PB5 = 5

    # GPIO PORTB (PB0..PB5)
    PORTB_SET_PB0 = 6
    PORTB_SET_PB1 = 7
    PORTB_SET_PB2 = 8
    PORTB_SET_PB3 = 9
    PORTB_SET_PB4 = 10
    PORTB_SET_PB5 = 11

    # GPIO DDRC (PC0..PC5)
    DDRC_SET_PC0 = 12
    DDRC_SET_PC1 = 13
    DDRC_SET_PC2 = 14
    DDRC_SET_PC3 = 15
    DDRC_SET_PC4 = 16
    DDRC_SET_PC5 = 17

    # GPIO PORTC (PC0..PC5)
    PORTC_SET_PC0 = 18
    PORTC_SET_PC1 = 19
    PORTC_SET_PC2 = 20
    PORTC_SET_PC3 = 21
    PORTC_SET_PC4 = 22
    PORTC_SET_PC5 = 23

    # GPIO DDRD (PD2, PD5, PD6, PD7)
    DDRD_SET_PD2 = 24
    DDRD_SET_PD5 = 25
    DDRD_SET_PD6 = 26
    DDRD_SET_PD7 = 27

    # GPIO PORTD (PD2, PD5, PD6, PD7)
    PORTD_SET_PD2 = 28
    PORTD_SET_PD5 = 29
    PORTD_SET_PD6 = 30
    PORTD_SET_PD7 = 31

    # Clear direction (input helpers)
    DDRD_CLR_PD2 = 32
    DDRB_CLR_PB0 = 33

    # Timer0 Fast PWM (OC0A=PD6, OC0B=PD5)
    TCCR0A_FAST_PWM = 34
    TCCR0A_COM0A1 = 35
    TCCR0A_COM0B1 = 36
    TCCR0B_PRESCALE_64 = 37
    TCCR0B_PRESCALE_8 = 38
    OCR0A_64 = 39
    OCR0A_128 = 40
    OCR0A_192 = 41
    OCR0B_64 = 42
    OCR0B_128 = 43
    OCR0B_192 = 44

    # 10-bit ADC (ADMUX, ADCSRA)
    ADMUX_REFS0 = 45
    ADMUX_CH0 = 46
    ADMUX_CH1 = 47
    ADMUX_CH2 = 48
    ADMUX_CH3 = 49
    ADMUX_CH4 = 50
    ADMUX_CH5 = 51
    ADCSRA_ADEN = 52
    ADCSRA_PRESCALE_128 = 53

    # I2C / TWI (TWCR, TWBR on PC4/SDA, PC5/SCL)
    TWBR_72_100KHZ = 54
    TWBR_12_400KHZ = 55
    TWCR_TWEN = 56

    # Terminal
    END_INIT = 57


RULE_TO_C: dict[AvrRuleID, str] = {
    AvrRuleID.DDRB_SET_PB0: "DDRB |= (1 << PB0);",
    AvrRuleID.DDRB_SET_PB1: "DDRB |= (1 << PB1);",
    AvrRuleID.DDRB_SET_PB2: "DDRB |= (1 << PB2);",
    AvrRuleID.DDRB_SET_PB3: "DDRB |= (1 << PB3);",
    AvrRuleID.DDRB_SET_PB4: "DDRB |= (1 << PB4);",
    AvrRuleID.DDRB_SET_PB5: "DDRB |= (1 << PB5);",
    AvrRuleID.PORTB_SET_PB0: "PORTB |= (1 << PB0);",
    AvrRuleID.PORTB_SET_PB1: "PORTB |= (1 << PB1);",
    AvrRuleID.PORTB_SET_PB2: "PORTB |= (1 << PB2);",
    AvrRuleID.PORTB_SET_PB3: "PORTB |= (1 << PB3);",
    AvrRuleID.PORTB_SET_PB4: "PORTB |= (1 << PB4);",
    AvrRuleID.PORTB_SET_PB5: "PORTB |= (1 << PB5);",
    AvrRuleID.DDRC_SET_PC0: "DDRC |= (1 << PC0);",
    AvrRuleID.DDRC_SET_PC1: "DDRC |= (1 << PC1);",
    AvrRuleID.DDRC_SET_PC2: "DDRC |= (1 << PC2);",
    AvrRuleID.DDRC_SET_PC3: "DDRC |= (1 << PC3);",
    AvrRuleID.DDRC_SET_PC4: "DDRC |= (1 << PC4);",
    AvrRuleID.DDRC_SET_PC5: "DDRC |= (1 << PC5);",
    AvrRuleID.PORTC_SET_PC0: "PORTC |= (1 << PC0);",
    AvrRuleID.PORTC_SET_PC1: "PORTC |= (1 << PC1);",
    AvrRuleID.PORTC_SET_PC2: "PORTC |= (1 << PC2);",
    AvrRuleID.PORTC_SET_PC3: "PORTC |= (1 << PC3);",
    AvrRuleID.PORTC_SET_PC4: "PORTC |= (1 << PC4);",
    AvrRuleID.PORTC_SET_PC5: "PORTC |= (1 << PC5);",
    AvrRuleID.DDRD_SET_PD2: "DDRD |= (1 << PD2);",
    AvrRuleID.DDRD_SET_PD5: "DDRD |= (1 << PD5);",
    AvrRuleID.DDRD_SET_PD6: "DDRD |= (1 << PD6);",
    AvrRuleID.DDRD_SET_PD7: "DDRD |= (1 << PD7);",
    AvrRuleID.PORTD_SET_PD2: "PORTD |= (1 << PD2);",
    AvrRuleID.PORTD_SET_PD5: "PORTD |= (1 << PD5);",
    AvrRuleID.PORTD_SET_PD6: "PORTD |= (1 << PD6);",
    AvrRuleID.PORTD_SET_PD7: "PORTD |= (1 << PD7);",
    AvrRuleID.DDRD_CLR_PD2: "DDRD &= ~(1 << PD2);",
    AvrRuleID.DDRB_CLR_PB0: "DDRB &= ~(1 << PB0);",
    AvrRuleID.TCCR0A_FAST_PWM: "TCCR0A |= (1 << WGM01) | (1 << WGM00);",
    AvrRuleID.TCCR0A_COM0A1: "TCCR0A |= (1 << COM0A1);",
    AvrRuleID.TCCR0A_COM0B1: "TCCR0A |= (1 << COM0B1);",
    AvrRuleID.TCCR0B_PRESCALE_64: "TCCR0B |= (1 << CS01) | (1 << CS00);",
    AvrRuleID.TCCR0B_PRESCALE_8: "TCCR0B |= (1 << CS01);",
    AvrRuleID.OCR0A_64: "OCR0A = 64;",
    AvrRuleID.OCR0A_128: "OCR0A = 128;",
    AvrRuleID.OCR0A_192: "OCR0A = 192;",
    AvrRuleID.OCR0B_64: "OCR0B = 64;",
    AvrRuleID.OCR0B_128: "OCR0B = 128;",
    AvrRuleID.OCR0B_192: "OCR0B = 192;",
    AvrRuleID.ADMUX_REFS0: "ADMUX |= (1 << REFS0);",
    AvrRuleID.ADMUX_CH0: "ADMUX = (ADMUX & 0xF0) | 0;",
    AvrRuleID.ADMUX_CH1: "ADMUX = (ADMUX & 0xF0) | 1;",
    AvrRuleID.ADMUX_CH2: "ADMUX = (ADMUX & 0xF0) | 2;",
    AvrRuleID.ADMUX_CH3: "ADMUX = (ADMUX & 0xF0) | 3;",
    AvrRuleID.ADMUX_CH4: "ADMUX = (ADMUX & 0xF0) | 4;",
    AvrRuleID.ADMUX_CH5: "ADMUX = (ADMUX & 0xF0) | 5;",
    AvrRuleID.ADCSRA_ADEN: "ADCSRA |= (1 << ADEN);",
    AvrRuleID.ADCSRA_PRESCALE_128: "ADCSRA |= (1 << ADPS2) | (1 << ADPS1) | (1 << ADPS0);",
    AvrRuleID.TWBR_72_100KHZ: "TWBR = 72;",
    AvrRuleID.TWBR_12_400KHZ: "TWBR = 12;",
    AvrRuleID.TWCR_TWEN: "TWCR |= (1 << TWEN);",
    AvrRuleID.END_INIT: "/* END_INIT */",
}

# Hardware pin-conflict & mutual-exclusion sets
_I2C_RULES: frozenset[AvrRuleID] = frozenset(
    {AvrRuleID.TWCR_TWEN, AvrRuleID.TWBR_72_100KHZ, AvrRuleID.TWBR_12_400KHZ}
)
_PC4_PC5_ADC4_ADC5_RULES: frozenset[AvrRuleID] = frozenset(
    {
        AvrRuleID.DDRC_SET_PC4,
        AvrRuleID.DDRC_SET_PC5,
        AvrRuleID.PORTC_SET_PC4,
        AvrRuleID.PORTC_SET_PC5,
        AvrRuleID.ADMUX_CH4,
        AvrRuleID.ADMUX_CH5,
    }
)
_OCR0A_RULES: frozenset[AvrRuleID] = frozenset(
    {AvrRuleID.OCR0A_64, AvrRuleID.OCR0A_128, AvrRuleID.OCR0A_192}
)
_OCR0B_RULES: frozenset[AvrRuleID] = frozenset(
    {AvrRuleID.OCR0B_64, AvrRuleID.OCR0B_128, AvrRuleID.OCR0B_192}
)
_TWBR_RULES: frozenset[AvrRuleID] = frozenset(
    {AvrRuleID.TWBR_72_100KHZ, AvrRuleID.TWBR_12_400KHZ}
)
_TCCR0B_PRESCALE_RULES: frozenset[AvrRuleID] = frozenset(
    {AvrRuleID.TCCR0B_PRESCALE_64, AvrRuleID.TCCR0B_PRESCALE_8}
)
_ADC_CH_RULES: frozenset[AvrRuleID] = frozenset(
    {
        AvrRuleID.ADMUX_CH0,
        AvrRuleID.ADMUX_CH1,
        AvrRuleID.ADMUX_CH2,
        AvrRuleID.ADMUX_CH3,
        AvrRuleID.ADMUX_CH4,
        AvrRuleID.ADMUX_CH5,
    }
)


def apply_rule_to_registers(regs: dict[str, int], rule_id: AvrRuleID | int) -> None:
    """Mutate an ATmega328P register bank dict in-place according to one AvrRuleID."""
    rid = AvrRuleID(int(rule_id))
    if AvrRuleID.DDRB_SET_PB0 <= rid <= AvrRuleID.DDRB_SET_PB5:
        regs["DDRB"] |= 1 << (rid - AvrRuleID.DDRB_SET_PB0)
    elif AvrRuleID.PORTB_SET_PB0 <= rid <= AvrRuleID.PORTB_SET_PB5:
        regs["PORTB"] |= 1 << (rid - AvrRuleID.PORTB_SET_PB0)
    elif AvrRuleID.DDRC_SET_PC0 <= rid <= AvrRuleID.DDRC_SET_PC5:
        regs["DDRC"] |= 1 << (rid - AvrRuleID.DDRC_SET_PC0)
    elif AvrRuleID.PORTC_SET_PC0 <= rid <= AvrRuleID.PORTC_SET_PC5:
        regs["PORTC"] |= 1 << (rid - AvrRuleID.PORTC_SET_PC0)
    elif rid == AvrRuleID.DDRD_SET_PD2:
        regs["DDRD"] |= 1 << 2
    elif rid == AvrRuleID.DDRD_SET_PD5:
        regs["DDRD"] |= 1 << 5
    elif rid == AvrRuleID.DDRD_SET_PD6:
        regs["DDRD"] |= 1 << 6
    elif rid == AvrRuleID.DDRD_SET_PD7:
        regs["DDRD"] |= 1 << 7
    elif rid == AvrRuleID.PORTD_SET_PD2:
        regs["PORTD"] |= 1 << 2
    elif rid == AvrRuleID.PORTD_SET_PD5:
        regs["PORTD"] |= 1 << 5
    elif rid == AvrRuleID.PORTD_SET_PD6:
        regs["PORTD"] |= 1 << 6
    elif rid == AvrRuleID.PORTD_SET_PD7:
        regs["PORTD"] |= 1 << 7
    elif rid == AvrRuleID.DDRD_CLR_PD2:
        regs["DDRD"] &= ~(1 << 2) & 0xFF
    elif rid == AvrRuleID.DDRB_CLR_PB0:
        regs["DDRB"] &= ~(1 << 0) & 0xFF
    elif rid == AvrRuleID.TCCR0A_FAST_PWM:
        regs["TCCR0A"] |= (1 << WGM01) | (1 << WGM00)
    elif rid == AvrRuleID.TCCR0A_COM0A1:
        regs["TCCR0A"] |= 1 << COM0A1
    elif rid == AvrRuleID.TCCR0A_COM0B1:
        regs["TCCR0A"] |= 1 << COM0B1
    elif rid == AvrRuleID.TCCR0B_PRESCALE_64:
        regs["TCCR0B"] |= (1 << CS01) | (1 << CS00)
    elif rid == AvrRuleID.TCCR0B_PRESCALE_8:
        regs["TCCR0B"] |= 1 << CS01
    elif rid == AvrRuleID.OCR0A_64:
        regs["OCR0A"] = 64
    elif rid == AvrRuleID.OCR0A_128:
        regs["OCR0A"] = 128
    elif rid == AvrRuleID.OCR0A_192:
        regs["OCR0A"] = 192
    elif rid == AvrRuleID.OCR0B_64:
        regs["OCR0B"] = 64
    elif rid == AvrRuleID.OCR0B_128:
        regs["OCR0B"] = 128
    elif rid == AvrRuleID.OCR0B_192:
        regs["OCR0B"] = 192
    elif rid == AvrRuleID.ADMUX_REFS0:
        regs["ADMUX"] |= 1 << REFS0
    elif AvrRuleID.ADMUX_CH0 <= rid <= AvrRuleID.ADMUX_CH5:
        ch = int(rid - AvrRuleID.ADMUX_CH0)
        regs["ADMUX"] = (regs["ADMUX"] & 0xF0) | ch
    elif rid == AvrRuleID.ADCSRA_ADEN:
        regs["ADCSRA"] |= 1 << ADEN
    elif rid == AvrRuleID.ADCSRA_PRESCALE_128:
        regs["ADCSRA"] |= (1 << ADPS2) | (1 << ADPS1) | (1 << ADPS0)
    elif rid == AvrRuleID.TWBR_72_100KHZ:
        regs["TWBR"] = 72
    elif rid == AvrRuleID.TWBR_12_400KHZ:
        regs["TWBR"] = 12
    elif rid == AvrRuleID.TWCR_TWEN:
        regs["TWCR"] |= 1 << TWEN


def get_legal_avr_actions(
    emitted_rules: Sequence[AvrRuleID | int],
    max_steps: int = 16,
) -> list[tuple[tuple[int, ...], AvrRuleID]]:
    """Return hardware-conflict-free legal (node_path, AvrRuleID) actions."""
    emitted = {AvrRuleID(int(r)) for r in emitted_rules}
    if AvrRuleID.END_INIT in emitted or len(emitted_rules) >= max_steps:
        return []

    hole_path = (len(emitted_rules),)
    if len(emitted_rules) == max_steps - 1:
        return [(hole_path, AvrRuleID.END_INIT)]

    has_i2c = bool(emitted & _I2C_RULES)
    has_pc45_or_adc45 = bool(emitted & _PC4_PC5_ADC4_ADC5_RULES)
    has_com0a1 = AvrRuleID.TCCR0A_COM0A1 in emitted
    has_com0b1 = AvrRuleID.TCCR0A_COM0B1 in emitted
    has_pd6_out = AvrRuleID.PORTD_SET_PD6 in emitted
    has_pd5_out = AvrRuleID.PORTD_SET_PD5 in emitted
    has_ocr0a = bool(emitted & _OCR0A_RULES)
    has_ocr0b = bool(emitted & _OCR0B_RULES)
    has_twbr = bool(emitted & _TWBR_RULES)
    has_tccr0b_pre = bool(emitted & _TCCR0B_PRESCALE_RULES)
    has_adc_ch = bool(emitted & _ADC_CH_RULES)

    legal: list[tuple[tuple[int, ...], AvrRuleID]] = []
    for rid in AvrRuleID:
        if rid in emitted:
            continue

        # Mutual exclusion: I2C vs PC4/PC5 & ADC4/ADC5
        if has_i2c and rid in _PC4_PC5_ADC4_ADC5_RULES:
            continue
        if has_pc45_or_adc45 and rid in _I2C_RULES:
            continue

        # Mutual exclusion: OC0A/OC0B vs PORTD digital output on PD6/PD5
        # (DDRD |= (1 << PD6)/(1 << PD5) remains legal because Fast PWM requires output dir!)
        if has_com0a1 and rid == AvrRuleID.PORTD_SET_PD6:
            continue
        if has_pd6_out and rid == AvrRuleID.TCCR0A_COM0A1:
            continue
        if has_com0b1 and rid == AvrRuleID.PORTD_SET_PD5:
            continue
        if has_pd5_out and rid == AvrRuleID.TCCR0A_COM0B1:
            continue

        # Single-choice field mutual exclusions
        if has_ocr0a and rid in _OCR0A_RULES:
            continue
        if has_ocr0b and rid in _OCR0B_RULES:
            continue
        if has_twbr and rid in _TWBR_RULES:
            continue
        if has_tccr0b_pre and rid in _TCCR0B_PRESCALE_RULES:
            continue
        if has_adc_ch and rid in _ADC_CH_RULES:
            continue

        # Opposite DDR set/clear guard
        if rid == AvrRuleID.DDRD_CLR_PD2 and AvrRuleID.DDRD_SET_PD2 in emitted:
            continue
        if rid == AvrRuleID.DDRD_SET_PD2 and AvrRuleID.DDRD_CLR_PD2 in emitted:
            continue
        if rid == AvrRuleID.DDRB_CLR_PB0 and AvrRuleID.DDRB_SET_PB0 in emitted:
            continue
        if rid == AvrRuleID.DDRB_SET_PB0 and AvrRuleID.DDRB_CLR_PB0 in emitted:
            continue

        legal.append((hole_path, rid))

    return legal


def render_avr_c(emitted_rules: Sequence[AvrRuleID | int]) -> str:
    """Render emitted ATmega328P rules into clean bare-metal <avr/io.h> C."""
    lines = ["#include <avr/io.h>", "", "void avr_init(void) {"]
    body = [
        f"    {RULE_TO_C[AvrRuleID(int(r))]}"
        for r in emitted_rules
        if AvrRuleID(int(r)) != AvrRuleID.END_INIT
    ]
    if not body:
        lines.append("    /* no register writes */")
    else:
        lines.extend(body)
    lines.append("}")
    return "\n".join(lines)
