"""Deterministic board and library definitions for the arduino_project cartridge.

Zero PyTorch imports allowed in cartridges/.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class LibrarySpec:
    """Metadata and init contract for a supported Arduino library header."""

    header: str
    description: str
    init_signature: str | None = None
    requires_i2c: bool = False
    variants: tuple[str, ...] = ()


@dataclass(frozen=True)
class BoardSpec:
    """Immutable hardware pinout and capability manifest for an Arduino board."""

    board_id: str
    mcu: str
    digital_pins: tuple[str, ...]
    analog_pins: tuple[str, ...]
    pwm_pins: tuple[str, ...]
    i2c_pins: tuple[str, ...]
    spi_pins: tuple[str, ...]
    pin_aliases: tuple[tuple[str, str], ...] = ()
    default_led_pin: str = "D13"

    @property
    def all_pins(self) -> tuple[str, ...]:
        return self.digital_pins + self.analog_pins

    @property
    def alias_map(self) -> dict[str, str]:
        return dict(self.pin_aliases)


LIBRARIES: dict[str, LibrarySpec] = {
    "Arduino.h": LibrarySpec(
        header="Arduino.h",
        description="Core Arduino GPIO, timing, analog, and Serial runtime.",
        init_signature=None,
    ),
    "Wire.h": LibrarySpec(
        header="Wire.h",
        description="Hardware I2C / TWI bus communication.",
        init_signature="Wire.begin();",
        requires_i2c=True,
    ),
    "DHT.h": LibrarySpec(
        header="DHT.h",
        description="DHT11 / DHT22 digital temperature and humidity sensor library.",
        init_signature="DHT dht(PIN, DHT22); // dht.begin();",
        variants=("DHT11", "DHT22"),
    ),
    "Servo.h": LibrarySpec(
        header="Servo.h",
        description="Timer-backed RC servo control library.",
        init_signature="Servo servo; // servo.attach(PIN);",
    ),
    "LiquidCrystal_I2C.h": LibrarySpec(
        header="LiquidCrystal_I2C.h",
        description="I2C character LCD driver (e.g. 16x2 at 0x27).",
        init_signature="LiquidCrystal_I2C lcd(0x27, 16, 2); // lcd.init(); lcd.backlight();",
        requires_i2c=True,
    ),
}


ARDUINO_UNO = BoardSpec(
    board_id="arduino:avr:uno",
    mcu="ATmega328P",
    digital_pins=tuple(f"D{i}" for i in range(2, 14)),
    analog_pins=tuple(f"A{i}" for i in range(6)),
    pwm_pins=("D3", "D5", "D6", "D9", "D10", "D11"),
    i2c_pins=("A4", "A5"),
    spi_pins=("D10", "D11", "D12", "D13"),
    pin_aliases=(
        ("SDA", "A4"),
        ("SCL", "A5"),
        ("LED_BUILTIN", "D13"),
        ("SS", "D10"),
        ("MOSI", "D11"),
        ("MISO", "D12"),
        ("SCK", "D13"),
    ),
    default_led_pin="D13",
)

BOARDS: dict[str, BoardSpec] = {
    ARDUINO_UNO.board_id: ARDUINO_UNO,
}


def get_board(board_id: str = "arduino:avr:uno") -> BoardSpec:
    """Return the BoardSpec for board_id or raise KeyError."""
    if board_id not in BOARDS:
        known = ", ".join(sorted(BOARDS))
        raise KeyError(f"Unsupported board {board_id!r}. Available: {known}")
    return BOARDS[board_id]


def normalize_pin(pin: int | str, board: BoardSpec | str = ARDUINO_UNO) -> str:
    """Normalize pin identifiers like 13, '13', 'd13', 'SDA', 'a0' to canonical labels."""
    b = get_board(board) if isinstance(board, str) else board
    raw = str(pin).strip().upper()
    if not raw:
        raise ValueError("Pin identifier must be non-empty")
    if raw in b.alias_map:
        return b.alias_map[raw]
    if raw.isdigit():
        candidate = f"D{int(raw)}"
        if candidate in b.digital_pins:
            return candidate
        raise ValueError(f"Digital pin {pin!r} is not legal on {b.board_id} (allowed: D2-D13)")
    if raw.startswith("D") and raw[1:].isdigit():
        candidate = f"D{int(raw[1:])}"
        if candidate in b.digital_pins:
            return candidate
        raise ValueError(f"Digital pin {pin!r} is not legal on {b.board_id} (allowed: D2-D13)")
    if raw.startswith("A") and raw[1:].isdigit():
        candidate = f"A{int(raw[1:])}"
        if candidate in b.analog_pins:
            return candidate
        raise ValueError(f"Analog pin {pin!r} is not legal on {b.board_id} (allowed: A0-A5)")
    raise ValueError(f"Unknown pin {pin!r} for board {b.board_id}")


def pin_to_arduino_expr(pin: int | str, board: BoardSpec | str = ARDUINO_UNO) -> str:
    """Format a canonical pin as an Arduino C++ literal (e.g. 'D13' -> '13', 'A0' -> 'A0')."""
    canon = normalize_pin(pin, board)
    if canon.startswith("D"):
        return canon[1:]
    return canon


def is_digital_pin(pin: int | str, board: BoardSpec | str = ARDUINO_UNO) -> bool:
    b = get_board(board) if isinstance(board, str) else board
    try:
        return normalize_pin(pin, b) in b.digital_pins
    except ValueError:
        return False


def is_analog_pin(pin: int | str, board: BoardSpec | str = ARDUINO_UNO) -> bool:
    b = get_board(board) if isinstance(board, str) else board
    try:
        return normalize_pin(pin, b) in b.analog_pins
    except ValueError:
        return False


def is_pwm_pin(pin: int | str, board: BoardSpec | str = ARDUINO_UNO) -> bool:
    b = get_board(board) if isinstance(board, str) else board
    try:
        return normalize_pin(pin, b) in b.pwm_pins
    except ValueError:
        return False


def check_pin_allocation(
    board: BoardSpec | str,
    occupied_pins: Mapping[str, str],
    pin: int | str,
    role: str,
) -> str | None:
    """Return an error message if allocating pin->role violates the board contract."""
    b = get_board(board) if isinstance(board, str) else board
    try:
        canon = normalize_pin(pin, b)
    except ValueError as exc:
        return str(exc)

    existing = occupied_pins.get(canon)
    if existing is not None and existing != role:
        return (
            f"Pin conflict on {b.board_id}: {canon} is already occupied by "
            f"{existing!r} and cannot be reassigned to {role!r}"
        )
    return None
