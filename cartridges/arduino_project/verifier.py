"""Deterministic verifier for stateful multi-turn Arduino projects.

Zero PyTorch imports allowed in cartridges/.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Mapping

from cartridges.arduino_project.boards import get_board, normalize_pin
from cartridges.arduino_project.state import ProjectState
from cartridges.base import VerificationResult


@dataclass(frozen=True)
class ArduinoVerificationResult(VerificationResult):
    """VerificationResult extended with optional Stage-2 arduino-cli compile status."""

    compiled: bool | None = None
    compile_stderr: str | None = None


def _run_arduino_cli_compile(
    sketch_code: str,
    fqbn: str,
    timeout_s: int = 30,
) -> tuple[bool | None, str | None]:
    """Run optional Stage-2 `arduino-cli compile --fqbn <fqbn>` if installed."""
    cli = shutil.which("arduino-cli")
    if not cli:
        return None, None

    with tempfile.TemporaryDirectory(prefix="quintessa_ino_") as tmpdir:
        sketch_dir = Path(tmpdir) / "sketch"
        sketch_dir.mkdir(parents=True, exist_ok=True)
        (sketch_dir / "sketch.ino").write_text(sketch_code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [cli, "compile", "--fqbn", fqbn, str(sketch_dir)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"arduino-cli compile timed out after {timeout_s}s"
        except OSError as exc:
            return False, str(exc)

        if proc.returncode == 0:
            return True, None
        stderr = (proc.stderr or proc.stdout or "").strip()
        return False, stderr or f"arduino-cli exited with code {proc.returncode}"


def _balanced_delimiters(code: str) -> bool:
    stack: list[str] = []
    pairs = {")": "(", "}": "{"}
    in_line_comment = False
    i = 0
    while i < len(code):
        ch = code[i]
        if ch == "\n":
            in_line_comment = False
        elif not in_line_comment and code[i : i + 2] == "//":
            in_line_comment = True
            i += 1
        elif not in_line_comment:
            if ch in ("(", "{"):
                stack.append(ch)
            elif ch in (")", "}"):
                if not stack or stack[-1] != pairs[ch]:
                    return False
                stack.pop()
        i += 1
    return not stack


_PIN_WRITE_RE = re.compile(
    r"\b(?:digitalWrite|analogWrite)\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,"
)


def check_project_invariants(state: ProjectState) -> list[str]:
    """Check hardware pin legality, duplicate init, and syntax invariants."""
    errors: list[str] = []
    try:
        board = get_board(state.board)
    except KeyError as exc:
        return [str(exc)]

    seen_pins: dict[str, str] = {}
    for pin, role in state.occupied_pins:
        try:
            canon = normalize_pin(pin, board)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if canon in seen_pins and seen_pins[canon] != role:
            errors.append(f"Pin conflict: {canon} assigned to {seen_pins[canon]!r} and {role!r}")
        seen_pins[canon] = role

    serial_inits = sum(1 for stmt in state.setup_stmts if "Serial.begin(" in stmt)
    if serial_inits > 1:
        errors.append(f"Duplicate Serial.begin() calls found: {serial_inits}")

    pin_writers: dict[str, int] = {}
    for stmt in state.loop_stmts:
        written_in_stmt = set(_PIN_WRITE_RE.findall(stmt))
        for pin_ident in written_in_stmt:
            pin_writers[pin_ident] = pin_writers.get(pin_ident, 0) + 1
    for pin_ident, count in sorted(pin_writers.items()):
        if count > 1:
            errors.append(
                f"Competing writers to {pin_ident} in loop(): "
                f"written by {count} independent statements"
            )

    rendered = state.render_ino()
    if not _balanced_delimiters(rendered):
        errors.append("Unbalanced braces or parentheses in rendered .ino sketch")

    return errors


def _normalize_pin_role_pair(first: Any, second: Any, board: str) -> tuple[str, str]:
    """Normalize a (pin, role) pair, tolerating flipped (role, pin) order from small routers."""
    try:
        return normalize_pin(first, board), str(second)
    except ValueError:
        return normalize_pin(second, board), str(first)


def _extract_requirements(spec: Any) -> dict[str, Any]:
    if spec is None:
        return {}
    req = getattr(spec, "requirements", None)
    if req is None and isinstance(spec, Mapping):
        req = spec.get("requirements", spec)
    if isinstance(req, Mapping):
        return dict(req)
    return {}


def verify_project_state(
    state: ProjectState,
    spec: Any = None,
    *,
    compile_check: bool = False,
    compile_timeout: int = 30,
) -> ArduinoVerificationResult:
    """Strictly verify a ProjectState against hardware invariants and turn requirements."""
    rendered = state.render_ino()
    errors = check_project_invariants(state)
    if errors:
        return ArduinoVerificationResult(
            solved=False,
            pass_ratio=0.0,
            soft_score=0.0,
            passed=0,
            total=len(errors),
            output=rendered,
            error="; ".join(errors),
            compiled=None,
            compile_stderr=None,
        )

    reqs = _extract_requirements(spec)
    checks: list[tuple[str, bool]] = []

    for header in reqs.get("includes", ()) or ():
        checks.append((f"include:{header}", state.has_include(str(header))))

    for role in reqs.get("roles", ()) or ():
        role_str = str(role)
        if role_str.upper() == "SERIAL":
            checks.append(("role:SERIAL", state.has_setup("Serial.begin(")))
        else:
            checks.append((f"role:{role_str}", state.has_role(role_str)))

    pin_assignments = reqs.get("pin_assignments", {}) or {}
    if isinstance(pin_assignments, Mapping):
        pa_items = pin_assignments.items()
    else:
        pa_items = pin_assignments
    for pin, role in pa_items:
        canon, eff_role = _normalize_pin_role_pair(pin, role, state.board)
        checks.append((f"pin:{canon}={eff_role}", state.occupied_map.get(canon) == eff_role))

    for needle in reqs.get("setup_contains", ()) or ():
        checks.append((f"setup:{needle}", state.has_setup(str(needle))))

    for needle in reqs.get("loop_contains", ()) or ():
        checks.append((f"loop:{needle}", state.has_loop(str(needle))))

    if reqs.get("nonblocking"):
        has_delay = any("delay(" in stmt for stmt in state.loop_stmts)
        checks.append(("nonblocking:no_delay", not has_delay))

    # Preserve prior-turn occupied pins if specified
    for pin, role in (reqs.get("preserve_pins", ()) or ()):
        canon, eff_role = _normalize_pin_role_pair(pin, role, state.board)
        checks.append((f"preserve:{canon}={eff_role}", state.occupied_map.get(canon) == eff_role))

    if not checks:
        passed, total, ratio, err_msg = 1, 1, 1.0, None
    else:
        passed = sum(1 for _label, ok in checks if ok)
        total = len(checks)
        ratio = passed / total
        missing = [label for label, ok in checks if not ok]
        err_msg = f"Missing requirements: {', '.join(missing)}" if missing else None

    solved = passed == total
    compiled: bool | None = None
    compile_stderr: str | None = None
    if compile_check and solved:
        compiled, compile_stderr = _run_arduino_cli_compile(
            rendered,
            fqbn=state.board,
            timeout_s=compile_timeout,
        )
        if compiled is False:
            solved = False
            err_msg = f"arduino-cli compile failed: {compile_stderr}"

    return ArduinoVerificationResult(
        solved=solved,
        pass_ratio=ratio,
        soft_score=ratio,
        passed=passed,
        total=total,
        output=rendered,
        error=err_msg,
        compiled=compiled,
        compile_stderr=compile_stderr,
    )
