"""Input validation, risk policy, and the append-only audit log."""
from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
AUDIT_PATH = DATA_DIR / "audit.jsonl"

RISK = {
    "help": "none",
    "system_info": "none",
    "list_running": "none",
    "show_expenses": "none",
    "search_notes": "none",
    "find_file": "low",
    "open_app": "low",
    "log_expense": "low",
    "add_note": "low",
    "set_timer": "low",
    "organize_downloads": "medium",
    "undo_organize": "medium",
}
NEEDS_CONFIRM = {"none": False, "low": False, "medium": True}
MIN_CONFIDENCE = {"none": 0.5, "low": 0.6, "medium": 0.8}
OUTCOMES = {"ok", "refused", "cancelled", "error"}

_SECRET_WORDS = re.compile(
    r"\b(?:password|passwd|pwd|token|api[\s_-]?key|apikey)\b", re.IGNORECASE
)
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")


class SafetyError(Exception):
    """A user-facing validation or policy failure."""


def sanitize(text: str) -> str:
    if not isinstance(text, str):
        raise SafetyError("Please type a command.")
    # Control characters become spaces so words on separate lines stay separate.
    printable = "".join(ch if ch.isprintable() else " " for ch in text)
    cleaned = " ".join(printable.split())
    if not cleaned:
        raise SafetyError("Please type a command.")
    if len(cleaned) > 300:
        raise SafetyError("That command is too long (max 300 characters).")
    return cleaned


def parse_amount(value: Any) -> float:
    text = str(value).strip().replace(",", "")
    text = re.sub(r"^[\$€£]", "", text)
    try:
        amount = Decimal(text)
    except InvalidOperation as exc:
        raise SafetyError("Amount must be a number.") from exc
    if not amount.is_finite():
        raise SafetyError("Amount must be a number.")
    if amount <= 0:
        raise SafetyError("Amount must be more than 0.")
    if amount > Decimal("100000"):
        raise SafetyError("Amount must be at most 100,000.")
    return float(amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def parse_minutes(value: Any) -> int:
    try:
        number = float(str(value).strip())
    except ValueError as exc:
        raise SafetyError("Minutes must be a whole number.") from exc
    if not math.isfinite(number):
        raise SafetyError("Minutes must be a whole number.")
    minutes = int(number)
    if minutes < 0 or minutes > 1_440:
        raise SafetyError("Minutes must be between 0 and 1,440.")
    return minutes


def looks_secret(text: str) -> bool:
    if _SECRET_WORDS.search(text):
        return True
    for match in _CARD.finditer(text):
        digits = re.sub(r"\D", "", match.group())
        if 13 <= len(digits) <= 19:
            return True
    return False


def _short(value: Any, limit: int) -> str:
    text = str(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def audit(
    intent: str,
    slots: dict[str, Any] | None = None,
    outcome: str = "ok",
    detail: str = "",
) -> None:
    if outcome not in OUTCOMES:
        raise ValueError(f"invalid audit outcome: {outcome}")
    clean_slots = {}
    for key, value in (slots or {}).items():
        clean_slots[key] = "[redacted]" if key == "note" else _short(value, 80)
    record = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "intent": intent,
        "slots": clean_slots,
        "outcome": outcome,
        "detail": _short(detail, 200),
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with AUDIT_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_audit(n: int = 20) -> list[str]:
    if n <= 0 or not AUDIT_PATH.exists():
        return []
    try:
        lines = AUDIT_PATH.read_text(encoding="utf-8").splitlines()[-n:]
    except OSError:
        return []
    entries = []
    for line in lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        slots = ", ".join(f"{k}={v}" for k, v in record.get("slots", {}).items())
        parts = [
            record.get("ts", ""),
            record.get("intent", "?"),
            record.get("outcome", "?"),
            slots,
            record.get("detail", ""),
        ]
        entries.append("  ".join(part for part in parts if part))
    return entries
