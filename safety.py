from __future__ import annotations

import json
import math
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
AUDIT_PATH = DATA_DIR / "audit.jsonl"

RISK = {
    "help": "none",
    "system_info": "none",
    "list_running": "none",
    "list_todos": "none",
    "list_apps": "none",
    "find_file": "low",
    "open_app": "low",
    "add_todo": "low",
    "complete_todo": "low",
    "set_timer": "low",
    "organize_downloads": "medium",
    "undo_organize": "medium",
}
NEEDS_CONFIRM = {"none": False, "low": False, "medium": True}
MIN_CONFIDENCE = {"none": 0.5, "low": 0.6, "medium": 0.8}
OUTCOMES = {"ok", "refused", "cancelled", "error"}


class SafetyError(Exception):
    pass

def sanitize(text: str) -> str:
    if not isinstance(text, str):
        raise SafetyError("Please type a command.")
    printable = "".join(ch if ch.isprintable() else " " for ch in text)
    cleaned = " ".join(printable.split())
    if not cleaned:
        raise SafetyError("Please type a command.")
    if len(cleaned) > 300:
        raise SafetyError("That command is too long (max 300 characters).")
    return cleaned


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


def parse_duration_seconds(value: Any, unit: str) -> float:
    try:
        number = float(str(value).strip())
    except ValueError as exc:
        raise SafetyError("Timer duration must be a number.") from exc
    if not math.isfinite(number) or number < 0:
        raise SafetyError("Timer duration must be a non-negative number.")
    units = {
        "s": 1,
        "sec": 1,
        "second": 1,
        "seconds": 1,
        "m": 60,
        "min": 60,
        "minute": 60,
        "minutes": 60,
        "h": 3600,
        "hr": 3600,
        "hour": 3600,
        "hours": 3600,
    }
    multiplier = units.get(str(unit).strip().lower())
    if multiplier is None:
        raise SafetyError("Use seconds, minutes, or hours.")
    seconds = number * multiplier
    if seconds > 86_400:
        raise SafetyError("Timer duration must be at most 24 hours.")
    return seconds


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
        clean_slots[key] = _short(value, 80)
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
        with AUDIT_PATH.open(encoding="utf-8") as handle:
            lines = list(deque(handle, maxlen=n))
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
