import json

import pytest

import safety
from safety import SafetyError


def test_sanitize_strips_control_characters_and_collapses_space():
    assert safety.sanitize("  open\n\tdiscord\x00  ") == "open discord"
    assert safety.sanitize("a" * 300) == "a" * 300


def test_sanitize_rejects_empty_and_overlong_input():
    with pytest.raises(SafetyError):
        safety.sanitize("")
    with pytest.raises(SafetyError):
        safety.sanitize("   \n\t ")
    with pytest.raises(SafetyError):
        safety.sanitize("a" * 301)


def test_parse_minutes_bounds():
    assert safety.parse_minutes("0") == 0
    assert safety.parse_minutes("1440") == 1440
    for bad in ("-1", "1441", "abc", "", "inf"):
        with pytest.raises(SafetyError):
            safety.parse_minutes(bad)


def test_parse_fractional_timer_units():
    assert safety.parse_duration_seconds("1.5", "hours") == 5400
    assert safety.parse_duration_seconds("0.25", "minutes") == 15
    assert safety.parse_duration_seconds("2.5", "seconds") == 2.5
    with pytest.raises(SafetyError):
        safety.parse_duration_seconds("24.1", "hours")
    with pytest.raises(SafetyError):
        safety.parse_duration_seconds("nan", "minutes")


def test_audit_writes_one_truncated_record():
    safety.audit(
        "add_todo",
        {"item": "x" * 200},
        "ok",
        "done",
    )
    lines = safety.AUDIT_PATH.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["intent"] == "add_todo"
    assert record["outcome"] == "ok"
    assert len(record["slots"]["item"]) == 80
    assert record["detail"] == "done"
    assert len(safety.read_audit(5)) == 1


def test_audit_rejects_unknown_outcome():
    with pytest.raises(ValueError):
        safety.audit("help", {}, "finished")
