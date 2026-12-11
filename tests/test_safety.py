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


def test_parse_amount_bounds_and_rounding():
    assert safety.parse_amount("12.50") == 12.5
    assert safety.parse_amount("$1,200.5") == 1200.5
    assert safety.parse_amount("12.567") == 12.57
    assert safety.parse_amount("12.505") == 12.51
    for bad in ("0", "-1", "100000.01", "abc", "", "nan"):
        with pytest.raises(SafetyError):
            safety.parse_amount(bad)


def test_parse_minutes_bounds():
    assert safety.parse_minutes("0") == 0
    assert safety.parse_minutes("1440") == 1440
    for bad in ("-1", "1441", "abc", "", "inf"):
        with pytest.raises(SafetyError):
            safety.parse_minutes(bad)


@pytest.mark.parametrize(
    "text",
    [
        "my password is hunter2",
        "token abc123",
        "api key 998877",
        "4111 1111 1111 1111",
        "4111111111111111",
    ],
)
def test_looks_secret_positive(text):
    assert safety.looks_secret(text)


@pytest.mark.parametrize(
    "text",
    [
        "meeting at 12:30",
        "budget 2026",
        "call 123456789012",
        "tokenize this sentence",
    ],
)
def test_looks_secret_negative(text):
    assert not safety.looks_secret(text)


def test_audit_writes_one_truncated_record():
    safety.audit(
        "add_note",
        {"note": "my private note", "item": "x" * 200},
        "ok",
        "done",
    )
    lines = safety.AUDIT_PATH.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["intent"] == "add_note"
    assert record["outcome"] == "ok"
    assert record["slots"]["note"] == "[redacted]"
    assert len(record["slots"]["item"]) == 80
    assert record["detail"] == "done"
    assert len(safety.read_audit(5)) == 1


def test_audit_rejects_unknown_outcome():
    with pytest.raises(ValueError):
        safety.audit("help", {}, "finished")
