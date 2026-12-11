import pytest

import actions
from safety import SafetyError


def test_note_round_trip():
    assert actions.add_note({"note": "buy milk and eggs"}) == "Note saved."
    result = actions.search_notes({"query": "milk"})
    assert "buy milk and eggs" in result


def test_secret_note_is_refused():
    with pytest.raises(SafetyError):
        actions.add_note({"note": "password is hunter2"})
    assert actions.search_notes({"query": "password"}) == "No notes saved yet."


def test_note_search_without_match():
    actions.add_note({"note": "buy milk and eggs"})
    assert "No notes matched" in actions.search_notes({"query": "zzzz"})


def test_expense_is_logged_and_summarized():
    result = actions.log_expense({"amount": "12.50", "item": "coffee"})
    assert "12.50" in result
    assert "Food" in result

    summary = actions.expense_summary()
    assert summary["count"] == 1
    assert summary["total"] == 12.5
    assert summary["categories"][0] == ("Food", 12.5)

    shown = actions.show_expenses({})
    assert "12.50" in shown
    assert "Food" in shown


def test_expense_rejects_bad_amount():
    with pytest.raises(SafetyError):
        actions.log_expense({"amount": "0", "item": "coffee"})
