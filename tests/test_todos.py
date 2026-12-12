import pytest

import actions
from safety import SafetyError


def test_todo_round_trip():
    assert actions.add_todo({"item": "buy milk"}) == "Added todo: buy milk"

    rows = actions.todos()
    assert len(rows) == 1
    assert rows[0]["text"] == "buy milk"
    assert rows[0]["done"] == 0

    assert "complete todo buy milk" in actions.HELP_TEXT
    assert actions.complete_todo({"item": "milk"}) == "Completed: buy milk"
    assert actions.todos()[0]["done"] == 1


def test_todo_validation_and_matching():
    with pytest.raises(SafetyError):
        actions.add_todo({"item": "   "})
    with pytest.raises(SafetyError):
        actions.add_todo({"item": "x" * 201})
    with pytest.raises(SafetyError):
        actions.complete_todo({"item": "missing"})


def test_todo_ui_helpers():
    actions.add_todo({"item": "first"})
    actions.add_todo({"item": "second"})
    second = actions.todos()[1]
    actions.set_todo_done(second["id"], True)
    assert actions.clear_done_todos() == 1
    actions.delete_todo(actions.todos()[0]["id"])
    assert actions.todos() == []


def test_list_todos_is_empty_message():
    assert actions.list_todos({}) == "Your todo list is empty."
