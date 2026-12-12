import os
import time

import pytest

import actions
import safety
from assistant import Assistant


class FakeClassifier:
    def __init__(self, intent, confidence=0.99):
        self.intent = intent
        self.confidence = confidence

    def predict(self, text):
        return self.intent, self.confidence


@pytest.fixture
def downloads(tmp_path, monkeypatch):
    folder = tmp_path / "Downloads"
    folder.mkdir()
    monkeypatch.setattr(actions, "_downloads_dir", lambda: folder)
    return folder


def old_file(path):
    path.write_text("x", encoding="utf-8")
    stamp = time.time() - 300
    os.utime(path, (stamp, stamp))
    return path


def test_medium_intent_previews_then_confirms(downloads):
    source = old_file(downloads / "report.pdf")
    assistant = Assistant(FakeClassifier("organize_downloads"), safe_mode=False)

    response = assistant.handle("organize downloads")

    assert response.needs_confirm
    assert "report.pdf" in response.preview_text
    assert source.exists()
    assert assistant.pending is not None

    result = assistant.confirm()

    assert "Moved 1 file(s)" in result.text
    assert not source.exists()
    assert (downloads / "Documents" / "report.pdf").exists()
    assert len(safety.read_audit(10)) == 2


def test_low_confidence_is_refused(downloads):
    assistant = Assistant(FakeClassifier("open_app", 0.1))
    response = assistant.handle("open notepad")
    assert "not confident" in response.text.lower()
    assert assistant.pending is None


def test_safe_mode_is_on_by_default():
    assert Assistant(FakeClassifier("help")).safe_mode


def test_safe_mode_blocks_medium_intents(downloads):
    source = old_file(downloads / "report.pdf")
    assistant = Assistant(FakeClassifier("organize_downloads"), safe_mode=True)

    response = assistant.handle("organize downloads")

    assert response.needs_confirm is False
    assert "safe mode" in response.text.lower()
    assert assistant.pending is None
    assert source.exists()


def test_cancel_clears_pending(downloads):
    old_file(downloads / "report.pdf")
    assistant = Assistant(FakeClassifier("organize_downloads"), safe_mode=False)
    assistant.handle("organize downloads")

    response = assistant.cancel()

    assert response.text == "Cancelled."
    assert assistant.pending is None
    assert "cancelled" in "\n".join(safety.read_audit(10))


def test_unknown_intent_is_refused():
    assistant = Assistant(FakeClassifier("bogus"))
    response = assistant.handle("do something")
    assert "don't have an action" in response.text
    assert assistant.pending is None


def test_confirm_without_pending():
    assistant = Assistant(FakeClassifier("help"))
    assert assistant.confirm().text == "There is nothing to confirm."


def test_undo_requires_confirmation(downloads):
    source = old_file(downloads / "report.pdf")
    actions.organize_apply({})
    assistant = Assistant(FakeClassifier("undo_organize"), safe_mode=False)

    response = assistant.handle("undo organize")

    assert response.needs_confirm
    assert "Restore 1 file(s)" in response.preview_text
    assert (downloads / "Documents" / "report.pdf").exists()

    result = assistant.confirm()

    assert "Restored 1 file(s)" in result.text
    assert source.exists()


def test_low_risk_path_writes_one_audit_record():
    assistant = Assistant(FakeClassifier("help"))
    response = assistant.handle("help")
    assert "I can:" in response.text
    assert response.intent == "help"
    assert len(safety.read_audit(10)) == 1


def test_list_intents_are_reported_for_tab_routing():
    apps = Assistant(FakeClassifier("list_apps")).handle("show apps")
    todos = Assistant(FakeClassifier("list_todos")).handle("show todos")
    assert apps.intent == "list_apps"
    assert todos.intent == "list_todos"


@pytest.mark.parametrize("command", ["exit", "bye", "goodbye", "  GOODBYE  "])
def test_exit_commands_bypass_intent_classifier(command):
    class NoClassifier:
        def predict(self, text):
            raise AssertionError("exit commands should not be classified")

    response = Assistant(NoClassifier()).handle(command)
    assert response.intent == "exit"
    assert response.text == "Goodbye."
