import pytest

import actions
import safety


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setattr(safety, "DATA_DIR", data)
    monkeypatch.setattr(safety, "AUDIT_PATH", data / "audit.jsonl")
    monkeypatch.setattr(actions, "DATA_DIR", data)
    monkeypatch.setattr(actions, "DB_PATH", data / "app.db")
    monkeypatch.setattr(actions, "JOURNAL_PATH", data / "last_organize.json")
    monkeypatch.setattr(actions, "_DISCOVERED", {})
    actions.MESSAGES.clear()
    actions._TIMERS.clear()
    yield
    actions.MESSAGES.clear()
    actions._TIMERS.clear()
