import time

import pytest

import actions
from safety import SafetyError


def test_resolve_app_exact_typo_and_nonsense():
    assert actions.resolve_app("notepad") == "notepad"
    assert actions.resolve_app("notpad") == "notepad"
    with pytest.raises(SafetyError):
        actions.resolve_app("definitely not an app")


def test_open_unknown_app_does_not_launch():
    with pytest.raises(SafetyError):
        actions.open_app({"app": "definitely not an app"})


def test_resolve_app_uses_scanned_start_menu(tmp_path, monkeypatch):
    (tmp_path / "Fake App.lnk").write_text("", encoding="utf-8")
    (tmp_path / "Uninstall Fake App.lnk").write_text("", encoding="utf-8")
    monkeypatch.setattr(actions, "_start_menu_dirs", lambda: [tmp_path])
    monkeypatch.setattr(actions, "_DISCOVERED", None)

    apps = actions.installed_apps()
    assert "fake app" in apps
    assert not any("uninstall" in name for name in apps)
    assert actions.resolve_app("fake app") == "fake app"
    assert actions.resolve_app("fake ap") == "fake app"


def test_find_files_query_too_short():
    with pytest.raises(SafetyError):
        actions.find_files("ab")


def test_find_files_caps_results_and_skips_hidden_dirs(tmp_path):
    for index in range(25):
        (tmp_path / f"report_{index:02d}.txt").write_text("x", encoding="utf-8")
    hidden = tmp_path / ".hidden"
    hidden.mkdir()
    (hidden / "report_secret.txt").write_text("x", encoding="utf-8")

    results = actions.find_files("report", root=tmp_path)
    assert len(results) == actions.MAX_RESULTS
    assert all(".hidden" not in str(path) for path in results)


def test_timer_cap_is_five(monkeypatch):
    class FakeTimer:
        def __init__(self, *args, **kwargs):
            self.alive = True

        def is_alive(self):
            return True

        def start(self):
            pass

    monkeypatch.setattr(actions.threading, "Timer", FakeTimer)
    for _ in range(actions.MAX_TIMERS):
        actions.set_timer({"minutes": 5})
    with pytest.raises(SafetyError):
        actions.set_timer({"minutes": 5})


def test_timer_accepts_fractional_hours(monkeypatch):
    delays = []

    class FakeTimer:
        def __init__(self, delay, callback, args):
            delays.append(delay)
            self.callback = callback
            self.args = args
            self.alive = True

        def is_alive(self):
            return self.alive

        def start(self):
            pass

    monkeypatch.setattr(actions.threading, "Timer", FakeTimer)
    assert actions.set_timer({"duration": "1.5", "unit": "hours"}) == "Timer set for 1.5 hours."
    assert delays == [5400]


def test_timer_completion_reaches_messages():
    actions.set_timer({"minutes": 0})
    deadline = time.time() + 3
    while not actions.MESSAGES and time.time() < deadline:
        time.sleep(0.02)
    assert any("Timer finished" in message for message in actions.MESSAGES)


def test_system_info_is_readable():
    text = actions.system_info()
    assert "CPU:" in text and "RAM:" in text
    assert "Disk:" in text


def test_system_info_handles_missing_battery_sensor(monkeypatch):
    import psutil

    def missing_sensor():
        raise FileNotFoundError

    monkeypatch.setattr(psutil, "sensors_battery", missing_sensor)
    assert "Battery: not available" in actions.system_info()
