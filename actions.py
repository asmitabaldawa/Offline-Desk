from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz, process

from nlu import INTENT_TEMPLATES
from safety import RISK, SafetyError, parse_duration_seconds

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "app.db"
JOURNAL_PATH = DATA_DIR / "last_organize.json"

MESSAGES: list[str] = []
_TIMERS: list[threading.Timer] = []
MAX_TIMERS = 5
PARTIAL_SUFFIXES = {".crdownload", ".part", ".tmp", ".download"}
RECENT_SECONDS = 120
MAX_RESULTS = 20
FIND_DEADLINE = 3.0

if sys.platform.startswith("win"):
    APPS = {
        "notepad": "notepad.exe",
        "calculator": "calc.exe",
        "paint": "mspaint.exe",
        "file explorer": "explorer.exe",
        "chrome": "chrome.exe",
        "firefox": "firefox.exe",
        "edge": "msedge.exe",
        "discord": "discord.exe",
        "spotify": "spotify.exe",
        "vscode": "code.exe",
    }
elif sys.platform == "darwin":
    APPS = {
        "notepad": "TextEdit",
        "calculator": "Calculator",
        "paint": "Preview",
        "file explorer": "Finder",
        "chrome": "Google Chrome",
        "firefox": "Firefox",
        "edge": "Microsoft Edge",
        "discord": "Discord",
        "spotify": "Spotify",
        "vscode": "Visual Studio Code",
    }
else:
    APPS = {
        "notepad": "gedit",
        "calculator": "gnome-calculator",
        "paint": "gimp",
        "file explorer": "nautilus",
        "chrome": "google-chrome",
        "firefox": "firefox",
        "edge": "microsoft-edge",
        "discord": "discord",
        "spotify": "spotify",
        "vscode": "code",
    }

_APP_SUFFIXES = {".lnk"}
_SKIP_APP_WORDS = (
    "uninstall",
    "readme",
    "release notes",
    "documentation",
    "website",
    "manual",
)
_DISCOVERED: dict[str, str] | None = None


def _start_menu_dirs() -> list[Path]:
    if sys.platform.startswith("win"):
        roots = (
            Path(os.environ.get("APPDATA", ""))
            / "Microsoft/Windows/Start Menu/Programs",
            Path(os.environ.get("ProgramData", ""))
            / "Microsoft/Windows/Start Menu/Programs",
        )
    else:
        roots = ()
    return [root for root in roots if root.is_dir()]


def _scan_start_menu(roots: list[Path]) -> dict[str, str]:
    found: dict[str, str] = {}
    for root in roots:
        for dirpath, _dirnames, filenames in os.walk(
            root, onerror=lambda _error: None
        ):
            for filename in filenames:
                path = Path(dirpath) / filename
                if path.suffix.lower() not in _APP_SUFFIXES:
                    continue
                name = path.stem.strip().lower()
                if name and name not in found and not any(
                    word in name for word in _SKIP_APP_WORDS
                ):
                    found[name] = str(path)
    return found


def installed_apps() -> dict[str, str]:
    global _DISCOVERED
    if _DISCOVERED is None:
        _DISCOVERED = _scan_start_menu(_start_menu_dirs())
    return {**APPS, **_DISCOVERED}


def refresh_apps() -> dict[str, str]:
    global _DISCOVERED
    _DISCOVERED = _scan_start_menu(_start_menu_dirs())
    return installed_apps()


CATEGORIES = {
    "Images": {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".svg"},
    "Documents": {
        ".pdf",
        ".doc",
        ".docx",
        ".txt",
        ".md",
        ".rtf",
        ".odt",
        ".xls",
        ".xlsx",
        ".ppt",
        ".pptx",
        ".csv",
    },
    "Audio": {".mp3", ".wav", ".flac", ".m4a", ".ogg"},
    "Video": {".mp4", ".mkv", ".mov", ".avi", ".webm"},
    "Archives": {".zip", ".rar", ".7z", ".tar", ".gz"},
    "Installers": {".exe", ".msi", ".dmg", ".pkg", ".deb", ".appimage"},
}



def _downloads_dir() -> Path:
    return Path.home() / "Downloads"


def resolve_app(name: str) -> str:
    cleaned = name.strip().lower()
    apps = installed_apps()
    if cleaned in apps:
        return cleaned
    match = process.extractOne(cleaned, list(apps), scorer=fuzz.WRatio, score_cutoff=85)
    if not match:
        raise SafetyError(
            f"I couldn't find an app called '{name}'. "
            "Try 'open' followed by the name shown in the Start Menu."
        )
    return match[0]


def _launch(name: str) -> None:
    executable = installed_apps().get(name)
    if executable is None:
        raise SafetyError(f"{name} is not installed or not on PATH.")
    try:
        if sys.platform.startswith("win"):
            os.startfile(executable)
        elif sys.platform == "darwin":
            path = shutil.which(executable)
            command = [path] if path else ["open", "-a", executable]
            subprocess.Popen(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        else:
            path = shutil.which(executable)
            if not path:
                raise SafetyError(f"{name} is not installed or not on PATH.")
            subprocess.Popen(
                [path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
    except OSError as exc:
        raise SafetyError(f"Could not open {name}: {exc}") from exc


def open_app(slots: dict[str, Any]) -> str:
    requested = str(slots.get("app", "")).strip()
    if not requested:
        raise SafetyError("Which app should I open?")
    name = resolve_app(requested)
    _launch(name)
    return f"Opened {name}."


def find_files(query: str, root: Path | None = None) -> list[Path]:
    query = query.strip()
    if len(query) < 3:
        raise SafetyError("File search needs at least 3 characters.")
    base = Path(root) if root else Path.home()
    if not base.is_dir():
        raise SafetyError("That search folder does not exist.")
    deadline = time.monotonic() + FIND_DEADLINE
    results: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(
        base, followlinks=False, onerror=lambda _error: None
    ):
        if time.monotonic() > deadline:
            break
        dirnames[:] = [
            name
            for name in dirnames
            if not name.startswith(".") and not (Path(dirpath) / name).is_symlink()
        ]
        for filename in filenames:
            if time.monotonic() > deadline:
                return results
            if query.lower() not in filename.lower():
                continue
            found = Path(dirpath) / filename
            if found.is_symlink():
                continue
            results.append(found)
            if len(results) >= MAX_RESULTS:
                return results
    return results


def find_file(slots: dict[str, Any]) -> str:
    query = str(slots.get("query", "")).strip()
    if not query:
        raise SafetyError("What file should I look for?")
    matches = find_files(query)
    if not matches:
        return f"No files found for '{query}'."
    lines = [f"Found {len(matches)} file(s):"]
    lines.extend(f"  {path}" for path in matches)
    return "\n".join(lines)


def _unique_path(path: Path) -> Path:
    candidate = path
    counter = 1
    while os.path.lexists(candidate):
        candidate = path.with_name(f"{path.stem} ({counter}){path.suffix}")
        counter += 1
    return candidate


def _category(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    for category, suffixes in CATEGORIES.items():
        if suffix in suffixes:
            return category
    return "Other"


def _eligible(path: Path, now: float) -> bool:
    if not path.is_file() or path.is_symlink():
        return False
    if path.name.startswith(".") or path.suffix.lower() in PARTIAL_SUFFIXES:
        return False
    try:
        return now - path.stat().st_mtime >= RECENT_SECONDS
    except OSError:
        return False


def _build_plan(folder: Path | None = None) -> list[dict[str, Any]]:
    downloads = Path(folder) if folder else _downloads_dir()
    if not downloads.is_dir():
        raise SafetyError("Could not find the Downloads folder.")
    now = time.time()
    plan = []
    for path in sorted(downloads.iterdir()):
        if not _eligible(path, now):
            continue
        category = _category(path.name)
        plan.append(
            {
                "src": path,
                "dst": _unique_path(downloads / category / path.name),
                "category": category,
            }
        )
    return plan


def describe_organize(slots: dict[str, Any] | None = None) -> str:
    plan = _build_plan()
    if not plan:
        return "Nothing to organize in Downloads."
    lines = [f"Organize {len(plan)} file(s)?"]
    for item in plan[:8]:
        lines.append(f"  {item['src'].name} -> {item['category']}/")
    if len(plan) > 8:
        lines.append(f"  ...and {len(plan) - 8} more")
    return "\n".join(lines)


def organize_apply(slots: dict[str, Any] | None = None) -> str:
    plan = _build_plan()
    if not plan:
        return "Nothing to organize in Downloads."
    journal = []
    skipped = 0
    for item in plan:
        source = item["src"]
        now = time.time()
        if not _eligible(source, now):
            skipped += 1
            continue
        try:
            destination_dir = source.parent / item["category"]
            destination_dir.mkdir(parents=True, exist_ok=True)
            destination = _unique_path(destination_dir / source.name)
            shutil.move(str(source), str(destination))
            journal.append({"from": str(source), "to": str(destination)})
        except OSError:
            skipped += 1
    if not journal:
        return "No files were moved."
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    try:
        JOURNAL_PATH.write_text(json.dumps(journal, indent=2), encoding="utf-8")
    except OSError as exc:
        return (
            f"Moved {len(journal)} file(s), but the undo journal could not be "
            f"saved: {exc}"
        )
    suffix = f" {skipped} file(s) skipped." if skipped else ""
    return f"Moved {len(journal)} file(s). Undo is available.{suffix}"


def _read_journal() -> list[dict[str, str]]:
    if not JOURNAL_PATH.exists():
        raise SafetyError("There is no organize run to undo.")
    try:
        data = json.loads(JOURNAL_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SafetyError("The undo journal is unreadable.") from exc
    if not isinstance(data, list):
        raise SafetyError("The undo journal is damaged.")
    entries = []
    for entry in data:
        if not isinstance(entry, dict):
            raise SafetyError("The undo journal is damaged.")
        source, destination = entry.get("from"), entry.get("to")
        if not isinstance(source, str) or not isinstance(destination, str):
            raise SafetyError("The undo journal is damaged.")
        entries.append({"from": source, "to": destination})
    return entries


def undo_pending() -> list[dict[str, str]]:
    pending = []
    for entry in _read_journal():
        source = Path(entry["from"])
        destination = Path(entry["to"])
        if not os.path.lexists(destination) or destination.is_symlink():
            continue
        if os.path.lexists(source):
            continue
        pending.append(entry)
    return pending


def undo_preview(slots: dict[str, Any] | None = None) -> str:
    pending = undo_pending()
    if not pending:
        return "No files can be restored from the last organize run."
    return f"Restore {len(pending)} file(s) from the last organize run?"


def undo_organize(slots: dict[str, Any] | None = None) -> str:
    journal = _read_journal()
    restored = 0
    skipped = 0
    for entry in reversed(journal):
        source = Path(entry["from"])
        destination = Path(entry["to"])
        if not os.path.lexists(destination) or destination.is_symlink():
            skipped += 1
            continue
        if os.path.lexists(source):
            skipped += 1
            continue
        try:
            source.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(destination), str(source))
            restored += 1
        except OSError:
            skipped += 1
    try:
        JOURNAL_PATH.unlink(missing_ok=True)
    except OSError:
        pass
    if not restored:
        return "No files were restored."
    suffix = f" {skipped} file(s) skipped." if skipped else ""
    return f"Restored {restored} file(s).{suffix}"


def _connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute(
        "CREATE TABLE IF NOT EXISTS todos (id INTEGER PRIMARY KEY, ts TEXT, "
        "text TEXT NOT NULL, done INTEGER NOT NULL DEFAULT 0, done_ts TEXT)"
    )
    return connection


def _ts() -> str:
    return datetime.now().isoformat(timespec="seconds")


def add_todo(slots: dict[str, Any]) -> str:
    item = str(slots.get("item", "")).strip()
    if not item:
        raise SafetyError("What should I add to your todo list?")
    if len(item) > 200:
        raise SafetyError("That todo is too long (max 200 characters).")
    connection = _connect()
    try:
        with connection:
            connection.execute(
                "INSERT INTO todos (ts, text) VALUES (?, ?)", (_ts(), item)
            )
    finally:
        connection.close()
    return f"Added todo: {item}"


def todos(include_done: bool = True) -> list[dict[str, Any]]:
    query = "SELECT id, ts, text, done, done_ts FROM todos "
    if not include_done:
        query += "WHERE done = 0 "
    query += "ORDER BY done, id"
    connection = _connect()
    try:
        rows = connection.execute(query).fetchall()
    finally:
        connection.close()
    return [dict(row) for row in rows]


def _find_todo(item: str) -> sqlite3.Row | None:
    connection = _connect()
    try:
        if item.isdigit():
            return connection.execute(
                "SELECT id, text FROM todos WHERE id = ?", (int(item),)
            ).fetchone()
        return connection.execute(
            "SELECT id, text FROM todos WHERE done = 0 AND text LIKE ? "
            "ORDER BY id LIMIT 1",
            (f"%{item}%",),
        ).fetchone()
    finally:
        connection.close()


def set_todo_done(todo_id: int, done: bool) -> None:
    connection = _connect()
    try:
        with connection:
            connection.execute(
                "UPDATE todos SET done = ?, done_ts = ? WHERE id = ?",
                (1 if done else 0, _ts() if done else None, todo_id),
            )
    finally:
        connection.close()


def delete_todo(todo_id: int) -> None:
    connection = _connect()
    try:
        with connection:
            connection.execute("DELETE FROM todos WHERE id = ?", (todo_id,))
    finally:
        connection.close()


def clear_done_todos() -> int:
    connection = _connect()
    try:
        with connection:
            cursor = connection.execute("DELETE FROM todos WHERE done = 1")
            return cursor.rowcount
    finally:
        connection.close()


def list_todos(slots: dict[str, Any] | None = None) -> str:
    rows = todos()
    if not rows:
        return "Your todo list is empty."
    lines = [f"{len(rows)} todo(s):"]
    for row in rows:
        mark = "x" if row["done"] else " "
        lines.append(f"  [{mark}] {row['id']}. {row['text']}")
    return "\n".join(lines)


def complete_todo(slots: dict[str, Any]) -> str:
    item = str(slots.get("item", "")).strip()
    if not item:
        raise SafetyError("Which todo should I complete?")
    row = _find_todo(item)
    if row is None:
        raise SafetyError(f"No open todo matched '{item}'.")
    set_todo_done(int(row["id"]), True)
    return f"Completed: {row['text']}"


def list_apps(slots: dict[str, Any] | None = None) -> str:
    names = sorted(installed_apps())
    return f"{len(names)} apps available to open:\n" + ", ".join(names)


def _timer_done(duration: str) -> None:
    MESSAGES.append(f"Timer finished: {duration}.")


def set_timer(slots: dict[str, Any]) -> str:
    value = slots.get("duration", slots.get("minutes", ""))
    unit = str(slots.get("unit", "minutes") or "minutes")
    seconds = parse_duration_seconds(value, unit)
    duration = f"{value} {unit}"
    _TIMERS[:] = [timer for timer in _TIMERS if timer.is_alive()]
    if len(_TIMERS) >= MAX_TIMERS:
        raise SafetyError("Timer limit reached (5). Wait for one to finish.")
    timer = threading.Timer(seconds, _timer_done, args=(duration,))
    timer.daemon = True
    timer.start()
    _TIMERS.append(timer)
    return f"Timer set for {duration}."


def drain_messages() -> list[str]:
    messages = list(MESSAGES)
    MESSAGES.clear()
    return messages


def system_info(slots: dict[str, Any] | None = None) -> str:
    import psutil

    memory = psutil.virtual_memory()
    disk = psutil.disk_usage(str(Path.home()))
    cpu = psutil.cpu_percent(interval=0.2)
    gigabyte = 1024**3
    lines = [
        f"CPU: {cpu:.0f}%",
        f"RAM: {memory.percent:.0f}% used "
        f"({memory.used / gigabyte:.1f} of {memory.total / gigabyte:.1f} GB)",
        f"Disk: {disk.percent:.0f}% used ({disk.free / gigabyte:.1f} GB free)",
    ]
    try:
        battery = psutil.sensors_battery()
    except OSError:
        battery = None
    if battery is None:
        lines.append("Battery: not available")
    else:
        state = " (plugged in)" if battery.power_plugged else ""
        lines.append(f"Battery: {battery.percent:.0f}%{state}")
    return "\n".join(lines)


def list_running(slots: dict[str, Any] | None = None) -> str:
    import psutil

    names = set()
    for process in psutil.process_iter(["name"]):
        try:
            name = process.info["name"]
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if name:
            names.add(name)
        if len(names) >= 50:
            break
    if not names:
        return "No running processes were visible."
    return "Running processes (read-only):\n" + "\n".join(sorted(names))


HELP_TEXT = """I can:
- Open any installed app: "open discord" or "open visual studio code"
- List available apps: "show apps"
- Show system info: "system info"
- List processes: "list running processes"
- Find files: "find file report"
- Organize Downloads (asks first): "organize downloads"
- Undo the last organize (asks first): "undo organize"
- Add a todo: "todo buy milk"
- Show todos: "show todos"
- Complete a todo: "complete todo buy milk"
- Set a timer: "timer for 5 minutes"

I never delete files, overwrite files, or run shell commands.
File-changing actions require a preview and confirmation."""


def help_action(slots: dict[str, Any] | None = None) -> str:
    return HELP_TEXT


ACTIONS = {
    "help": help_action,
    "system_info": system_info,
    "list_running": list_running,
    "list_todos": list_todos,
    "list_apps": list_apps,
    "find_file": find_file,
    "open_app": open_app,
    "add_todo": add_todo,
    "complete_todo": complete_todo,
    "set_timer": set_timer,
    "organize_downloads": organize_apply,
    "undo_organize": undo_organize,
}
PREVIEWS = {"organize_downloads": describe_organize}

if set(ACTIONS) != set(INTENT_TEMPLATES) or set(ACTIONS) != set(RISK):
    raise RuntimeError("ACTIONS, INTENT_TEMPLATES and RISK are out of sync.")
