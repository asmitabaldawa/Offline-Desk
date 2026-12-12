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
from safety import RISK, SafetyError, looks_secret, parse_amount, parse_minutes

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
                if name and name not in found:
                    found[name] = str(path)
    return found


def installed_apps() -> dict[str, str]:
    global _DISCOVERED
    if _DISCOVERED is None:
        _DISCOVERED = _scan_start_menu(_start_menu_dirs())
    return {**APPS, **_DISCOVERED}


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

EXPENSE_TRAINING = {
    "Food": [
        "coffee",
        "lunch",
        "pizza",
        "groceries",
        "restaurant dinner",
        "burger and fries",
        "breakfast",
        "tea and snack",
        "espresso",
        "bagel",
        "ramen",
        "burrito",
        "smoothie",
        "diner meal",
        "takeout food",
        "snack bar",
        "cafe latte",
        "grocery store",
        "pasta",
        "steak dinner",
        "sushi bar",
        "sandwich shop",
        "orange drink",
        "food delivery",
    ],
    "Transport": [
        "bus ticket",
        "train fare",
        "taxi ride",
        "gas",
        "fuel",
        "parking",
        "uber ride",
        "subway",
        "metro pass",
        "petrol station",
        "bike service",
        "car repair",
        "toll road",
        "airport shuttle",
        "bus pass",
        "rideshare",
        "diesel fuel",
        "ferry ticket",
        "tram",
        "commute",
    ],
    "Shopping": [
        "book",
        "shoes",
        "shirt",
        "headphones",
        "gift",
        "furniture",
        "electronics",
        "clothes",
        "jacket store",
        "laptop accessory",
        "desk light",
        "sneaker shop",
        "stationery",
        "watch",
        "handbag",
        "jeans",
        "home decor",
        "toy store",
        "phone case",
        "computer monitor",
    ],
    "Bills": [
        "rent",
        "electricity bill",
        "internet bill",
        "phone bill",
        "water bill",
        "insurance",
        "utility",
        "heating bill",
        "mobile bill",
        "rent payment",
        "home insurance",
        "water utility",
        "gas bill",
        "council tax",
        "loan payment",
        "credit card bill",
        "trash collection",
        "tv license",
    ],
    "Entertainment": [
        "movie ticket",
        "concert",
        "game",
        "netflix",
        "museum",
        "streaming subscription",
        "movie theater",
        "music event",
        "gaming",
        "music streaming",
        "zoo entry",
        "comedy club",
        "bowling alley",
        "festival ticket",
        "board game",
        "amusement park",
        "cinema ticket",
        "art show",
    ],
    "Health": [
        "medicine",
        "pharmacy",
        "doctor visit",
        "dentist",
        "gym membership",
        "vitamins",
        "pain relief",
        "eye exam",
        "yoga studio",
        "dental visit",
        "hospital bill",
        "clinic fee",
        "prescription",
        "physio session",
        "first aid",
        "optician",
        "wellness course",
        "health check",
    ],
    "Other": [
        "misc",
        "other",
        "unknown item",
        "something",
        "random item",
        "miscellaneous purchase",
        "small buy",
        "unsorted",
        "general item",
        "odd item",
        "unexpected expense",
        "various",
    ],
}

_expense_model = None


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
        "CREATE TABLE IF NOT EXISTS expenses ("
        "id INTEGER PRIMARY KEY, ts TEXT, amount REAL, item TEXT, category TEXT)"
    )
    connection.execute(
        "CREATE TABLE IF NOT EXISTS notes (id INTEGER PRIMARY KEY, ts TEXT, text TEXT)"
    )
    return connection


def expense_model():
    global _expense_model
    if _expense_model is None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline

        texts = []
        labels = []
        for category, samples in EXPENSE_TRAINING.items():
            for sample in samples:
                texts.append(sample)
                labels.append(category)
        pipeline = make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5)),
            LogisticRegression(max_iter=1000),
        )
        pipeline.fit(texts, labels)
        _expense_model = pipeline
    return _expense_model


def log_expense(slots: dict[str, Any]) -> str:
    amount = parse_amount(slots.get("amount", ""))
    item = str(slots.get("item", "")).strip()
    if not item:
        raise SafetyError("What did you spend it on?")
    if len(item) > 200:
        raise SafetyError("That expense description is too long.")
    category = str(expense_model().predict([item])[0])
    connection = _connect()
    try:
        with connection:
            connection.execute(
                "INSERT INTO expenses (ts, amount, item, category) VALUES (?, ?, ?, ?)",
                (datetime.now().isoformat(timespec="seconds"), amount, item, category),
            )
    finally:
        connection.close()
    return f"Logged {amount:.2f} for {item} ({category})."


def expense_summary() -> dict[str, Any]:
    month = datetime.now().strftime("%Y-%m")
    connection = _connect()
    try:
        rows = connection.execute(
            "SELECT category, ROUND(SUM(amount), 2) AS total FROM expenses "
            "WHERE substr(ts, 1, 7) = ? GROUP BY category ORDER BY total DESC",
            (month,),
        ).fetchall()
        total, count = connection.execute(
            "SELECT COALESCE(SUM(amount), 0), COUNT(*) FROM expenses "
            "WHERE substr(ts, 1, 7) = ?",
            (month,),
        ).fetchone()
    finally:
        connection.close()
    return {
        "month": month,
        "total": float(total),
        "count": int(count),
        "categories": [(row["category"], float(row["total"])) for row in rows],
    }


def show_expenses(slots: dict[str, Any] | None = None) -> str:
    summary = expense_summary()
    if not summary["count"]:
        return f"No expenses logged this month ({summary['month']})."
    lines = [
        f"Spent {summary['total']:.2f} this month across "
        f"{summary['count']} expense(s)."
    ]
    for category, total in summary["categories"]:
        lines.append(f"  {category}: {total:.2f}")
    return "\n".join(lines)


def add_note(slots: dict[str, Any]) -> str:
    note = str(slots.get("note", "")).strip()
    if not note:
        raise SafetyError("What should I remember?")
    if len(note) > 2_000:
        raise SafetyError("That note is too long (max 2,000 characters).")
    if looks_secret(note):
        raise SafetyError("That looks like a secret. I won't save passwords or card numbers.")
    connection = _connect()
    try:
        with connection:
            connection.execute(
                "INSERT INTO notes (ts, text) VALUES (?, ?)",
                (datetime.now().isoformat(timespec="seconds"), note),
            )
    finally:
        connection.close()
    return "Note saved."


def search_notes(slots: dict[str, Any]) -> str:
    query = str(slots.get("query", "")).strip()
    if not query:
        raise SafetyError("What should I search for?")
    connection = _connect()
    try:
        rows = connection.execute(
            "SELECT id, ts, text FROM notes ORDER BY id DESC"
        ).fetchall()
    finally:
        connection.close()
    if not rows:
        return "No notes saved yet."

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    matrix = vectorizer.fit_transform([row["text"] for row in rows])
    scores = cosine_similarity(vectorizer.transform([query]), matrix)[0]
    matches = [(float(score), row) for score, row in zip(scores, rows) if score >= 0.1]
    matches.sort(key=lambda pair: pair[0], reverse=True)
    if not matches:
        return f"No notes matched '{query}'."
    lines = [f"Found {len(matches)} note(s) for '{query}':"]
    for _score, row in matches[:5]:
        text = row["text"].replace("\n", " ")
        snippet = text if len(text) <= 200 else text[:197] + "..."
        lines.append(f"  {row['ts'][:10]}  {snippet}")
    if len(matches) > 5:
        lines.append("  ...showing the top 5")
    return "\n".join(lines)


def _timer_done(minutes: int) -> None:
    MESSAGES.append(f"Timer finished: {minutes} minute(s).")


def set_timer(slots: dict[str, Any]) -> str:
    minutes = parse_minutes(slots.get("minutes", ""))
    _TIMERS[:] = [timer for timer in _TIMERS if timer.is_alive()]
    if len(_TIMERS) >= MAX_TIMERS:
        raise SafetyError("Timer limit reached (5). Wait for one to finish.")
    timer = threading.Timer(minutes * 60, _timer_done, args=(minutes,))
    timer.daemon = True
    timer.start()
    _TIMERS.append(timer)
    return f"Timer set for {minutes} minute(s)."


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
    battery = psutil.sensors_battery()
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
- Show system info: "system info"
- List processes: "list running processes"
- Find files: "find file report"
- Organize Downloads (asks first): "organize downloads"
- Undo the last organize (asks first): "undo organize"
- Log expenses: "spent 12.50 on coffee"
- Show this month's total: "show expenses"
- Save and search notes: "note buy milk"
- Set a timer: "timer for 5 minutes"

I never delete files, overwrite files, or run shell commands.
File-changing actions require a preview and confirmation."""


def help_action(slots: dict[str, Any] | None = None) -> str:
    return HELP_TEXT


ACTIONS = {
    "help": help_action,
    "system_info": system_info,
    "list_running": list_running,
    "show_expenses": show_expenses,
    "search_notes": search_notes,
    "find_file": find_file,
    "open_app": open_app,
    "log_expense": log_expense,
    "add_note": add_note,
    "set_timer": set_timer,
    "organize_downloads": organize_apply,
    "undo_organize": undo_organize,
}
PREVIEWS = {"organize_downloads": describe_organize}

if set(ACTIONS) != set(INTENT_TEMPLATES) or set(ACTIONS) != set(RISK):
    raise RuntimeError("ACTIONS, INTENT_TEMPLATES and RISK are out of sync.")
