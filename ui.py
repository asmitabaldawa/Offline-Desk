from __future__ import annotations

import queue
import threading
from collections import deque
from typing import Any

import dearpygui.dearpygui as dpg

import actions
import nlu
from assistant import Response
from safety import SafetyError, read_audit

_ASSISTANT = None
_QUEUE: queue.Queue[Response] = queue.Queue()
_MODEL_QUEUE: queue.Queue[tuple[str, Any]] = queue.Queue()
_BUSY = False
_MODEL_BUSY = False
_CHAT: deque[str] = deque(maxlen=200)
_PAGES = ("chat", "apps", "todos", "model", "system", "activity")
_PAGE_TITLES = {
    "chat": "Assistant",
    "apps": "Apps",
    "todos": "Todo list",
    "model": "Intent CNN",
    "system": "System",
    "activity": "Activity",
}

MUTED = (150, 158, 170, 255)
ACCENT = (96, 176, 255, 255)
GOOD = (120, 210, 150, 255)


def _append(text: str) -> None:
    if not text:
        return
    _CHAT.append(text)
    dpg.set_value("chat_text", "\n\n".join(_CHAT))


def _drop_last_user_message() -> None:
    if _CHAT and _CHAT[-1].startswith("You: "):
        _CHAT.pop()
        dpg.set_value("chat_text", "\n\n".join(_CHAT))


def _status(text: str) -> None:
    dpg.set_value("status_text", text)


def _worker(kind: str, payload: str | None) -> None:
    try:
        if kind == "handle":
            response = _ASSISTANT.handle(payload or "")
        elif kind == "confirm":
            response = _ASSISTANT.confirm()
        elif kind == "cancel":
            response = _ASSISTANT.cancel()
        else:
            response = Response("Unknown background task.")
    except Exception as exc:
        response = Response(f"Something went wrong: {exc}")
    _QUEUE.put(response)


def _start(kind: str, payload: str | None = None) -> None:
    global _BUSY
    if _BUSY:
        return
    _BUSY = True
    threading.Thread(target=_worker, args=(kind, payload), daemon=True).start()


def _train_worker() -> None:
    try:
        metrics = nlu.train_and_save()
        _ASSISTANT.classifier = nlu.IntentModel.load()
        _MODEL_QUEUE.put(("ok", metrics))
    except Exception as exc:
        _MODEL_QUEUE.put(("error", str(exc)))


def _poll() -> None:
    global _BUSY, _MODEL_BUSY
    while True:
        try:
            response = _QUEUE.get_nowait()
        except queue.Empty:
            break
        _BUSY = False
        if response.intent == "list_apps":
            _drop_last_user_message()
            _nav(None, None, "apps")
            _refresh_apps()
        elif response.intent == "list_todos":
            _drop_last_user_message()
            _nav(None, None, "todos")
            _refresh_todos()
        else:
            _append("Assistant: " + response.text)
        if response.needs_confirm:
            dpg.set_value("confirm_text", response.preview_text)
            dpg.configure_item("confirm_window", show=True)
        _refresh_todos()
        _refresh_audit()

    while True:
        try:
            kind, payload = _MODEL_QUEUE.get_nowait()
        except queue.Empty:
            break
        _MODEL_BUSY = False
        dpg.configure_item("retrain_button", enabled=True)
        if kind == "ok":
            dpg.set_value(
                "train_status",
                f"Trained: accuracy {payload['accuracy']:.3f}, "
                f"validation {payload['val_accuracy']:.3f}.",
            )
            _refresh_model()
        else:
            dpg.set_value("train_status", f"Training failed: {payload}")

    for message in actions.drain_messages():
        _append("Timer: " + message)


def _submit() -> None:
    if _BUSY:
        return
    text = dpg.get_value("command_input").strip()
    if not text:
        return
    dpg.set_value("command_input", "")
    _append("You: " + text)
    _start("handle", text)


def _send(text: str) -> None:
    if _BUSY:
        return
    _append("You: " + text)
    _start("handle", text)


def _on_enter(sender, app_data) -> None:
    _submit()


def _on_send(sender, app_data) -> None:
    _submit()


def _quick(sender, app_data, user_data) -> None:
    _send(user_data)


def _nav(sender, app_data, user_data) -> None:
    for page in _PAGES:
        dpg.configure_item(f"page_{page}", show=page == user_data)
    _status(f"{_PAGE_TITLES[user_data]} · local CNN ready")


def _on_confirm(sender, app_data) -> None:
    dpg.configure_item("confirm_window", show=False)
    _start("confirm")


def _on_cancel(sender, app_data) -> None:
    dpg.configure_item("confirm_window", show=False)
    _start("cancel")


def _toggle_safe(sender, app_data) -> None:
    _ASSISTANT.safe_mode = bool(app_data)
    _status("Safe mode on · file-moving actions blocked" if app_data else "Safe mode off")


def _exit_app(sender=None, app_data=None) -> None:
    dpg.stop_dearpygui()


def _rescan_apps(sender=None, app_data=None) -> None:
    actions.refresh_apps()
    _refresh_apps()
    _status(f"Rescanned Start Menu · {len(actions.installed_apps())} apps found")


def _refresh_apps(sender=None, app_data=None) -> None:
    try:
        query = dpg.get_value("app_filter").strip().lower()
    except Exception:
        query = ""
    apps = actions.installed_apps()
    names = sorted(name for name in apps if query in name)
    dpg.set_value("apps_count", f"{len(names)} of {len(apps)} apps")
    dpg.delete_item("app_list", children_only=True)
    if not names:
        with dpg.group(parent="app_list"):
            dpg.add_text("No apps matched that filter.", color=MUTED)
        return
    for name in names:
        dpg.add_button(
            label=name.title(),
            width=-1,
            parent="app_list",
            callback=_open_app,
            user_data=name,
        )


def _open_app(sender, app_data, user_data) -> None:
    try:
        message = actions.open_app({"app": user_data})
    except SafetyError as exc:
        message = str(exc)
    except Exception as exc:
        message = f"Could not open {user_data}: {exc}"
    _append("Assistant: " + message)
    _refresh_audit()


def _refresh_todos() -> None:
    rows = actions.todos()
    open_count = sum(1 for row in rows if not row["done"])
    dpg.set_value(
        "todo_summary",
        f"{open_count} open · {len(rows) - open_count} completed",
    )
    dpg.delete_item("todo_list", children_only=True)
    if not rows:
        with dpg.group(parent="todo_list"):
            dpg.add_text("Nothing here yet. Add your first todo above.", color=MUTED)
        return
    for row in rows:
        with dpg.group(horizontal=True, parent="todo_list"):
            dpg.add_checkbox(
                default_value=bool(row["done"]),
                callback=_toggle_todo,
                user_data=row["id"],
            )
            dpg.add_text(
                row["text"],
                color=MUTED if row["done"] else (235, 238, 242, 255),
                wrap=620,
            )
            dpg.add_button(
                label="Delete",
                small=True,
                callback=_delete_todo,
                user_data=row["id"],
            )


def _add_todo(sender=None, app_data=None) -> None:
    text = dpg.get_value("todo_input").strip()
    if not text:
        return
    try:
        actions.add_todo({"item": text})
    except SafetyError as exc:
        _append("Assistant: " + str(exc))
    else:
        dpg.set_value("todo_input", "")
        _append("Assistant: Added todo: " + text)
    _refresh_todos()


def _toggle_todo(sender, app_data, user_data) -> None:
    actions.set_todo_done(int(user_data), bool(app_data))
    _refresh_todos()


def _delete_todo(sender, app_data, user_data) -> None:
    actions.delete_todo(int(user_data))
    _refresh_todos()


def _clear_done(sender=None, app_data=None) -> None:
    removed = actions.clear_done_todos()
    _append(f"Assistant: Removed {removed} completed todo(s).")
    _refresh_todos()


def _refresh_model() -> None:
    labels = list(getattr(_ASSISTANT.classifier, "labels", []))
    metrics = nlu.load_metrics()
    if metrics:
        metrics_text = (
            f"Last training · accuracy {metrics.get('accuracy', 0):.3f} · "
            f"validation {metrics.get('val_accuracy', 0):.3f} · "
            f"loss {metrics.get('val_loss', 0):.4f}"
        )
    else:
        metrics_text = "Last training metrics not recorded. Retrain to create them."
    dpg.set_value("model_status", f"Loaded · {len(labels)} intent classes")
    dpg.set_value("model_metrics", metrics_text)
    dpg.set_value("model_classes", " · ".join(labels))
    dpg.set_value("sidebar_model", f"{len(labels)} classes · CNN")
    dpg.set_value("model_badge", "CNN ready")
    _status(f"Model ready · {len(labels)} intents · {len(actions.installed_apps())} apps")


def _probe_model(sender=None, app_data=None) -> None:
    text = dpg.get_value("probe_input").strip()
    if not text:
        return
    try:
        results = _ASSISTANT.classifier.top_predictions(text, 3)
    except Exception as exc:
        dpg.set_value("probe_note", f"Prediction failed: {exc}")
        return
    dpg.set_value("probe_note", f"Top 3 classes for: {text}")
    dpg.delete_item("probe_results", children_only=True)
    for label, probability in results:
        with dpg.group(parent="probe_results"):
            dpg.add_progress_bar(
                default_value=probability,
                width=-1,
                overlay=f"{label}  {probability:.1%}",
            )


def _retrain(sender=None, app_data=None) -> None:
    global _MODEL_BUSY
    if _MODEL_BUSY:
        return
    _MODEL_BUSY = True
    dpg.configure_item("retrain_button", enabled=False)
    dpg.set_value("train_status", "Training on 2,400 generated commands...")
    threading.Thread(target=_train_worker, daemon=True).start()


def _refresh_system(sender=None, app_data=None) -> None:
    try:
        text = actions.system_info({})
    except Exception as exc:
        text = f"System info unavailable: {exc}"
    dpg.set_value("system_text", text)


def _refresh_processes(sender=None, app_data=None) -> None:
    try:
        text = actions.list_running({})
    except Exception as exc:
        text = f"Process list unavailable: {exc}"
    dpg.set_value("process_text", text)


def _refresh_audit(sender=None, app_data=None) -> None:
    entries = read_audit(20)
    dpg.set_value("audit_text", "\n".join(entries) if entries else "No activity yet.")


def _sidebar(parent: str) -> None:
    with dpg.child_window(width=190, height=-36, border=False, parent=parent):
        dpg.add_text("WORKSPACE", color=MUTED)
        for label, page in (
            ("Assistant", "chat"),
            ("Apps", "apps"),
            ("Todo list", "todos"),
            ("Intent CNN", "model"),
            ("System", "system"),
            ("Activity", "activity"),
        ):
            dpg.add_button(
                label=label,
                width=-1,
                callback=_nav,
                user_data=page,
            )
        dpg.add_spacer(height=18)
        dpg.add_text("MODEL", color=MUTED)
        dpg.add_text("", tag="sidebar_model", color=ACCENT)
        dpg.add_text("character-level", color=MUTED)
        dpg.add_text("convolutional net", color=MUTED)


def _chat_page(parent: str) -> None:
    with dpg.group(tag="page_chat", parent=parent):
        dpg.add_text("LOCAL ASSISTANT", color=ACCENT)
        dpg.add_text(
            "Type a command. A local CNN classifies the intent; nothing leaves this PC.",
            color=MUTED,
            wrap=760,
        )
        dpg.add_spacer(height=6)
        dpg.add_input_text(
            tag="chat_text",
            multiline=True,
            readonly=True,
            width=-1,
            height=-150,
        )
        with dpg.group(horizontal=True):
            dpg.add_input_text(
                tag="command_input",
                hint='Try "open chrome", "todo buy milk", or "show todos"',
                width=-92,
                on_enter=True,
                callback=_on_enter,
            )
            dpg.add_button(label="Send", callback=_on_send)
        with dpg.group(horizontal=True):
            for label, command in (
                ("Help", "help"),
                ("Apps", "show apps"),
                ("Todos", "show todos"),
                ("System", "system info"),
                ("Organize", "organize downloads"),
                ("Undo", "undo organize"),
            ):
                dpg.add_button(label=label, callback=_quick, user_data=command)


def _apps_page(parent: str) -> None:
    with dpg.group(tag="page_apps", show=False, parent=parent):
        dpg.add_text("INSTALLED APPS", color=ACCENT)
        dpg.add_text(
            "Scanned from the Windows Start Menu. Click any app to launch it.",
            color=MUTED,
        )
        with dpg.group(horizontal=True):
            dpg.add_input_text(
                tag="app_filter",
                hint="Filter by name...",
                width=-180,
                callback=_refresh_apps,
            )
            dpg.add_button(label="Rescan", callback=_rescan_apps)
            dpg.add_text("", tag="apps_count", color=MUTED)
        dpg.add_spacer(height=4)
        with dpg.child_window(height=-1, border=False):
            with dpg.group(tag="app_list"):
                pass


def _todos_page(parent: str) -> None:
    with dpg.group(tag="page_todos", show=False, parent=parent):
        dpg.add_text("TODO LIST", color=ACCENT)
        dpg.add_text("A local task list. The assistant can add and complete items.", color=MUTED)
        dpg.add_spacer(height=6)
        with dpg.group(horizontal=True):
            dpg.add_input_text(
                tag="todo_input",
                hint="What needs doing?",
                width=-92,
                on_enter=True,
                callback=_add_todo,
            )
            dpg.add_button(label="Add", callback=_add_todo)
        with dpg.group(horizontal=True):
            dpg.add_text("", tag="todo_summary", color=MUTED)
            dpg.add_button(label="Clear completed", small=True, callback=_clear_done)
        dpg.add_spacer(height=4)
        with dpg.child_window(height=-1, border=False):
            with dpg.group(tag="todo_list"):
                pass


def _model_page(parent: str) -> None:
    with dpg.group(tag="page_model", show=False, parent=parent):
        dpg.add_text("INTENT CNN", color=ACCENT)
        dpg.add_text(
            "Character-level 1-D CNN trained locally on generated command templates.",
            color=MUTED,
            wrap=760,
        )
        dpg.add_spacer(height=6)
        dpg.add_text("", tag="model_status", color=GOOD)
        dpg.add_text("Embedding 24 · Conv1D 96 × 2 · Dense 96 · Softmax", color=MUTED)
        dpg.add_text("", tag="model_metrics")
        dpg.add_text("", tag="model_classes", color=MUTED, wrap=760)
        dpg.add_separator()
        dpg.add_text("TRY THE MODEL", color=ACCENT)
        with dpg.group(horizontal=True):
            dpg.add_input_text(
                tag="probe_input",
                hint="Type a command to see the CNN's top 3 predictions",
                width=-92,
                on_enter=True,
                callback=_probe_model,
            )
            dpg.add_button(label="Classify", callback=_probe_model)
        dpg.add_text("", tag="probe_note", color=MUTED)
        with dpg.group(tag="probe_results"):
            pass
        dpg.add_separator()
        with dpg.group(horizontal=True):
            dpg.add_button(
                label="Retrain model",
                tag="retrain_button",
                callback=_retrain,
            )
            dpg.add_text("", tag="train_status", color=MUTED)


def _system_page(parent: str) -> None:
    with dpg.group(tag="page_system", show=False, parent=parent):
        dpg.add_text("SYSTEM", color=ACCENT)
        with dpg.group(horizontal=True):
            dpg.add_button(label="Refresh system", callback=_refresh_system)
            dpg.add_button(label="List processes", callback=_refresh_processes)
        dpg.add_input_text(
            tag="system_text",
            multiline=True,
            readonly=True,
            width=-1,
            height=150,
        )
        dpg.add_input_text(
            tag="process_text",
            multiline=True,
            readonly=True,
            width=-1,
            height=-1,
        )


def _activity_page(parent: str) -> None:
    with dpg.group(tag="page_activity", show=False, parent=parent):
        dpg.add_text("ACTIVITY", color=ACCENT)
        dpg.add_text("Every action is written to a local audit log.", color=MUTED)
        dpg.add_button(label="Refresh", callback=_refresh_audit)
        dpg.add_input_text(
            tag="audit_text",
            multiline=True,
            readonly=True,
            width=-1,
            height=-1,
        )


def _build_theme() -> None:
    with dpg.theme() as theme:
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvThemeCol_Button, (48, 86, 132))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (64, 112, 168))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (38, 70, 110))
            dpg.add_theme_color(dpg.mvThemeCol_CheckMark, ACCENT)
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 6)
            dpg.add_theme_style(dpg.mvStyleVar_WindowRounding, 8)
            dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 8, 5)
    dpg.bind_theme(theme)


def _build_ui() -> None:
    with dpg.window(tag="main_window", label="Offline Assistant", no_title_bar=True):
        with dpg.group(horizontal=True):
            dpg.add_text("OFFLINE ASSISTANT", color=ACCENT)
            dpg.add_spacer(width=14)
            dpg.add_text("CNN ready", tag="model_badge", color=GOOD)
            dpg.add_spacer(width=24)
            dpg.add_checkbox(
                label="Safe mode",
                default_value=False,
                callback=_toggle_safe,
            )
            dpg.add_spacer(width=24)
            dpg.add_button(label="Exit", callback=_exit_app)
        dpg.add_separator()
        with dpg.group(horizontal=True, tag="body"):
            _sidebar("body")
            with dpg.child_window(tag="content", width=-1, height=-36, border=False):
                _chat_page("content")
                _apps_page("content")
                _todos_page("content")
                _model_page("content")
                _system_page("content")
                _activity_page("content")
        dpg.add_separator()
        dpg.add_text("Starting...", tag="status_text", color=MUTED)

    with dpg.window(
        label="Confirm action",
        tag="confirm_window",
        show=False,
        modal=True,
        no_close=True,
        width=560,
        height=250,
        pos=[260, 180],
    ):
        dpg.add_text("Review this action:")
        dpg.add_input_text(
            tag="confirm_text",
            multiline=True,
            readonly=True,
            width=-1,
            height=140,
        )
        with dpg.group(horizontal=True):
            dpg.add_button(label="Confirm", callback=_on_confirm)
            dpg.add_button(label="Cancel", callback=_on_cancel)


def run(assistant) -> None:
    global _ASSISTANT
    _ASSISTANT = assistant
    dpg.create_context()
    _build_theme()
    _build_ui()
    dpg.create_viewport(title="Offline Assistant", width=1100, height=780)
    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("main_window", True)
    _refresh_apps()
    _refresh_todos()
    _refresh_model()
    _refresh_system()
    _refresh_audit()
    _append(
        "Assistant: Ready. I can open any installed app, manage todos, and run "
        "reviewed system actions. Type 'help' for commands."
    )
    while dpg.is_dearpygui_running():
        _poll()
        dpg.render_dearpygui_frame()
    dpg.destroy_context()
