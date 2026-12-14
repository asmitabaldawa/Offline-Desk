from __future__ import annotations

import queue
import os
import sys
import threading
from collections import deque
from pathlib import Path

import dearpygui.dearpygui as dpg

import actions
from assistant import Response
from safety import SafetyError, read_audit

_ASSISTANT = None
_QUEUE: queue.Queue[Response] = queue.Queue()
_BUSY = False
_CHAT: deque[str] = deque(maxlen=200)
_PAGES = ("chat", "apps", "todos", "system", "activity")
_TITLE = "OfflineDesk"
# native decorations for wayland fix
_CUSTOM_TITLEBAR = os.environ.get("XDG_SESSION_TYPE", "").lower() != "wayland"
_DRAG: tuple[str, float, float, float, float] | None = None
_MAXIMIZED = False
_RESTORE: tuple[float, float, int, int] | None = None

BG = (40, 40, 40, 255)
BG1 = (60, 56, 54, 255)
BG2 = (80, 73, 69, 255)
BG3 = (102, 92, 84, 255)
FG = (235, 219, 178, 255)
MUTED = (168, 153, 132, 255)
ACCENT = (142, 192, 124, 255)
_FONT = None
_TITLE_FONT = None
_CHECKBOX_THEME = None


def _append(text: str) -> None:
    if not text:
        return
    _CHAT.append(text)
    dpg.set_value("chat_text", "\n\n".join(_CHAT))


def _drop_last_user_message() -> None:
    if _CHAT and _CHAT[-1].startswith("You: "):
        _CHAT.pop()
        dpg.set_value("chat_text", "\n\n".join(_CHAT))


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


def _poll() -> None:
    global _BUSY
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
        elif response.intent == "exit":
            _append("Assistant: " + response.text)
            dpg.stop_dearpygui()
        else:
            _append("Assistant: " + response.text)
        if response.needs_confirm:
            dpg.set_value("confirm_text", response.preview_text)
            dpg.configure_item("confirm_window", show=True)
        _refresh_todos()
        _refresh_audit()

    for message in actions.drain_messages():
        dpg.set_value("timer_notification_text", message)
        dpg.configure_item("timer_notification", show=True)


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


def _nav(sender, app_data, user_data) -> None:
    for page in _PAGES:
        dpg.configure_item(f"page_{page}", show=page == user_data)


def _on_confirm(sender, app_data) -> None:
    dpg.configure_item("confirm_window", show=False)
    _start("confirm")


def _on_cancel(sender, app_data) -> None:
    dpg.configure_item("confirm_window", show=False)
    _start("cancel")


def _toggle_safe(sender, app_data) -> None:
    _ASSISTANT.safe_mode = bool(app_data)


def _exit_app(sender=None, app_data=None) -> None:
    dpg.stop_dearpygui()


def _dismiss_timer(sender=None, app_data=None) -> None:
    dpg.configure_item("timer_notification", show=False)


def _rescan_apps(sender=None, app_data=None) -> None:
    actions.refresh_apps()
    _refresh_apps()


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


def _hit(tag: str, x: float, y: float) -> bool:
    state = dpg.get_item_state(tag)
    if "rect_min" in state:
        x0, y0 = state["rect_min"]
        x1, y1 = state["rect_max"]
    else:
        x0, y0 = dpg.get_item_pos(tag)
        width, height = state["rect_size"]
        x1, y1 = x0 + width, y0 + height
    return x0 <= x <= x1 and y0 <= y <= y1


def _drag_tick() -> None:
    global _DRAG
    if not dpg.is_mouse_button_down(dpg.mvMouseButton_Left):
        _DRAG = None
        return
    x, y = dpg.get_mouse_pos(local=False)
    vx, vy = dpg.get_viewport_pos()
    if _DRAG is None:
        if _MAXIMIZED:
            return
        if _hit("titlebar", x, y) and not any(
            _hit(tag, x, y) for tag in ("win_min", "win_max", "win_close")
        ):
            _DRAG = ("move", vx + x, vy + y, vx, vy)
        elif (
            x > dpg.get_viewport_client_width() - 16
            and y > dpg.get_viewport_client_height() - 16
        ):
            _DRAG = (
                "size", vx + x, vy + y,
                dpg.get_viewport_width(), dpg.get_viewport_height(),
            )
        return
    gx, gy = vx + x, vy + y
    if abs(gx) > 1_000_000 or abs(gy) > 1_000_000:
        return  # invalid sample after the window lost focus
    kind, mx, my, first, second = _DRAG
    if kind == "move":
        dpg.set_viewport_pos([first + gx - mx, second + gy - my])
        return
    dpg.set_viewport_width(max(480, int(first + gx - mx)))
    dpg.set_viewport_height(max(320, int(second + gy - my)))


def _win_minimize(sender=None, app_data=None) -> None:
    dpg.minimize_viewport()

def _win_toggle_maximize(sender=None, app_data=None) -> None:
    global _MAXIMIZED, _RESTORE
    if _MAXIMIZED and _RESTORE is not None:
        _MAXIMIZED = False
        x, y, width, height = _RESTORE
        dpg.set_viewport_pos([x, y])
        dpg.set_viewport_width(width)
        dpg.set_viewport_height(height)
        return
    x, y = dpg.get_viewport_pos()
    _RESTORE = (x, y, dpg.get_viewport_width(), dpg.get_viewport_height())
    _MAXIMIZED = True
    dpg.maximize_viewport()


def _taskbar_entry() -> None:
    if not sys.platform.startswith("win"):
        return
    import ctypes

    user32 = ctypes.windll.user32
    user32.GetWindowThreadProcessId.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)
    ]
    user32.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
    user32.GetWindowLongW.argtypes = [ctypes.c_void_p, ctypes.c_int]
    user32.GetWindowLongW.restype = ctypes.c_long
    user32.SetWindowLongW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_long]
    user32.SetWindowPos.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint,
    ]

    pid = os.getpid()
    windows = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def visit(hwnd, _lparam):
        owner = ctypes.c_ulong()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        title = ctypes.create_unicode_buffer(64)
        user32.GetWindowTextW(hwnd, title, len(title))
        if owner.value == pid and title.value == _TITLE:
            windows.append(hwnd)
        return True

    user32.EnumWindows(visit, 0)
    for hwnd in windows:
        exstyle = user32.GetWindowLongW(hwnd, -20)
        user32.SetWindowLongW(hwnd, -20, exstyle | 0x00040000)
        user32.SetWindowPos(
            hwnd, 0, 0, 0, 0, 0, 0x0020 | 0x0002 | 0x0001 | 0x0004
        )


def _titlebar() -> None:
    with dpg.child_window(
        tag="titlebar", width=-1, height=44, border=False, no_scrollbar=True
    ):
        with dpg.table(width=-1, header_row=False):
            dpg.add_table_column(width_stretch=True)
            dpg.add_table_column(width_fixed=True, init_width_or_weight=140)
            with dpg.table_row():
                dpg.add_text(_TITLE, tag="brand_text", color=ACCENT)
                if _TITLE_FONT:
                    dpg.bind_item_font("brand_text", _TITLE_FONT)
                with dpg.group(horizontal=True):
                    dpg.add_button(
                        label="−", tag="win_min", width=36, small=True,
                        callback=_win_minimize,
                    )
                    dpg.add_button(
                        label="□", tag="win_max", width=36, small=True,
                        callback=_win_toggle_maximize,
                    )
                    dpg.add_button(
                        label="×", tag="win_close", width=36, small=True,
                        callback=_exit_app,
                    )


def _ribbon() -> None:
    dpg.add_checkbox(
        label="Safe mode",
        tag="safe_mode_toggle",
        default_value=True,
        callback=_toggle_safe,
    )
    dpg.bind_item_theme("safe_mode_toggle", _CHECKBOX_THEME)
    for label, page in (
        ("Home", "chat"),
        ("Apps", "apps"),
        ("Todo", "todos"),
        ("System", "system"),
        ("Activity", "activity"),
    ):
        dpg.add_button(label=label, callback=_nav, user_data=page)
    dpg.add_button(label="Exit", callback=_exit_app)


def _chat_page(parent: str) -> None:
    with dpg.group(tag="page_chat", parent=parent):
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
    global _CHECKBOX_THEME
    with dpg.theme() as theme:
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvThemeCol_WindowBg, BG)
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg, BG)
            dpg.add_theme_color(dpg.mvThemeCol_Text, FG)
            dpg.add_theme_color(dpg.mvThemeCol_TextDisabled, MUTED)
            dpg.add_theme_color(dpg.mvThemeCol_Border, BG3)
            dpg.add_theme_color(dpg.mvThemeCol_FrameBg, BG1)
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgHovered, BG2)
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgActive, BG3)
            dpg.add_theme_color(dpg.mvThemeCol_Button, BG2)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, BG3)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, BG1)
            dpg.add_theme_color(dpg.mvThemeCol_CheckMark, ACCENT)
            dpg.add_theme_color(dpg.mvThemeCol_Separator, BG2)
            dpg.add_theme_color(dpg.mvThemeCol_PopupBg, BG1)
            dpg.add_theme_color(dpg.mvThemeCol_Header, BG2)
            dpg.add_theme_color(dpg.mvThemeCol_HeaderHovered, BG3)
            dpg.add_theme_color(dpg.mvThemeCol_HeaderActive, BG3)
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 7)
            dpg.add_theme_style(dpg.mvStyleVar_WindowRounding, 10)
            dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 10, 7)
            dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 10, 8)
            dpg.add_theme_style(dpg.mvStyleVar_FrameBorderSize, 1)
    dpg.bind_theme(theme)
    with dpg.theme() as _CHECKBOX_THEME:
        with dpg.theme_component(dpg.mvCheckbox):
            dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 2, 1)


def _build_fonts() -> None:
    global _FONT, _TITLE_FONT
    paths = (
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "segoeui.ttf",
        Path("/System/Library/Fonts/SFNS.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    )
    font_path = next((path for path in paths if path.is_file()), None)
    if font_path is None:
        return
    with dpg.font_registry() as registry:
        _FONT = dpg.add_font(str(font_path), 17, parent=registry)
        _TITLE_FONT = dpg.add_font(str(font_path), 25, parent=registry)
    dpg.bind_font(_FONT)


def _build_ui() -> None:
    with dpg.window(tag="main_window", label=_TITLE, no_title_bar=True):
        if _CUSTOM_TITLEBAR:
            _titlebar()
        else:
            dpg.add_text(_TITLE, tag="brand_text", color=ACCENT)
            if _TITLE_FONT:
                dpg.bind_item_font("brand_text", _TITLE_FONT)
        with dpg.group(horizontal=True):
            _ribbon()
        dpg.add_separator()
        with dpg.child_window(tag="content", width=-1, height=-1, border=False):
            _chat_page("content")
            _apps_page("content")
            _todos_page("content")
            _system_page("content")
            _activity_page("content")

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

    with dpg.window(
        label="Timer complete",
        tag="timer_notification",
        show=False,
        modal=True,
        no_close=True,
        width=360,
        height=140,
        pos=[370, 260],
    ):
        dpg.add_text("", tag="timer_notification_text", wrap=320)
        dpg.add_button(label="Dismiss", callback=_dismiss_timer)


def run(assistant) -> None:
    global _ASSISTANT, _BUSY
    _ASSISTANT = assistant
    _BUSY = False
    _CHAT.clear()
    dpg.create_context()
    _build_fonts()
    _build_theme()
    _build_ui()
    dpg.create_viewport(
        title=_TITLE, width=1100, height=780, decorated=not _CUSTOM_TITLEBAR
    )
    dpg.setup_dearpygui()
    dpg.show_viewport()
    if _CUSTOM_TITLEBAR:
        _taskbar_entry()
    dpg.set_primary_window("main_window", True)
    _refresh_apps()
    _refresh_todos()
    _refresh_system()
    _refresh_audit()
    assistant.safe_mode = True
    _send("help")
    while dpg.is_dearpygui_running():
        _poll()
        dpg.render_dearpygui_frame()
        if _CUSTOM_TITLEBAR and dpg.is_dearpygui_running():
            _drag_tick()
    dpg.destroy_context()
