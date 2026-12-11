"""Dear PyGui front end. Background work talks back through a queue."""
from __future__ import annotations

import queue
import threading
from collections import deque

import dearpygui.dearpygui as dpg

import actions
from assistant import Response
from safety import SafetyError, read_audit

_ASSISTANT = None
_QUEUE: queue.Queue[Response] = queue.Queue()
_BUSY = False
_CHAT: deque[str] = deque(maxlen=200)


def _append(text: str) -> None:
    if not text:
        return
    _CHAT.append(text)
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
        _append("Assistant: " + response.text)
        if response.needs_confirm:
            dpg.set_value("confirm_text", response.preview_text)
            dpg.configure_item("confirm_window", show=True)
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


def _on_confirm(sender, app_data) -> None:
    dpg.configure_item("confirm_window", show=False)
    _start("confirm")


def _on_cancel(sender, app_data) -> None:
    dpg.configure_item("confirm_window", show=False)
    _start("cancel")


def _toggle_safe(sender, app_data) -> None:
    _ASSISTANT.safe_mode = bool(app_data)


def _preview_organize(sender=None, app_data=None) -> None:
    try:
        text = actions.describe_organize({})
    except SafetyError as exc:
        text = str(exc)
    dpg.set_value("files_text", text)


def _organize_flow(sender, app_data) -> None:
    _send("organize downloads")


def _undo_flow(sender, app_data) -> None:
    _send("undo organize")


def _refresh_expenses(sender=None, app_data=None) -> None:
    summary = actions.expense_summary()
    dpg.set_value(
        "expense_total",
        f"{summary['month']}: {summary['total']:.2f} across "
        f"{summary['count']} expense(s).",
    )
    dpg.delete_item("expense_plot", children_only=True)
    x_axis = dpg.add_plot_axis(dpg.mvXAxis, label="Category", parent="expense_plot")
    y_axis = dpg.add_plot_axis(dpg.mvYAxis, label="Amount", parent="expense_plot")
    dpg.add_plot_legend(parent="expense_plot")
    for index, (category, total) in enumerate(summary["categories"]):
        dpg.add_bar_series(
            [float(index)],
            [total],
            label=f"{category} ({total:.2f})",
            parent=y_axis,
        )
    if summary["categories"]:
        dpg.set_axis_ticks(
            x_axis,
            tuple(
                (category, float(index))
                for index, (category, _total) in enumerate(summary["categories"])
            ),
        )
        dpg.fit_axis_data(y_axis)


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
    dpg.set_value("audit_text", "\n".join(entries) if entries else "No audit entries yet.")


def _build_ui() -> None:
    with dpg.window(tag="main_window", label="Offline Assistant"):
        dpg.add_checkbox(
            label="Safe mode (block file-moving actions)",
            default_value=False,
            callback=_toggle_safe,
        )
        with dpg.tab_bar():
            with dpg.tab(label="Assistant"):
                dpg.add_input_text(
                    tag="chat_text",
                    multiline=True,
                    readonly=True,
                    width=-1,
                    height=410,
                )
                with dpg.group(horizontal=True):
                    dpg.add_input_text(
                        tag="command_input",
                        hint="Type a command, e.g. open discord",
                        width=760,
                        on_enter=True,
                        callback=_on_enter,
                    )
                    dpg.add_button(label="Send", callback=_on_send)
                with dpg.group(horizontal=True):
                    for label, command in (
                        ("Help", "help"),
                        ("System", "system info"),
                        ("Processes", "list running processes"),
                        ("Expenses", "show expenses"),
                        ("Organize", "organize downloads"),
                        ("Undo", "undo organize"),
                    ):
                        dpg.add_button(
                            label=label, callback=_quick, user_data=command
                        )

            with dpg.tab(label="Files"):
                with dpg.group(horizontal=True):
                    dpg.add_button(
                        label="Preview organize", callback=_preview_organize
                    )
                    dpg.add_button(
                        label="Organize downloads...", callback=_organize_flow
                    )
                    dpg.add_button(
                        label="Undo last organize...", callback=_undo_flow
                    )
                dpg.add_input_text(
                    tag="files_text",
                    multiline=True,
                    readonly=True,
                    width=-1,
                    height=360,
                )

            with dpg.tab(label="Expenses"):
                dpg.add_button(label="Refresh", callback=_refresh_expenses)
                dpg.add_text("No expenses loaded.", tag="expense_total")
                dpg.add_plot(
                    label="Expenses by category",
                    height=330,
                    width=-1,
                    tag="expense_plot",
                )

            with dpg.tab(label="System"):
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Refresh system", callback=_refresh_system)
                    dpg.add_button(label="List processes", callback=_refresh_processes)
                dpg.add_input_text(
                    tag="system_text",
                    multiline=True,
                    readonly=True,
                    width=-1,
                    height=145,
                )
                dpg.add_input_text(
                    tag="process_text",
                    multiline=True,
                    readonly=True,
                    width=-1,
                    height=240,
                )

            with dpg.tab(label="Audit"):
                dpg.add_button(label="Refresh", callback=_refresh_audit)
                dpg.add_input_text(
                    tag="audit_text",
                    multiline=True,
                    readonly=True,
                    width=-1,
                    height=430,
                )

    with dpg.window(
        label="Confirm action",
        tag="confirm_window",
        show=False,
        modal=True,
        no_close=True,
        width=560,
        height=250,
        pos=[210, 160],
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
    _build_ui()
    dpg.create_viewport(title="Offline Assistant", width=1000, height=760)
    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("main_window", True)
    _refresh_expenses()
    _refresh_audit()
    while dpg.is_dearpygui_running():
        _poll()
        dpg.render_dearpygui_frame()
    dpg.destroy_context()
