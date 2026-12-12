from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import actions
from nlu import IntentModel, extract_slots
from safety import MIN_CONFIDENCE, NEEDS_CONFIRM, RISK, SafetyError, audit, sanitize


@dataclass
class Response:
    text: str
    needs_confirm: bool = False
    preview_text: str = ""
    pending: tuple[str, dict[str, Any]] | None = None
    intent: str = ""


class Assistant:
    def __init__(self, classifier=None, safe_mode: bool = True):
        self.classifier = classifier or IntentModel.load()
        self.safe_mode = safe_mode
        self.pending: tuple[str, dict[str, Any]] | None = None

    def handle(self, text: str) -> Response:
        try:
            clean = sanitize(text)
        except SafetyError as exc:
            audit("unknown", {}, "refused", str(exc))
            return Response(str(exc))

        if clean.casefold() in {"exit", "bye", "goodbye"}:
            return Response("Goodbye.", intent="exit")

        if self.pending is not None:
            message = "Confirm or cancel the pending action first."
            audit("unknown", {}, "refused", message)
            return Response(message)

        try:
            intent, confidence = self.classifier.predict(clean)
        except Exception:
            message = "I couldn't understand that. Try 'help'."
            audit("unknown", {}, "error", "classifier failure")
            return Response(message)

        if intent not in actions.ACTIONS:
            message = "I don't have an action for that. Try 'help'."
            audit(intent, {}, "refused", "unknown intent")
            return Response(message)

        risk = RISK.get(intent, "medium")
        threshold = MIN_CONFIDENCE.get(risk, 0.8)
        if confidence < threshold:
            message = (
                "I'm not confident enough to run that. Try rephrasing, or type 'help'."
            )
            audit(intent, {}, "refused", f"confidence {confidence:.2f} < {threshold}")
            return Response(message)

        if self.safe_mode and risk == "medium":
            message = "Safe mode is on, so file-moving actions are disabled."
            audit(intent, {}, "refused", "safe mode")
            return Response(message)

        slots = extract_slots(intent, clean)

        if NEEDS_CONFIRM.get(risk, True):
            try:
                if intent == "organize_downloads":
                    if not actions._build_plan():
                        message = "Nothing to organize in Downloads."
                        audit(intent, slots, "ok", "nothing to organize")
                        return Response(message)
                    preview = actions.describe_organize(slots)
                elif intent == "undo_organize":
                    if not actions.undo_pending():
                        message = "No files can be restored from the last organize."
                        audit(intent, slots, "ok", "nothing to undo")
                        return Response(message)
                    preview = actions.undo_preview(slots)
                else:
                    preview = f"Run {intent}?"
            except SafetyError as exc:
                audit(intent, slots, "refused", str(exc))
                return Response(str(exc))
            except Exception as exc:
                audit(intent, slots, "error", f"{type(exc).__name__}: {exc}")
                return Response("Something went wrong. The audit log has the details.")
            self.pending = (intent, slots)
            audit(intent, slots, "ok", "awaiting confirmation")
            return Response(
                preview,
                needs_confirm=True,
                preview_text=preview,
                pending=self.pending,
            )

        return self._run(intent, slots)

    def confirm(self) -> Response:
        if self.pending is None:
            return Response("There is nothing to confirm.")
        intent, slots = self.pending
        if self.safe_mode and RISK.get(intent) == "medium":
            self.pending = None
            message = "Safe mode is on, so file-moving actions are disabled."
            audit(intent, slots, "refused", "safe mode")
            return Response(message)
        self.pending = None
        return self._run(intent, slots)

    def cancel(self) -> Response:
        if self.pending is None:
            return Response("There is nothing to cancel.")
        intent, slots = self.pending
        self.pending = None
        audit(intent, slots, "cancelled", "user cancelled")
        return Response("Cancelled.")

    def _run(self, intent: str, slots: dict[str, Any]) -> Response:
        try:
            result = actions.ACTIONS[intent](slots)
        except SafetyError as exc:
            audit(intent, slots, "refused", str(exc))
            return Response(str(exc), intent=intent)
        except Exception as exc:
            audit(intent, slots, "error", f"{type(exc).__name__}: {exc}")
            return Response(
                "Something went wrong. The audit log has the details.",
                intent=intent,
            )
        audit(intent, slots, "ok", result)
        return Response(result, intent=intent)
