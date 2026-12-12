from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "intent.keras"
LABELS_PATH = MODEL_DIR / "labels.json"
METRICS_PATH = MODEL_DIR / "metrics.json"

MAX_LEN = 80
CHARS = " abcdefghijklmnopqrstuvwxyz0123456789.,'_-/:$%"
CHAR_TO_ID = {char: index + 1 for index, char in enumerate(CHARS)}

INTENT_TEMPLATES = {
    "help": [
        "help",
        "i need help",
        "what can you do",
        "show me the commands",
        "how do i use this",
        "list your abilities",
        "what commands are available",
        "help me",
    ],
    "system_info": [
        "system info",
        "show cpu and ram",
        "how much memory is used",
        "disk usage",
        "battery status",
        "show system status",
        "cpu usage",
        "check my battery",
    ],
    "list_running": [
        "list running processes",
        "show running apps",
        "what processes are running",
        "list processes",
        "show current processes",
        "running programs",
    ],
    "list_todos": [
        "show todos",
        "list todos",
        "show my todo list",
        "what are my todos",
        "my tasks",
        "show tasks",
    ],
    "find_file": [
        "find file {query}",
        "search for file {query}",
        "locate {query}",
        "where is {query}",
        "find {query} in my files",
        "look for file named {query}",
    ],
    "open_app": [
        "open {app}",
        "launch {app}",
        "start {app}",
        "run {app}",
        "open up {app}",
        "i want to open {app}",
    ],
    "list_apps": [
        "show apps",
        "list apps",
        "what apps can you open",
        "show installed apps",
        "available apps",
        "which apps are available",
    ],
    "add_todo": [
        "add todo {item}",
        "todo {item}",
        "add task {item}",
        "new task {item}",
        "remember to {item}",
    ],
    "complete_todo": [
        "complete todo {item}",
        "finish todo {item}",
        "mark {item} done",
        "check off {item}",
        "done with {item}",
    ],
    "set_timer": [
        "timer for {duration} {unit}",
        "set a timer for {duration} {unit}",
        "remind me in {duration} {unit}",
        "start timer {duration} {unit}",
        "countdown {duration} {unit}",
        "timer {duration} {unit}",
    ],
    "organize_downloads": [
        "organize downloads",
        "organize my downloads folder",
        "sort downloads",
        "clean up downloads",
        "tidy my downloads",
        "organize the downloads folder",
    ],
    "undo_organize": [
        "undo organize",
        "undo the last organize",
        "revert the downloads cleanup",
        "undo downloads organization",
        "put the downloads back",
        "undo file moves",
    ],
}

SLOT_VALUES = {
    "query": [
        "budget",
        "tax return",
        "vacation photos",
        "meeting agenda",
        "project plan",
        "invoice",
        "resume",
        "passport",
        "report.pdf",
        "budget 2026.xlsx",
    ],
    "app": [
        "notepad",
        "calculator",
        "chrome",
        "firefox",
        "discord",
        "spotify",
        "paint",
        "file explorer",
        "vscode",
    ],
    "item": [
        "buy milk",
        "call the dentist",
        "finish the report",
        "pay rent",
        "water the plants",
        "book a train ticket",
        "update the project plan",
        "clean the desk",
    ],
    "duration": ["0.5", "1", "5", "10", "25", "40", "60", "90"],
    "unit": ["seconds", "minutes", "hours"],
}

SLOT_RULES = {
    "find_file": [
        re.compile(
            r"^(?:find|locate|search\s+for|look\s+for)\s+(?:a\s+)?file"
            r"(?:\s+named)?\s+(?P<query>.+?)(?:\s+in\s+my\s+files)?$",
            re.IGNORECASE,
        ),
        re.compile(r"^where\s+is\s+(?P<query>.+?)(?:\s+located)?$", re.IGNORECASE),
        re.compile(
            r"^(?:find|locate)\s+(?P<query>.+?)(?:\s+in\s+my\s+files)?$",
            re.IGNORECASE,
        ),
    ],
    "open_app": [
        re.compile(
            r"^(?:please\s+)?(?:i\s+want\s+to\s+)?(?:open|launch|start|run)"
            r"(?:\s+up)?\s+(?P<app>.+)$",
            re.IGNORECASE,
        )
    ],
    "add_todo": [
        re.compile(
            r"^(?:add|new)\s+(?:a\s+)?(?:todo|task)(?:\s+(?:to|:))?\s+(?P<item>.+)$",
            re.IGNORECASE,
        ),
        re.compile(r"^todo\s+(?P<item>.+)$", re.IGNORECASE),
        re.compile(r"^remember\s+to\s+(?P<item>.+)$", re.IGNORECASE),
    ],
    "complete_todo": [
        re.compile(
            r"^(?:complete|finish|check\s+off)\s+(?:the\s+)?(?:todo|task)?\s*"
            r"(?P<item>.+)$",
            re.IGNORECASE,
        ),
        re.compile(r"^mark\s+(?P<item>.+?)\s+(?:as\s+)?done$", re.IGNORECASE),
        re.compile(r"^(?:done|finished)\s+(?:with\s+)?(?P<item>.+)$", re.IGNORECASE),
    ],
    "set_timer": [
        re.compile(
            r"^(?:(?:please\s+)?(?:set|start)\s+)?(?:a\s+)?timer\s+(?:for\s+)?"
            r"(?P<duration>\d+(?:\.\d+)?)\s*"
            r"(?P<unit>seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)?$",
            re.IGNORECASE,
        ),
        re.compile(
            r"^(?:remind\s+me\s+in|countdown)\s+"
            r"(?P<duration>\d+(?:\.\d+)?)\s*"
            r"(?P<unit>seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)?$",
            re.IGNORECASE,
        ),
    ],
}


def normalize(text: str) -> str:
    return "".join(char if char in CHARS else " " for char in text.lower())


def encode(text: str) -> list[int]:
    ids = [CHAR_TO_ID.get(char, 0) for char in normalize(text)[:MAX_LEN]]
    return ids + [0] * (MAX_LEN - len(ids))


def _fill(template: str, rng: random.Random) -> str:
    def replace(match: re.Match[str]) -> str:
        return rng.choice(SLOT_VALUES[match.group(1)])

    return re.sub(r"{(\w+)}", replace, template)


def _typo(text: str, rng: random.Random, probability: float = 0.02) -> str:
    chars = list(text)
    index = 0
    while index < len(chars):
        if rng.random() >= probability:
            index += 1
            continue
        action = rng.choice(("delete", "double", "swap"))
        if action == "delete" and len(chars) > 1:
            del chars[index]
            continue
        if action == "double":
            chars.insert(index, chars[index])
        elif action == "swap" and index + 1 < len(chars):
            chars[index], chars[index + 1] = chars[index + 1], chars[index]
        index += 1
    return "".join(chars)


def generate_dataset(per_intent: int = 200, seed: int = 7) -> tuple[list[str], list[str]]:
    rng = random.Random(seed)
    pairs: list[tuple[str, str]] = []
    for label, templates in INTENT_TEMPLATES.items():
        for _ in range(per_intent):
            text = _fill(rng.choice(templates), rng)
            if rng.random() < 0.5:
                text = _typo(text, rng)
            pairs.append((text, label))
    rng.shuffle(pairs)
    return [text for text, _ in pairs], [label for _, label in pairs]


def extract_slots(intent: str, text: str) -> dict[str, str]:
    for pattern in SLOT_RULES.get(intent, []):
        match = pattern.search(text)
        if match:
            return {key: value.strip() for key, value in match.groupdict().items() if value}
    return {}


def train_and_save(
    epochs: int = 12,
    per_intent: int = 200,
    seed: int = 7,
    track: bool = True,
) -> dict[str, float]:
    import numpy as np
    from tensorflow import keras

    texts, labels_text = generate_dataset(per_intent=per_intent, seed=seed)
    labels = list(INTENT_TEMPLATES)
    label_to_id = {label: index for index, label in enumerate(labels)}
    x = np.asarray([encode(text) for text in texts], dtype="int32")
    y = np.asarray([label_to_id[label] for label in labels_text], dtype="int32")

    order = np.random.default_rng(seed).permutation(len(x))
    split = int(len(x) * 0.9)
    train_idx, val_idx = order[:split], order[split:]

    model = keras.Sequential(
        [
            keras.layers.Input(shape=(MAX_LEN,), dtype="int32"),
            keras.layers.Embedding(len(CHARS) + 1, 24),
            keras.layers.Conv1D(96, 5, activation="relu", padding="same"),
            keras.layers.Conv1D(96, 3, activation="relu", padding="same"),
            keras.layers.GlobalMaxPooling1D(),
            keras.layers.Dense(96, activation="relu"),
            keras.layers.Dropout(0.25),
            keras.layers.Dense(len(labels), activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    history = model.fit(
        x[train_idx],
        y[train_idx],
        validation_data=(x[val_idx], y[val_idx]),
        epochs=epochs,
        batch_size=64,
        verbose=2,
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    LABELS_PATH.write_text(json.dumps(labels, indent=2), encoding="utf-8")

    metrics = {
        "accuracy": float(history.history["accuracy"][-1]),
        "val_accuracy": float(history.history["val_accuracy"][-1]),
        "val_loss": float(history.history["val_loss"][-1]),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if track:
        try:
            import tracking

            tracking.log_run(
                "intent-cnn-training",
                {
                    "epochs": epochs,
                    "per_intent": per_intent,
                    "samples": len(x),
                    "max_len": MAX_LEN,
                    "seed": seed,
                },
                metrics,
                [MODEL_PATH, LABELS_PATH],
            )
        except Exception as exc:
            print(f"MLflow logging skipped: {exc}")
    return metrics


class IntentModel:
    def __init__(self, model, labels: list[str]):
        self.model = model
        self.labels = labels

    @classmethod
    def load(cls) -> "IntentModel":
        if not MODEL_PATH.exists() or not LABELS_PATH.exists():
            raise FileNotFoundError(
                "Intent model not found. Run 'python main.py' to train it."
            )
        from tensorflow import keras

        model = keras.models.load_model(MODEL_PATH)
        labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
        if labels != list(INTENT_TEMPLATES):
            raise FileNotFoundError(
                "The saved intent model is out of date. Delete models/ and run "
                "'python main.py' to retrain it."
            )
        return cls(model, labels)

    def _probabilities(self, text: str):
        import numpy as np

        return self.model.predict(
            np.asarray([encode(text)], dtype="int32"), verbose=0
        )[0]

    def predict(self, text: str) -> tuple[str, float]:
        probabilities = self._probabilities(text)
        index = int(probabilities.argmax())
        return self.labels[index], float(probabilities[index])

    def top_predictions(self, text: str, k: int = 3) -> list[tuple[str, float]]:
        probabilities = self._probabilities(text)
        order = probabilities.argsort()[::-1][:k]
        return [(self.labels[int(index)], float(probabilities[index])) for index in order]


def load_metrics() -> dict[str, float]:
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def model_is_current() -> bool:
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        return False
    try:
        labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return labels == list(INTENT_TEMPLATES)
