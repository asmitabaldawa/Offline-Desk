"""First-run bootstrap: train the intent model if missing, then open the UI."""
from __future__ import annotations

import nlu
from assistant import Assistant
from safety import DATA_DIR


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    nlu.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not nlu.MODEL_PATH.exists() or not nlu.LABELS_PATH.exists():
        print("Training the intent model (first run only)...")
        metrics = nlu.train_and_save()
        print(
            "Trained: "
            f"accuracy={metrics['accuracy']:.3f} "
            f"val_accuracy={metrics['val_accuracy']:.3f}"
        )
    assistant = Assistant()
    from ui import run

    run(assistant)


if __name__ == "__main__":
    main()
