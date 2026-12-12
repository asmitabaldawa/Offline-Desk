from __future__ import annotations

import nlu
from assistant import Assistant
from safety import DATA_DIR


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    nlu.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not nlu.model_is_current():
        print("Training the intent model...")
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
