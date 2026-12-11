from __future__ import annotations

import argparse
import json
from urllib.error import URLError
from urllib.request import Request, urlopen

import actions
import nlu
import tracking

EXPENSE_TEST = {
    "Food": ["cappuccino", "sandwich", "dinner with friends", "sushi", "orange juice"],
    "Transport": ["metro card", "train ticket", "petrol", "parking garage", "bike repair"],
    "Shopping": ["jacket", "laptop stand", "notebook", "sneakers", "desk lamp"],
    "Bills": ["heating bill", "mobile bill", "rent payment", "home insurance", "water utility"],
    "Entertainment": ["cinema", "music concert", "video game", "spotify", "zoo ticket"],
    "Health": ["pain relief", "eye doctor", "pharmacy", "yoga class", "dental checkup"],
    "Other": ["random thing", "miscellaneous", "unknown", "small purchase"],
}


def benchmark_intent(
    epochs: int, per_intent: int, seed: int, track: bool = True
) -> dict[str, float]:
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score

    if not nlu.MODEL_PATH.exists() or not nlu.LABELS_PATH.exists():
        print("No saved intent model; training one first...")
        nlu.train_and_save(epochs=epochs, per_intent=per_intent, seed=seed)

    model = nlu.IntentModel.load()
    texts, labels = nlu.generate_dataset(per_intent=60, seed=seed + 1_000)
    x = np.asarray([nlu.encode(text) for text in texts], dtype="int32")
    probabilities = model.model.predict(x, verbose=0)
    predicted = probabilities.argmax(axis=1)
    truth = [model.labels.index(label) for label in labels]
    metrics = {
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
        "mean_confidence": float(probabilities.max(axis=1).mean()),
    }
    if track:
        tracking.log_run(
            "benchmark-intent-cnn",
            {"samples": len(x), "max_len": nlu.MAX_LEN, "seed": seed},
            metrics,
            [nlu.MODEL_PATH, nlu.LABELS_PATH],
        )
    return metrics


def benchmark_expense(track: bool = True) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score

    model = actions.expense_model()
    texts = []
    truth = []
    for category, samples in EXPENSE_TEST.items():
        for sample in samples:
            texts.append(sample)
            truth.append(category)
    predicted = model.predict(texts)
    metrics = {
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
    }
    if track:
        tracking.log_run(
            "benchmark-expense-logreg",
            {"samples": len(texts), "categories": len(EXPENSE_TEST)},
            metrics,
        )
    return metrics


def send_benchmark(
    api_url: str, model: str, metrics: dict[str, float], params: dict
) -> int:
    request = Request(
        f"{api_url.rstrip('/')}/api/benchmarks",
        data=json.dumps(
            {"model": model, "metrics": metrics, "params": params}
        ).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=10) as response:
            return json.loads(response.read())["id"]
    except URLError as exc:
        raise SystemExit(f"Benchmark API request failed: {exc}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--per-intent", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--min-intent-accuracy", type=float, default=0.0)
    parser.add_argument("--min-expense-accuracy", type=float, default=0.0)
    parser.add_argument(
        "--api-url",
        help="submit benchmark results to a running benchmark API",
    )
    parser.add_argument(
        "--no-tracking",
        action="store_true",
        help="print benchmarks to the console without writing MLflow data",
    )
    args = parser.parse_args()
    track = not args.no_tracking

    intent = benchmark_intent(args.epochs, args.per_intent, args.seed, track)
    expense = benchmark_expense(track)
    print(
        "intent CNN: "
        f"accuracy={intent['accuracy']:.3f} "
        f"macro_f1={intent['macro_f1']:.3f} "
        f"mean_confidence={intent['mean_confidence']:.3f}"
    )
    print(
        "expense logistic regression: "
        f"accuracy={expense['accuracy']:.3f} "
        f"macro_f1={expense['macro_f1']:.3f}"
    )
    if track:
        print(f"MLflow tracking database: {tracking.TRACKING_DB}")
    else:
        print("MLflow tracking disabled (console only).")
    if args.api_url:
        for model, metrics, params in (
            (
                "intent-cnn",
                intent,
                {
                    "samples": 60 * len(nlu.INTENT_TEMPLATES),
                    "max_len": nlu.MAX_LEN,
                    "seed": args.seed,
                },
            ),
            (
                "expense-logreg",
                expense,
                {
                    "samples": sum(map(len, EXPENSE_TEST.values())),
                    "categories": len(EXPENSE_TEST),
                },
            ),
        ):
            run_id = send_benchmark(args.api_url, model, metrics, params)
            print(f"SQLite API stored {model} as run {run_id}.")
    if intent["accuracy"] < args.min_intent_accuracy:
        raise SystemExit(
            f"intent accuracy {intent['accuracy']:.3f} is below "
            f"{args.min_intent_accuracy:.3f}"
        )
    if expense["accuracy"] < args.min_expense_accuracy:
        raise SystemExit(
            f"expense accuracy {expense['accuracy']:.3f} is below "
            f"{args.min_expense_accuracy:.3f}"
        )


if __name__ == "__main__":
    main()
