from __future__ import annotations

import argparse
import json
from urllib.error import URLError
from urllib.request import Request, urlopen

import nlu
import tracking


def intent_metrics(truth, predicted, classes: int) -> dict[str, float]:
    import numpy as np

    scores = []
    for label in range(classes):
        true_positive = np.count_nonzero((truth == label) & (predicted == label))
        false_positive = np.count_nonzero((truth != label) & (predicted == label))
        false_negative = np.count_nonzero((truth == label) & (predicted != label))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(2 * true_positive / denominator if denominator else 0.0)
    return {
        "accuracy": float(np.mean(truth == predicted)),
        "macro_f1": float(np.mean(scores)),
    }


def benchmark_intent(
    epochs: int,
    per_intent: int,
    seed: int,
    track: bool = True,
    dedupe: bool = True,
) -> dict[str, float]:
    import numpy as np

    if not nlu.model_is_current():
        print("No current saved intent model; training one first...")
        nlu.train_and_save(epochs=epochs, per_intent=per_intent, seed=seed, track=track)

    model = nlu.IntentModel.load()
    texts, labels = nlu.generate_dataset(per_intent=60, seed=seed + 1_000)
    overlap_removed = 0
    if dedupe:
        train_texts, _ = nlu.generate_dataset(per_intent=per_intent, seed=seed)
        seen = set(train_texts)
        kept = [
            (text, label)
            for text, label in zip(texts, labels)
            if text not in seen
        ]
        overlap_removed = len(texts) - len(kept)
        if kept:
            texts = [text for text, _ in kept]
            labels = [label for _, label in kept]
    x = np.asarray([nlu.encode(text) for text in texts], dtype="int32")
    probabilities = model.model.predict(x, verbose=0)
    predicted = probabilities.argmax(axis=1)
    truth = [model.labels.index(label) for label in labels]
    metrics = intent_metrics(
        np.asarray(truth), predicted, len(model.labels)
    )
    metrics["mean_confidence"] = float(probabilities.max(axis=1).mean())
    metrics["benchmark_samples"] = len(x)
    metrics["benchmark_overlap_removed"] = overlap_removed
    if track:
        tracking.log_run(
            "benchmark-intent-cnn",
            {
                "samples": len(x),
                "max_len": nlu.MAX_LEN,
                "seed": seed,
                "per_intent": per_intent,
                "dedupe": dedupe,
                "benchmark_samples": len(x),
                "benchmark_overlap_removed": overlap_removed,
                "dataset_sha256": tracking.dataset_hash(
                    *nlu.generate_dataset(per_intent=per_intent, seed=seed),
                    per_intent,
                    seed,
                ),
            },
            metrics,
            [nlu.MODEL_PATH, nlu.LABELS_PATH],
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
    parser.add_argument(
        "--api-url",
        help="submit benchmark results to a running benchmark API",
    )
    parser.add_argument(
        "--no-tracking",
        action="store_true",
        help="print benchmarks to the console without writing MLflow data",
    )
    parser.add_argument(
        "--dedupe",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="remove benchmark texts that also appear in the training data",
    )
    args = parser.parse_args()
    track = not args.no_tracking

    intent = benchmark_intent(
        args.epochs, args.per_intent, args.seed, track, dedupe=args.dedupe
    )
    print(
        "intent CNN: "
        f"accuracy={intent['accuracy']:.3f} "
        f"macro_f1={intent['macro_f1']:.3f} "
        f"mean_confidence={intent['mean_confidence']:.3f} "
        f"samples={intent['benchmark_samples']} "
        f"overlap_removed={intent['benchmark_overlap_removed']}"
    )
    if track:
        print(f"MLflow tracking database: {tracking.TRACKING_DB}")
    else:
        print("MLflow tracking disabled (console only).")
    if args.api_url:
        run_id = send_benchmark(
            args.api_url,
            "intent-cnn",
            intent,
            {
                "samples": intent["benchmark_samples"],
                "max_len": nlu.MAX_LEN,
                "seed": args.seed,
                "dedupe": args.dedupe,
                **tracking.provenance(),
                "dataset_sha256": tracking.dataset_hash(
                    *nlu.generate_dataset(per_intent=args.per_intent, seed=args.seed),
                    args.per_intent,
                    args.seed,
                ),
            },
        )
        print(f"SQLite API stored intent-cnn as run {run_id}.")
    if intent["accuracy"] < args.min_intent_accuracy:
        raise SystemExit(
            f"intent accuracy {intent['accuracy']:.3f} is below "
            f"{args.min_intent_accuracy:.3f}"
        )


if __name__ == "__main__":
    main()
