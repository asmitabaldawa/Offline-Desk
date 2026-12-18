from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone

import nlu
import tracking

SELECTION_PATH = nlu.MODEL_DIR / "selection.json"

CANDIDATES = [
    nlu.ModelConfig(name="default"),
    nlu.ModelConfig(
        name="wide",
        embedding_dim=32,
        filters=128,
        kernel_sizes=(5, 3),
        dense_units=128,
        dropout=0.3,
        learning_rate=0.001,
    ),
    nlu.ModelConfig(
        name="compact",
        embedding_dim=16,
        filters=64,
        kernel_sizes=(5, 3),
        dense_units=64,
        dropout=0.2,
        learning_rate=0.001,
    ),
    nlu.ModelConfig(
        name="triple-conv",
        embedding_dim=24,
        filters=96,
        kernel_sizes=(5, 3, 3),
        dense_units=96,
        dropout=0.25,
        learning_rate=0.001,
    ),
    nlu.ModelConfig(
        name="single-conv",
        embedding_dim=24,
        filters=96,
        kernel_sizes=(5,),
        dense_units=96,
        dropout=0.25,
        learning_rate=0.001,
    ),
    nlu.ModelConfig(
        name="deep",
        embedding_dim=32,
        filters=96,
        kernel_sizes=(7, 5, 3),
        dense_units=128,
        dropout=0.3,
        learning_rate=0.0005,
    ),
    nlu.ModelConfig(
        name="fast",
        embedding_dim=16,
        filters=64,
        kernel_sizes=(3, 3),
        dense_units=64,
        dropout=0.2,
        learning_rate=0.0015,
    ),
]


def rank_candidates(candidates: list[dict]) -> list[dict]:
    """Highest mean val macro-F1, then lower val loss, then fewer parameters."""
    return sorted(
        candidates,
        key=lambda item: (
            -item["mean_val_f1"],
            item["mean_val_loss"],
            item["params"],
        ),
    )


def aggregate_results(results: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for result in results:
        grouped.setdefault(result["name"], []).append(result)
    summaries = []
    for name, items in grouped.items():
        f1_scores = [item["val_macro_f1"] for item in items]
        losses = [item["val_loss"] for item in items]
        summaries.append(
            {
                "name": name,
                "config": items[0]["config"],
                "params": items[0]["params"],
                "runs": len(items),
                "mean_val_f1": statistics.fmean(f1_scores),
                "std_val_f1": statistics.pstdev(f1_scores),
                "mean_val_loss": statistics.fmean(losses),
                "std_val_loss": statistics.pstdev(losses),
            }
        )
    return summaries


def remove_overlapping(
    texts: list[str], labels: list[str], seen: set[str]
) -> tuple[list[str], list[str]]:
    kept = [
        (text, label)
        for text, label in zip(texts, labels)
        if text not in seen
    ]
    return [text for text, _ in kept], [label for _, label in kept]


def select_heldout(
    seed: int,
    per_intent: int,
    seen: set[str],
    min_per_class: int = 40,
    attempts: int = 5,
) -> dict:
    best = {"texts": [], "labels": [], "removed": 0, "attempts": 0}
    for attempt in range(attempts):
        texts, labels = nlu.generate_dataset(per_intent=per_intent, seed=seed + attempt)
        kept_texts, kept_labels = remove_overlapping(texts, labels, seen)
        counts = Counter(kept_labels)
        candidate = {
            "texts": kept_texts,
            "labels": kept_labels,
            "removed": len(texts) - len(kept_texts),
            "attempts": attempt + 1,
            "per_class": {
                label: counts.get(label, 0) for label in nlu.INTENT_TEMPLATES
            },
        }
        if len(kept_texts) > len(best["texts"]):
            best = candidate
        if min(counts.get(label, 0) for label in nlu.INTENT_TEMPLATES) >= min_per_class:
            return {**candidate, "met_target": True}
    return {**best, "met_target": False}


def evaluate_model(model, texts: list[str], labels: list[str]) -> dict:
    import numpy as np

    class_labels = list(nlu.INTENT_TEMPLATES)
    label_to_id = {label: index for index, label in enumerate(class_labels)}
    x = np.asarray([nlu.encode(text) for text in texts], dtype="int32")
    probabilities = model.predict(x, verbose=0)
    predicted = probabilities.argmax(axis=1)
    truth = np.asarray([label_to_id[label] for label in labels], dtype="int32")
    per_class = nlu.per_class_scores(truth, predicted, class_labels)
    return {
        "accuracy": float(np.mean(truth == predicted)) if len(texts) else 0.0,
        "macro_f1": float(
            statistics.fmean(score["f1"] for score in per_class.values())
        ),
        "mean_confidence": (
            float(probabilities.max(axis=1).mean()) if len(texts) else 0.0
        ),
        "per_class_f1": {label: score["f1"] for label, score in per_class.items()},
        "samples": len(texts),
    }


def run_candidate(
    config: nlu.ModelConfig,
    seeds: list[int],
    texts: list[str],
    labels_text: list[str],
    epochs: int,
) -> list[dict]:
    results = []
    class_labels = list(nlu.INTENT_TEMPLATES)
    for seed in seeds:
        train_idx, val_idx = nlu.split_by_text(texts, labels_text, 0.1, seed)
        model, history, x, y = nlu.fit_model(
            texts, labels_text, train_idx, val_idx, config, epochs, seed
        )
        probabilities = model.predict(x[val_idx], verbose=0)
        predicted = probabilities.argmax(axis=1)
        truth = y[val_idx]
        per_class = nlu.per_class_scores(truth, predicted, class_labels)
        results.append(
            {
                "name": config.name,
                "config": asdict(config),
                "seed": seed,
                "params": model.count_params(),
                "val_macro_f1": float(
                    statistics.fmean(score["f1"] for score in per_class.values())
                ),
                "val_accuracy": float((predicted == truth).mean()),
                "val_loss": float(history.history["val_loss"][-1]),
                "epochs_run": len(history.history["loss"]),
                "best_epoch": int(
                    min(
                        range(len(history.history["val_loss"])),
                        key=lambda index: history.history["val_loss"][index],
                    )
                )
                + 1,
                "model": model,
                "metrics": {
                    "accuracy": float(history.history["accuracy"][-1]),
                    "val_accuracy": float(history.history["val_accuracy"][-1]),
                    "val_loss": float(history.history["val_loss"][-1]),
                    "epochs_run": len(history.history["loss"]),
                    "best_epoch": int(
                        min(
                            range(len(history.history["val_loss"])),
                            key=lambda index: history.history["val_loss"][index],
                        )
                    )
                    + 1,
                },
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="2 configs, 1 seed")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--per-intent", type=int, default=200)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--heldout-per-intent", type=int, default=600)
    parser.add_argument("--min-intent-accuracy", type=float, default=0.80)
    parser.add_argument("--no-tracking", action="store_true")
    args = parser.parse_args()

    configs = CANDIDATES[:2] if args.quick else CANDIDATES
    seed_count = 1 if args.quick else args.seeds
    seeds = [args.seed + offset for offset in range(seed_count)]
    texts, labels_text = nlu.generate_dataset(
        per_intent=args.per_intent, seed=args.seed
    )
    seen = set(texts)

    results: list[dict] = []
    for config in configs:
        candidate_results = run_candidate(
            config, seeds, texts, labels_text, args.epochs
        )
        results.extend(candidate_results)
        for item in candidate_results:
            print(
                f"{config.name} seed={item['seed']} "
                f"val_macro_f1={item['val_macro_f1']:.4f} "
                f"val_loss={item['val_loss']:.4f} "
                f"epochs_run={item['epochs_run']}"
            )

    ranking = rank_candidates(aggregate_results(results))
    print("\nRanking (validation only):")
    for position, item in enumerate(ranking, start=1):
        print(
            f"{position}. {item['name']} "
            f"f1={item['mean_val_f1']:.4f}+-{item['std_val_f1']:.4f} "
            f"loss={item['mean_val_loss']:.4f}+-{item['std_val_loss']:.4f} "
            f"params={item['params']}"
        )
    winner = ranking[0]
    winner_runs = [item for item in results if item["name"] == winner["name"]]
    best_run = max(
        winner_runs,
        key=lambda item: (item["val_macro_f1"], -item["val_loss"]),
    )

    heldout_set = select_heldout(
        args.seed + 2000, args.heldout_per_intent, seen
    )
    if not heldout_set["texts"]:
        raise SystemExit("No held-out benchmark samples available after overlap removal.")
    heldout_metrics = evaluate_model(
        best_run["model"], heldout_set["texts"], heldout_set["labels"]
    )
    print(
        f"\nHeld-out ({heldout_metrics['samples']} samples, "
        f"overlap_removed={heldout_set['removed']}, attempts={heldout_set['attempts']}, "
        f"target_met={heldout_set['met_target']}): "
        f"accuracy={heldout_metrics['accuracy']:.4f} "
        f"macro_f1={heldout_metrics['macro_f1']:.4f}"
    )

    metrics = dict(best_run["metrics"])
    nlu.save_model(best_run["model"], list(nlu.INTENT_TEMPLATES), metrics)
    gate_passed = (
        heldout_metrics["accuracy"] >= args.min_intent_accuracy
    )
    held_out_record = {
        **heldout_metrics,
        "overlap_removed": heldout_set["removed"],
        "attempts": heldout_set["attempts"],
        "met_target": heldout_set["met_target"],
        "per_class_samples": heldout_set["per_class"],
        "seed": args.seed + 2000,
        "min_per_class_target": 40,
    }
    data_hash = tracking.dataset_hash(
        texts, labels_text, args.per_intent, args.seed
    )
    selection = {
        "winner": {"name": winner["name"], "config": winner["config"]},
        "seeds": seeds,
        "dataset_sha256": data_hash,
        "ranking": ranking,
        "results": [
            {
                key: value
                for key, value in item.items()
                if key not in {"model", "metrics", "config"}
            }
            | {"config": item["config"]}
            for item in results
        ],
        "selection_metric": "mean validation macro-F1",
        "winner_model_source": "best-seed validation model kept (not retrained on train+val)",
        "held_out": held_out_record,
        "gate": {
            "min_intent_accuracy": args.min_intent_accuracy,
            "passed": gate_passed,
        },
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    SELECTION_PATH.parent.mkdir(parents=True, exist_ok=True)
    SELECTION_PATH.write_text(json.dumps(selection, indent=2), encoding="utf-8")

    if not args.no_tracking:
        try:
            import numpy as np

            tracking.log_selection(
                results=[
                    {
                        key: value
                        for key, value in item.items()
                        if key != "model"
                    }
                    for item in results
                ],
                ranking=ranking,
                winner={"name": winner["name"], "config": winner["config"]},
                held_out={
                    "accuracy": heldout_metrics["accuracy"],
                    "macro_f1": heldout_metrics["macro_f1"],
                    "mean_confidence": heldout_metrics["mean_confidence"],
                    "samples": heldout_metrics["samples"],
                    "benchmark_overlap_removed": heldout_set["removed"],
                    "attempts": heldout_set["attempts"],
                },
                model=best_run["model"],
                input_example=np.asarray([nlu.encode("help")], dtype="int32"),
                gate_passed=gate_passed,
                dataset_sha256=data_hash,
            )
        except Exception as exc:
            print(f"MLflow selection logging skipped: {exc}")
    else:
        print("MLflow tracking disabled (console only).")

    if not gate_passed:
        raise SystemExit(
            f"Held-out accuracy {heldout_metrics['accuracy']:.3f} is below "
            f"{args.min_intent_accuracy:.3f}"
        )
    print(f"Saved winner {winner['name']} to {nlu.MODEL_PATH} and {SELECTION_PATH}.")


if __name__ == "__main__":
    main()
