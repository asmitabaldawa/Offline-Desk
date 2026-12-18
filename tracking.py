from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRACKING_DB = ROOT / "mlflow.db"
ARTIFACTS = ROOT / "mlruns"
EXPERIMENT = "offline-assistant"
REGISTERED_MODEL = "intent-cnn"


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{TRACKING_DB.as_posix()}"


def _run(args: list[str]) -> str:
    try:
        result = subprocess.run(
            args, cwd=ROOT, capture_output=True, text=True, timeout=5
        )
        return result.stdout.strip() if result.returncode == 0 else ""
    except Exception:
        return ""


def _version(package: str) -> str:
    try:
        return metadata.version(package)
    except Exception:
        return "unknown"


def provenance() -> dict[str, str]:
    sha = _run(["git", "rev-parse", "HEAD"]) or "unknown"
    dirty = "unknown" if sha == "unknown" else ("true" if _run(["git", "status", "--porcelain"]) else "false")
    return {
        "git_sha": sha,
        "git_dirty": dirty,
        "python": platform.python_version(),
        "tensorflow": _version("tensorflow"),
        "mlflow": _version("mlflow"),
        "platform": platform.platform(),
    }


def dataset_hash(
    texts: list[str],
    labels: list[str],
    per_intent: int | None = None,
    seed: int | None = None,
) -> str:
    digest = hashlib.sha256()
    digest.update(f"per_intent={per_intent};seed={seed}\n".encode("utf-8"))
    for text, label in zip(texts, labels):
        digest.update(text.encode("utf-8"))
        digest.update(b"\t")
        digest.update(str(label).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _configure(mlflow) -> None:
    mlflow.set_tracking_uri(tracking_uri())
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        artifact_location = (
            None if os.environ.get("MLFLOW_TRACKING_URI") else ARTIFACTS.absolute().as_uri()
        )
        mlflow.create_experiment(EXPERIMENT, artifact_location=artifact_location)
    mlflow.set_experiment(EXPERIMENT)


def _param(value) -> str:
    if isinstance(value, (list, tuple)):
        value = ",".join(str(item) for item in value)
    return str(value)[:500]


def _log_history(mlflow, history: dict) -> None:
    for key, values in (history or {}).items():
        for step, value in enumerate(values):
            try:
                mlflow.log_metric(str(key), float(value), step=step)
            except Exception:
                continue


def _log_confusion_matrix(mlflow, matrix, class_names) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(7, 6))
        image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
        figure.colorbar(image, ax=axis)
        names = class_names or [str(index) for index in range(len(matrix))]
        axis.set(
            xticks=range(len(names)),
            yticks=range(len(names)),
            xticklabels=names,
            yticklabels=names,
            ylabel="True label",
            xlabel="Predicted label",
        )
        plt.setp(axis.get_xticklabels(), rotation=45, ha="right")
        figure.tight_layout()
        mlflow.log_figure(figure, "confusion_matrix.png")
        plt.close(figure)
    except Exception:
        pass


def _log_keras_model(mlflow, model, input_example) -> dict:
    info: dict[str, object] = {"logged": False, "registered": False}
    try:
        mlflow.tensorflow.log_model(
            model, name="model", input_example=input_example
        )
        info["logged"] = True
    except Exception as exc:
        print(f"MLflow model logging skipped: {exc}")
        return info
    run_id = mlflow.active_run().info.run_id
    info["model_uri"] = f"runs:/{run_id}/model"
    return info


def log_run(
    run_name: str,
    params: dict,
    metrics: dict,
    artifacts: list[Path] | None = None,
    *,
    tags: dict | None = None,
    history: dict | None = None,
    per_class: dict | None = None,
    confusion_matrix=None,
    class_names: list[str] | None = None,
    nested: bool = False,
) -> str | None:
    try:
        import mlflow
    except ImportError:
        print("MLflow is not installed; skipping benchmark tracking.")
        return None
    try:
        _configure(mlflow)
        with mlflow.start_run(run_name=run_name, nested=nested):
            merged_tags = {
                **provenance(),
                **{key: str(value) for key, value in (tags or {}).items()},
            }
            if "dataset_sha256" in params:
                merged_tags.setdefault("dataset_sha256", str(params["dataset_sha256"]))
            mlflow.set_tags(merged_tags)
            mlflow.log_params({key: _param(value) for key, value in params.items()})
            try:
                mlflow.log_metrics(
                    {key: float(value) for key, value in metrics.items()}
                )
            except Exception:
                for key, value in metrics.items():
                    try:
                        mlflow.log_metric(str(key), float(value))
                    except Exception:
                        continue
            if history:
                _log_history(mlflow, history)
            if per_class:
                try:
                    mlflow.log_dict(per_class, "per_class_metrics.json")
                except Exception:
                    pass
            if confusion_matrix is not None:
                _log_confusion_matrix(mlflow, confusion_matrix, class_names)
            for artifact in artifacts or []:
                if Path(artifact).exists():
                    mlflow.log_artifact(str(artifact))
            return mlflow.active_run().info.run_id
    except Exception as exc:
        print(f"MLflow logging skipped: {exc}")
        return None


def log_selection(
    results: list[dict],
    ranking: list[dict],
    winner: dict,
    held_out: dict,
    model=None,
    input_example=None,
    gate_passed: bool = False,
    dataset_sha256: str | None = None,
) -> str | None:
    try:
        import mlflow
    except ImportError:
        print("MLflow is not installed; skipping model selection tracking.")
        return None
    try:
        _configure(mlflow)
        base_tags = provenance()
        if dataset_sha256:
            base_tags["dataset_sha256"] = dataset_sha256
        with mlflow.start_run(run_name="model-selection"):
            parent_id = mlflow.active_run().info.run_id
            mlflow.set_tags(base_tags)
            for result in results:
                with mlflow.start_run(
                    run_name=f"{result['name']}-seed-{result['seed']}", nested=True
                ):
                    mlflow.set_tags(
                        {
                            **base_tags,
                            "candidate": result["name"],
                            "seed": str(result["seed"]),
                        }
                    )
                    mlflow.log_params(
                        {
                            **_flat_config(result["config"]),
                            "candidate": result["name"],
                            "seed": result["seed"],
                        }
                    )
                    mlflow.log_metrics(
                        {
                            "val_macro_f1": float(result["val_macro_f1"]),
                            "val_loss": float(result["val_loss"]),
                            "epochs_run": float(result["epochs_run"]),
                        }
                    )
            mlflow.set_tags(
                {
                    "winner": winner["name"],
                    "gate_passed": str(bool(gate_passed)).lower(),
                }
            )
            mlflow.log_params(
                {
                    "winner": winner["name"],
                    "winner_config": json.dumps(winner["config"], sort_keys=True),
                    "seed_count": len({result["seed"] for result in results}),
                    "candidates": len(ranking),
                    **(
                        {"dataset_sha256": str(dataset_sha256)}
                        if dataset_sha256
                        else {}
                    ),
                }
            )
            mlflow.log_metrics({f"heldout_{key}": float(value) for key, value in held_out.items() if isinstance(value, (int, float))})
            try:
                mlflow.log_table(data=ranking, artifact_file="ranking.json")
            except Exception:
                try:
                    mlflow.log_dict(ranking, "ranking.json")
                except Exception:
                    pass
            try:
                mlflow.log_dict(
                    {
                        "ranking": ranking,
                        "winner": winner,
                        "held_out": held_out,
                        "gate_passed": bool(gate_passed),
                    },
                    "selection.json",
                )
            except Exception:
                pass

            model_info = {}
            if model is not None:
                model_info = _log_keras_model(mlflow, model, input_example)
                if model_info.get("logged"):
                    try:
                        version = mlflow.register_model(
                            model_info["model_uri"], REGISTERED_MODEL
                        )
                        model_info["registered"] = True
                        model_info["version"] = version.version
                        if gate_passed:
                            mlflow.MlflowClient().set_registered_model_alias(
                                REGISTERED_MODEL, "champion", version.version
                            )
                            model_info["alias"] = "champion"
                    except Exception as exc:
                        print(f"MLflow model registration skipped: {exc}")
            if model_info:
                try:
                    mlflow.set_tags(
                        {
                            "model_flavour": "tensorflow",
                            "model_version": str(model_info.get("version", "")),
                            "model_registered": str(
                                bool(model_info.get("registered"))
                            ).lower(),
                        }
                    )
                except Exception:
                    pass
            return parent_id
    except Exception as exc:
        print(f"MLflow selection logging skipped: {exc}")
        return None


def _flat_config(config: dict) -> dict[str, str]:
    return {key: _param(value) for key, value in config.items()}
