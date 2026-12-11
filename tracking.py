"""Local MLflow tracking used by training and benchmark scripts."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRACKING_DB = ROOT / "mlflow.db"
ARTIFACTS = ROOT / "mlruns"
EXPERIMENT = "offline-assistant"


def log_run(
    run_name: str,
    params: dict,
    metrics: dict,
    artifacts: list[Path] | None = None,
) -> str | None:
    try:
        import mlflow
    except ImportError:
        print("MLflow is not installed; skipping benchmark tracking.")
        return None
    try:
        mlflow.set_tracking_uri(f"sqlite:///{TRACKING_DB.as_posix()}")
        if mlflow.get_experiment_by_name(EXPERIMENT) is None:
            mlflow.create_experiment(
                EXPERIMENT, artifact_location=ARTIFACTS.absolute().as_uri()
            )
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({key: str(value) for key, value in params.items()})
            mlflow.log_metrics(
                {key: float(value) for key, value in metrics.items()}
            )
            for artifact in artifacts or []:
                if Path(artifact).exists():
                    mlflow.log_artifact(str(artifact))
            return mlflow.active_run().info.run_id
    except Exception as exc:  # tracking must never break training
        print(f"MLflow logging skipped: {exc}")
        return None
