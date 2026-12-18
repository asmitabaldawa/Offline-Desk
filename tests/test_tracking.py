import sys

import nlu
import tracking


def test_split_by_text_never_leaks_duplicate_strings():
    texts, labels = nlu.generate_dataset(per_intent=40, seed=3)
    train_idx, val_idx = nlu.split_by_text(texts, labels, 0.1, 3)
    assert sorted(train_idx + val_idx) == list(range(len(texts)))
    assert not (set(train_idx) & set(val_idx))
    train_texts = {texts[index] for index in train_idx}
    val_texts = {texts[index] for index in val_idx}
    assert not (train_texts & val_texts)
    for label in nlu.INTENT_TEMPLATES:
        assert any(labels[index] == label for index in train_idx)
        assert any(labels[index] == label for index in val_idx)


def test_split_by_text_keeps_identical_strings_together():
    texts = ["same", "same", "other", "more", "extra", "last"]
    labels = ["a", "a", "a", "b", "b", "b"]
    train_idx, val_idx = nlu.split_by_text(texts, labels, 0.34, seed=1)
    same_indices = {0, 1}
    assert same_indices <= set(train_idx) or same_indices <= set(val_idx)


def test_per_class_scores_zero_support_and_values():
    scores = nlu.per_class_scores([0, 0, 1], [0, 1, 1], ["a", "b", "c"])
    assert scores["a"] == {"precision": 1.0, "recall": 0.5, "f1": 2 / 3}
    assert scores["b"] == {"precision": 0.5, "recall": 1.0, "f1": 2 / 3}
    assert scores["c"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_dataset_hash_deterministic_and_sensitive():
    first = tracking.dataset_hash(["hello"], ["a"], 2, 7)
    assert first == tracking.dataset_hash(["hello"], ["a"], 2, 7)
    assert first != tracking.dataset_hash(["hello"], ["a"], 3, 7)
    assert first != tracking.dataset_hash(["hello"], ["b"], 2, 7)


def test_provenance_uses_git_and_version_fallbacks(monkeypatch):
    outputs = iter(["abc123", " M file", ""])
    monkeypatch.setattr(tracking, "_run", lambda args: next(outputs))
    monkeypatch.setattr(tracking, "_version", lambda package: f"{package}-ver")
    info = tracking.provenance()
    assert info["git_sha"] == "abc123"
    assert info["git_dirty"] == "true"
    assert info["tensorflow"] == "tensorflow-ver"
    assert info["mlflow"] == "mlflow-ver"

    monkeypatch.setattr(tracking, "_run", lambda args: "")
    info = tracking.provenance()
    assert info["git_sha"] == "unknown"
    assert info["git_dirty"] == "unknown"


def test_log_run_swallows_errors(monkeypatch):
    class BrokenMlflow:
        def set_tracking_uri(self, uri):
            raise RuntimeError("boom")

    monkeypatch.setitem(sys.modules, "mlflow", BrokenMlflow())
    assert tracking.log_run("run", {}, {}) is None


def test_tracking_uri_honours_environment(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert tracking.tracking_uri() == f"sqlite:///{tracking.TRACKING_DB.as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///custom.db")
    assert tracking.tracking_uri() == "sqlite:///custom.db"
