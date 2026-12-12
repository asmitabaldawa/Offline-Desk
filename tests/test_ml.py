import numpy as np

import benchmarks
import nlu


class FakeModel:
    def predict(self, x, verbose=0):
        return np.asarray([[0.1, 0.7, 0.2]])


def test_intent_dataset_covers_all_labels_and_fixed_length():
    texts, labels = nlu.generate_dataset(per_intent=2, seed=1)
    assert len(texts) == 24
    assert set(labels) == set(nlu.INTENT_TEMPLATES)
    assert all(len(nlu.encode(text)) == nlu.MAX_LEN for text in texts)


def test_timer_slots_accept_fractional_units():
    for unit in ("seconds", "minutes", "hours"):
        assert nlu.extract_slots(
            "set_timer", f"set a timer for 1.5 {unit}"
        ) == {"duration": "1.5", "unit": unit}


def test_top_predictions_are_sorted():
    model = nlu.IntentModel(FakeModel(), ["alpha", "beta", "gamma"])
    results = model.top_predictions("anything", 2)
    assert results == [("beta", 0.7), ("gamma", 0.2)]
    assert model.predict("anything") == ("beta", 0.7)


def test_intent_metrics_include_zero_support_class():
    metrics = benchmarks.intent_metrics(
        np.asarray([0, 0, 1]), np.asarray([0, 1, 1]), classes=3
    )
    assert metrics == {"accuracy": 2 / 3, "macro_f1": (2 / 3 + 2 / 3) / 3}


def test_benchmark_does_not_track_training_when_disabled(monkeypatch):
    trained = []

    class Predictor:
        def predict(self, x, verbose=0):
            return np.asarray([[0.9, 0.1], [0.1, 0.9]])

    class Model:
        labels = ["first", "second"]
        model = Predictor()

    monkeypatch.setattr(nlu, "model_is_current", lambda: False)
    monkeypatch.setattr(nlu, "train_and_save", lambda **kwargs: trained.append(kwargs))
    monkeypatch.setattr(nlu.IntentModel, "load", lambda: Model())
    monkeypatch.setattr(nlu, "generate_dataset", lambda **kwargs: (["one", "two"], ["first", "second"]))

    result = benchmarks.benchmark_intent(2, 3, 7, track=False)

    assert trained == [{"epochs": 2, "per_intent": 3, "seed": 7, "track": False}]
    assert result["accuracy"] == 1.0
