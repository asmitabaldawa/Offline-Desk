import model_selection


def test_rank_candidates_orders_by_f1_loss_and_params():
    candidates = [
        {"name": "low-f1", "mean_val_f1": 0.90, "mean_val_loss": 0.1, "params": 1},
        {"name": "high-loss", "mean_val_f1": 0.95, "mean_val_loss": 0.4, "params": 1},
        {"name": "low-loss", "mean_val_f1": 0.95, "mean_val_loss": 0.2, "params": 10},
        {"name": "small", "mean_val_f1": 0.95, "mean_val_loss": 0.2, "params": 5},
    ]
    ranking = model_selection.rank_candidates(candidates)
    assert [item["name"] for item in ranking] == [
        "small",
        "low-loss",
        "high-loss",
        "low-f1",
    ]


def test_remove_overlapping_drops_seen_texts():
    texts = ["a", "b", "c", "a"]
    labels = ["x", "y", "z", "x"]
    kept_texts, kept_labels = model_selection.remove_overlapping(
        texts, labels, {"a", "c"}
    )
    assert kept_texts == ["b"]
    assert kept_labels == ["y"]


def test_select_heldout_removes_training_texts(monkeypatch):
    calls = []

    def fake_dataset(per_intent=60, seed=7):
        calls.append(seed)
        return (
            ["train-one", "fresh-one", "train-two", "fresh-two"],
            ["a", "a", "b", "b"],
        )

    monkeypatch.setattr(model_selection.nlu, "generate_dataset", fake_dataset)
    monkeypatch.setattr(model_selection.nlu, "INTENT_TEMPLATES", {"a": [], "b": []})
    result = model_selection.select_heldout(
        seed=100, per_intent=2, seen={"train-one", "train-two"}, min_per_class=1, attempts=2
    )
    assert result["met_target"] is True
    assert result["attempts"] == 1
    assert result["removed"] == 2
    assert result["texts"] == ["fresh-one", "fresh-two"]
    assert result["labels"] == ["a", "b"]
    assert calls == [100]


def test_candidates_include_default_config():
    assert model_selection.CANDIDATES[0] == model_selection.nlu.ModelConfig()
    assert 6 <= len(model_selection.CANDIDATES) <= 8
    assert len({config.name for config in model_selection.CANDIDATES}) == len(
        model_selection.CANDIDATES
    )
