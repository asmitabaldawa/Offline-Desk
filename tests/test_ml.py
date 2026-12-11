import actions
import nlu


def test_intent_dataset_covers_all_labels_and_fixed_length():
    texts, labels = nlu.generate_dataset(per_intent=2, seed=1)
    assert len(texts) == 24
    assert set(labels) == set(nlu.INTENT_TEMPLATES)
    assert all(len(nlu.encode(text)) == nlu.MAX_LEN for text in texts)


def test_expense_classifier_handles_unseen_items():
    model = actions.expense_model()
    predictions = model.predict(["coffee", "bus ticket", "rent"])
    assert list(predictions) == ["Food", "Transport", "Bills"]
