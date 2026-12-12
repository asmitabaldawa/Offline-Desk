import numpy as np

import nlu


class FakeModel:
    def predict(self, x, verbose=0):
        return np.asarray([[0.1, 0.7, 0.2]])


def test_intent_dataset_covers_all_labels_and_fixed_length():
    texts, labels = nlu.generate_dataset(per_intent=2, seed=1)
    assert len(texts) == 24
    assert set(labels) == set(nlu.INTENT_TEMPLATES)
    assert all(len(nlu.encode(text)) == nlu.MAX_LEN for text in texts)


def test_top_predictions_are_sorted():
    model = nlu.IntentModel(FakeModel(), ["alpha", "beta", "gamma"])
    results = model.top_predictions("anything", 2)
    assert results == [("beta", 0.7), ("gamma", 0.2)]
    assert model.predict("anything") == ("beta", 0.7)
