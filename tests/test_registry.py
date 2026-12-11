import actions
import nlu
import safety


def test_every_intent_has_an_action_and_a_risk():
    assert len(nlu.INTENT_TEMPLATES) == 12
    assert set(actions.ACTIONS) == set(nlu.INTENT_TEMPLATES)
    assert set(actions.ACTIONS) == set(safety.RISK)
    assert set(actions.PREVIEWS) == {"organize_downloads"}


def test_risk_levels_and_thresholds_are_consistent():
    assert safety.RISK["organize_downloads"] == "medium"
    assert safety.RISK["undo_organize"] == "medium"
    assert set(safety.MIN_CONFIDENCE) == {"none", "low", "medium"}
    assert safety.NEEDS_CONFIRM == {"none": False, "low": False, "medium": True}
    assert not set(actions.ACTIONS) - set(safety.RISK)
