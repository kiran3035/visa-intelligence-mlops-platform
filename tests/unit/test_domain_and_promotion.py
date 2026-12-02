"""Label encoding and promotion policy."""

from us_visa.domain import CERTIFIED, DENIED, interpret_prediction
from us_visa.entity.estimator import TargetValueMapping
from us_visa.utils.metrics import promotion_decision


def test_denied_is_class_one() -> None:
    mapping = TargetValueMapping().as_dict()
    assert mapping["Certified"] == CERTIFIED == 0
    assert mapping["Denied"] == DENIED == 1
    assert interpret_prediction(0) == "Certified"
    assert interpret_prediction(1) == "Denied"


def test_reverse_mapping_matches_training_labels() -> None:
    assert TargetValueMapping().reverse_mapping() == {0: "Certified", 1: "Denied"}


def test_first_model_is_eligible_when_nothing_is_in_production() -> None:
    accepted, difference = promotion_decision(trained_f1=0.61, production_f1=None, threshold=0.02)
    assert accepted is True
    assert difference == 0.61


def test_replacement_requires_the_configured_f1_gain() -> None:
    accepted, difference = promotion_decision(trained_f1=0.80, production_f1=0.79, threshold=0.02)
    assert accepted is False
    assert round(difference, 2) == 0.01
    accepted, _difference = promotion_decision(trained_f1=0.82, production_f1=0.79, threshold=0.02)
    assert accepted is True
