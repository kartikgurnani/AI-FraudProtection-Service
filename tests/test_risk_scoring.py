"""Unit tests for backend/risk_scoring.py."""

from pathlib import Path
import sys

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from risk_scoring import (  # noqa: E402
    apply_threshold,
    assess_transaction_risk,
    classify_risk_level,
    evaluate_rule_flags,
    validate_probability,
    validate_threshold,
)


@pytest.mark.parametrize(
    ("probability", "expected"),
    [
        (0.0, "low"),
        (0.29, "low"),
        (0.30, "medium"),
        (0.59, "medium"),
        (0.60, "high"),
        (0.84, "high"),
        (0.85, "critical"),
        (1.0, "critical"),
    ],
)
def test_classify_risk_level(probability, expected):
    assert classify_risk_level(probability) == expected


@pytest.mark.parametrize("bad_value", [-0.01, 1.01, float("nan"), True, "0.5"])
def test_validate_probability_rejects_invalid(bad_value):
    with pytest.raises(ValueError):
        validate_probability(bad_value)


@pytest.mark.parametrize("bad_value", [0.0, -0.5, 1.5, float("nan"), False, "0.5"])
def test_validate_threshold_rejects_invalid(bad_value):
    with pytest.raises(ValueError):
        validate_threshold(bad_value)


def test_apply_threshold_respects_boundary():
    assert apply_threshold(0.5, threshold=0.5) is True
    assert apply_threshold(0.49, threshold=0.5) is False
    assert apply_threshold(0.25, threshold=0.2) is True


def test_evaluate_rule_flags_detects_amount_and_extreme_pca_features():
    tx = {
        "Amount": 4200.5,
        "V1": 0.2,
        "V2": -4.5,
        "V10": 5.1,
        "V12": 4.0,
    }
    reasons = evaluate_rule_flags(tx)
    assert any("High transaction amount" in reason for reason in reasons)
    assert any("V2, V10, V12" in reason for reason in reasons)


def test_evaluate_rule_flags_truncates_many_extreme_features():
    tx = {f"V{i}": 6.0 for i in range(1, 8)}
    reasons = evaluate_rule_flags(tx)
    assert reasons == ["Extreme PCA feature magnitude on V1, V2, V3, V4, V5 (+2 more)"]


def test_evaluate_rule_flags_negative_amount_and_empty():
    assert evaluate_rule_flags(None) == []
    assert evaluate_rule_flags({"Amount": -12.0}) == ["Negative transaction amount"]


def test_assess_transaction_risk_flagged():
    assessment = assess_transaction_risk(
        probability=0.91,
        transaction={"Amount": 3000.0, "V4": -5.2},
        threshold=0.5,
    )
    payload = assessment.to_dict()
    assert payload["is_fraud"] is True
    assert payload["risk_score"] == 91
    assert payload["risk_level"] == "critical"
    assert payload["threshold"] == 0.5
    assert payload["reasons"][0].startswith("Model fraud probability 0.9100")
    assert any("High transaction amount" in r for r in payload["reasons"])
    assert any("V4" in r for r in payload["reasons"])


def test_assess_transaction_risk_legitimate():
    assessment = assess_transaction_risk(
        probability=0.1234567,
        transaction={"Amount": 42.0, "V1": 0.5},
        threshold=0.5,
    )
    assert assessment.is_fraud is False
    assert assessment.probability == 0.123457
    assert assessment.risk_score == 12
    assert assessment.risk_level == "low"
    assert assessment.reasons == []
