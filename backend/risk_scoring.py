"""Reusable fraud risk scoring and rule-based explanation utilities.

Combines ML fraud probabilities with lightweight, explainable rule checks so
both the CLI (``backend/main.py``) and FastAPI service (``backend/api.py``)
return consistent risk tiers, scores, and human-readable reasons.
"""

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Dict, List, Mapping, Optional

# Default thresholds for mapping fraud probability into risk tiers
LOW_RISK_THRESHOLD = 0.30
MEDIUM_RISK_THRESHOLD = 0.60
HIGH_RISK_THRESHOLD = 0.85

# Rule-based heuristics for explainable risk signals
HIGH_AMOUNT_THRESHOLD = 2500.0
EXTREME_FEATURE_ZSCORE = 4.0


@dataclass(frozen=True)
class RiskAssessment:
    """Structured risk assessment for a single transaction."""

    is_fraud: bool
    probability: float
    risk_score: int
    risk_level: str
    threshold: float
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


def validate_threshold(threshold: float) -> float:
    """Validate that a classification threshold lies in ``(0.0, 1.0]``."""
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
        raise ValueError("threshold must be a numeric value between 0 and 1.")
    value = float(threshold)
    if math.isnan(value) or value <= 0.0 or value > 1.0:
        raise ValueError(f"threshold must be in (0.0, 1.0], got {threshold!r}.")
    return value


def validate_probability(probability: float) -> float:
    """Validate that a probability lies in ``[0.0, 1.0]``."""
    if not isinstance(probability, (int, float)) or isinstance(probability, bool):
        raise ValueError("probability must be a numeric value between 0 and 1.")
    value = float(probability)
    if math.isnan(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"probability must be in [0.0, 1.0], got {probability!r}.")
    return value


def classify_risk_level(probability: float) -> str:
    """Map a fraud probability in ``[0, 1]`` to a named risk tier."""
    prob = validate_probability(probability)
    if prob >= HIGH_RISK_THRESHOLD:
        return "critical"
    if prob >= MEDIUM_RISK_THRESHOLD:
        return "high"
    if prob >= LOW_RISK_THRESHOLD:
        return "medium"
    return "low"


def apply_threshold(probability: float, threshold: float = 0.5) -> bool:
    """Return ``True`` when ``probability`` meets or exceeds ``threshold``."""
    prob = validate_probability(probability)
    cutoff = validate_threshold(threshold)
    return prob >= cutoff


def evaluate_rule_flags(
    transaction: Optional[Mapping[str, Any]],
    high_amount_threshold: float = HIGH_AMOUNT_THRESHOLD,
    extreme_zscore_threshold: float = EXTREME_FEATURE_ZSCORE,
) -> List[str]:
    """Evaluate lightweight heuristic rules on a transaction feature mapping.

    Returns human-readable descriptions of any triggered risk signals.
    """
    if not transaction:
        return []

    reasons: List[str] = []

    amount = transaction.get("Amount")
    if isinstance(amount, (int, float)) and not isinstance(amount, bool):
        if math.isfinite(amount):
            if amount < 0:
                reasons.append("Negative transaction amount")
            elif amount >= high_amount_threshold:
                reasons.append(
                    f"High transaction amount ({amount:.2f} "
                    f">= {high_amount_threshold:.2f})"
                )

    extreme_features: List[str] = []
    for key, value in transaction.items():
        if key.startswith("V") and key[1:].isdigit():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if math.isfinite(value) and abs(value) >= extreme_zscore_threshold:
                    extreme_features.append(key)

    if extreme_features:
        extreme_features.sort(key=lambda name: int(name[1:]))
        preview = ", ".join(extreme_features[:5])
        extra = len(extreme_features) - 5
        suffix = f" (+{extra} more)" if extra > 0 else ""
        reasons.append(f"Extreme PCA feature magnitude on {preview}{suffix}")

    return reasons


def assess_transaction_risk(
    probability: float,
    transaction: Optional[Mapping[str, Any]] = None,
    threshold: float = 0.5,
) -> RiskAssessment:
    """Combine ML fraud probability with rule-based flags into a RiskAssessment."""
    prob = validate_probability(probability)
    cutoff = validate_threshold(threshold)
    risk_level = classify_risk_level(prob)
    is_fraud = prob >= cutoff
    reasons = evaluate_rule_flags(transaction)

    if is_fraud:
        reasons.insert(
            0, f"Model fraud probability {prob:.4f} >= threshold {cutoff:.2f}"
        )

    return RiskAssessment(
        is_fraud=is_fraud,
        probability=round(prob, 6),
        risk_score=round(prob * 100),
        risk_level=risk_level,
        threshold=cutoff,
        reasons=reasons,
    )
