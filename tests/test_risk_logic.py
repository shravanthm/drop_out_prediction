"""Tests for risk tier logic and trend determination."""

from src.config import compute_risk_tier


def test_risk_tier_low():
    # Low probability (<0.30) should always yield LOW RISK
    assert compute_risk_tier(0.15, persistence_count=0) == "LOW RISK"
    assert compute_risk_tier(0.25, persistence_count=1) == "LOW RISK"


def test_risk_tier_persistence_progression():
    # Count 1 with medium probability -> RISKY
    assert compute_risk_tier(0.50, persistence_count=1) == "RISKY"
    # Count 1 with acute high probability (>=0.65) -> HIGH RISK
    assert compute_risk_tier(0.75, persistence_count=1) == "HIGH RISK"

    # Count 2 -> HIGH RISK
    assert compute_risk_tier(0.55, persistence_count=2) == "HIGH RISK"

    # Count 3 or more -> DROPOUT RISK
    assert compute_risk_tier(0.50, persistence_count=3) == "DROPOUT RISK"
    assert compute_risk_tier(0.85, persistence_count=4) == "DROPOUT RISK"
