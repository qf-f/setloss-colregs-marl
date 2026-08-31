from __future__ import annotations

import numpy as np
import pytest

from scripts.selective_rank_gate import (
    choose_threshold,
    selective_curve,
    selective_guidance,
    wilson_interval,
)


def test_selective_curve_reports_critical_crossing_reliability_and_coverage() -> None:
    probabilities = np.asarray([0.96, 0.93, 0.80, 0.04, 0.99, 0.98])
    labels = np.asarray([1, 0, 1, 0, 1, 1])
    encounters = np.asarray(["crossing", "crossing", "crossing", "crossing", "head_on", "crossing"])
    critical = np.asarray([True, True, True, True, True, False])

    row = selective_curve(
        probabilities, labels, encounters, critical, thresholds=(0.90,)
    )[0]

    assert row["subset_count"] == 4
    assert row["selected_count"] == 3
    assert row["correct"] == 2
    assert row["incorrect"] == 1
    assert row["coverage"] == pytest.approx(0.75)
    assert row["accuracy"] == pytest.approx(2 / 3)
    assert row["hard_precision"] == pytest.approx(0.5)


def test_threshold_selection_maximizes_coverage_under_frozen_limits() -> None:
    curve = [
        {"threshold": 0.90, "coverage": 0.40, "accuracy": 0.92, "accuracy_ci95": [0.89, 0.95]},
        {"threshold": 0.95, "coverage": 0.28, "accuracy": 0.93, "accuracy_ci95": [0.90, 0.95]},
        {"threshold": 0.97, "coverage": 0.20, "accuracy": 0.97, "accuracy_ci95": [0.94, 0.99]},
    ]

    selected = choose_threshold(curve)

    assert selected["threshold"] == 0.95


def test_low_confidence_falls_back_to_equal_setloss() -> None:
    fallback = selective_guidance(0.58, threshold=0.90)
    active = selective_guidance(0.96, threshold=0.90)

    assert fallback["mode"] == "setloss_equal_fallback"
    assert fallback["guidance_strength"] == 0.0
    assert active["mode"] == "ranked_setloss"
    assert active["preferred_action"] == "HARD"
    assert active["guidance_strength"] == pytest.approx(0.92)


def test_wilson_interval_is_defined_for_nonempty_counts() -> None:
    low, high = wilson_interval(93, 100)

    assert low < 0.93 < high
    assert wilson_interval(0, 0) == (None, None)
