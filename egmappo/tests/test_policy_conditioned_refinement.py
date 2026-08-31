import math

import pytest

from egmappo.env.kinematics import VesselState
from scripts.policy_conditioned_refinement import (
    action_preference,
    materiality_summary,
    passing_margin_deg,
    summarize_pairs,
)


def _state(x: float, y: float, heading: float = 0.0) -> VesselState:
    return VesselState(x=x, y=y, heading=heading, speed=5.0, yaw_rate=0.0)


def test_passing_margin_is_positive_for_correct_head_on_and_crossing_geometry():
    own = [_state(0.0, 0.0), _state(10.0, 0.0)]
    target_head_on = [_state(20.0, 1.0, math.pi), _state(10.0, 1.0, math.pi)]
    target_crossing = [_state(10.0, 10.0, -math.pi / 2), _state(10.0, -1.0, -math.pi / 2)]

    assert passing_margin_deg("head_on", own, target_head_on) > 0.0
    assert passing_margin_deg("crossing", own, target_crossing) > 0.0


def test_action_preference_reports_direction_without_inventing_a_gate_threshold():
    assert action_preference(3.0, 2.0) == "hard"
    assert action_preference(2.0, 3.0) == "soft"
    assert action_preference(2.0, 2.0) == "tie"


def test_summarize_pairs_keeps_return_safety_and_compliance_separate():
    rows = [
        {
            "hard": {
                "discounted_team_return": 4.0,
                "collision": False,
                "future_min_separation": 8.0,
                "rule_adherent": True,
                "success": True,
                "passing_margin_deg": 20.0,
                "goal_progress": 5.0,
            },
            "soft": {
                "discounted_team_return": 2.0,
                "collision": True,
                "future_min_separation": 3.0,
                "rule_adherent": False,
                "success": False,
                "passing_margin_deg": -5.0,
                "goal_progress": 4.0,
            },
        },
        {
            "hard": {
                "discounted_team_return": 1.0,
                "collision": False,
                "future_min_separation": 7.0,
                "rule_adherent": False,
                "success": False,
                "passing_margin_deg": 5.0,
                "goal_progress": 2.0,
            },
            "soft": {
                "discounted_team_return": 3.0,
                "collision": False,
                "future_min_separation": 9.0,
                "rule_adherent": True,
                "success": True,
                "passing_margin_deg": 10.0,
                "goal_progress": 3.0,
            },
        },
    ]

    summary = summarize_pairs(rows)

    assert summary["count"] == 2
    assert summary["return_preference"] == {"hard": 1, "soft": 1, "tie": 0}
    assert summary["collision_rate"]["hard"] == pytest.approx(0.0)
    assert summary["collision_rate"]["soft"] == pytest.approx(0.5)
    assert summary["rule_adherence_rate"] == {"hard": 0.5, "soft": 0.5}
    assert summary["delta_hard_minus_soft"]["discounted_team_return"]["median"] == pytest.approx(0.0)


def test_materiality_summary_uses_existing_safety_and_passing_boundaries():
    rows = [
        {
            "hard": {"collision": False, "future_min_separation": 6.5, "passing_margin_deg": 2.0,
                     "rule_adherent": True, "success": True},
            "soft": {"collision": True, "future_min_separation": 5.5, "passing_margin_deg": -1.0,
                     "rule_adherent": False, "success": False},
        },
        {
            "hard": {"collision": False, "future_min_separation": 4.0, "passing_margin_deg": -2.0,
                     "rule_adherent": False, "success": False},
            "soft": {"collision": False, "future_min_separation": 7.0, "passing_margin_deg": 3.0,
                     "rule_adherent": True, "success": True},
        },
    ]

    summary = materiality_summary(rows)

    assert summary["collision_outcome_diff"] == 1
    assert summary["hard_collision_rescue"] == 1
    assert summary["separation_6m_crossing"] == 2
    assert summary["hard_only_above_6m"] == 1
    assert summary["soft_only_above_6m"] == 1
    assert summary["passing_boundary_crossing"] == 2
    assert summary["rule_adherence_diff"] == 2
    assert summary["success_diff"] == 2
