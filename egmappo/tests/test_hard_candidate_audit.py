from __future__ import annotations

from scripts.hard_candidate_audit import (
    ALL_ACTIONS,
    admissible_actions,
)


def test_current_set_preserves_direction_and_overtaking_abstain_semantics() -> None:
    assert admissible_actions(
        variant="current_set",
        encounter="head_on",
        give_way=True,
        active=True,
        tcpa=20.0,
        projected_min_sep={},
        projected_passing_ok={},
    ) == (3, 4)
    assert admissible_actions(
        variant="current_set",
        encounter="overtaking",
        give_way=True,
        active=True,
        tcpa=20.0,
        projected_min_sep={},
        projected_passing_ok={},
    ) == ALL_ACTIONS


def test_safe_variant_removes_only_predicted_unsafe_actions() -> None:
    result = admissible_actions(
        variant="kinematic_safe12",
        encounter="crossing",
        give_way=True,
        active=True,
        tcpa=20.0,
        projected_min_sep={3: 5.9, 4: 6.1},
        projected_passing_ok={},
    )

    assert result == (4,)


def test_timing_and_passing_constraints_are_additive() -> None:
    result = admissible_actions(
        variant="kinematic_safe12_timed_side",
        encounter="head_on",
        give_way=True,
        active=True,
        tcpa=4.0,
        projected_min_sep={3: 7.0, 4: 8.0},
        projected_passing_ok={3: True, 4: False},
    )

    assert result == ()


def test_inactive_or_stand_on_states_are_not_constrained() -> None:
    for active, give_way in ((False, True), (True, False)):
        assert admissible_actions(
            variant="kinematic_safe12_timed_side",
            encounter="crossing",
            give_way=give_way,
            active=active,
            tcpa=3.0,
            projected_min_sep={0: 1.0},
            projected_passing_ok={0: False},
        ) == ALL_ACTIONS
