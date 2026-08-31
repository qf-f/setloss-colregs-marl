from scripts.calibrate_grid import (
    FROZEN_CANDIDATES,
    ITERATIONS,
    ROLLOUT_STEPS,
    assess_candidate,
    failure_modes,
)


def result(success, collision, compliance, actions):
    return {
        "evaluation": {
            "success_rate": success,
            "collision_rate": collision,
            "compliance_mean": compliance,
            "action_counts": actions,
            "episodes": [],
        }
    }


def test_candidate_passes_only_when_all_three_frozen_gates_pass():
    assessment = assess_candidate(result(0.7, 0.2, 0.8, [10, 10, 20, 10, 10]))
    assert assessment["passed"] is True
    assert all(assessment["gates"].values())


def test_candidate_with_no_straight_action_is_degenerate():
    assessment = assess_candidate(result(0.7, 0.2, 0.8, [50, 0, 0, 0, 10]))
    assert assessment["passed"] is False
    assert assessment["gates"]["straight_used"] is False
    assert assessment["gates"]["no_single_action_collapse"] is True


def test_candidate_without_colregs_headroom_is_rejected():
    assessment = assess_candidate(result(0.7, 0.0, 1.0, [10, 10, 20, 10, 10]))
    assert assessment["passed"] is False
    assert assessment["gates"]["colregs_headroom"] is False


def test_candidate_above_success_ceiling_is_rejected():
    assessment = assess_candidate(result(0.9, 0.2, 0.8, [10, 10, 20, 10, 10]))
    assert assessment["passed"] is False
    assert assessment["gates"]["success_band"] is False


def test_failure_modes_are_exclusive_and_cover_every_episode():
    episodes = [
        {"success": True, "collision": False, "compliance": 1.0},
        {"success": False, "collision": True, "compliance": 0.0},
        {"success": False, "collision": False, "compliance": 0.0},
        {"success": False, "collision": False, "compliance": 1.0},
    ]
    counts = failure_modes(episodes)
    assert counts == {
        "success": 1,
        "collision": 1,
        "noncompliant_no_collision": 1,
        "timeout_only": 1,
    }


def test_preregistered_grid_is_exactly_six_frozen_candidates():
    assert ITERATIONS == 50
    assert ROLLOUT_STEPS == 2048
    assert len(FROZEN_CANDIDATES) == 6
    assert {item["entropy_coef"] for item in FROZEN_CANDIDATES} == {0.01, 0.03, 0.05}
    assert {(item["goal_radius"], item["max_steps"]) for item in FROZEN_CANDIDATES} == {
        (5.0, 100),
        (8.0, 150),
    }
