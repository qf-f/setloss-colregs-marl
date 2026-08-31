import math

import numpy as np
import pytest

from egmappo.env.colregs import EncounterType, Obligation, classify_encounter
from egmappo.env.scenarios import generate_scenario, split_scenario_seeds


def test_scenario_generation_is_seed_reproducible():
    a = generate_scenario("crossing", n_ships=2, rng=np.random.default_rng(17))
    b = generate_scenario("crossing", n_ships=2, rng=np.random.default_rng(17))
    assert a == b


def test_dense_encounter_scales_only_initial_positions():
    regular = generate_scenario("head_on", n_ships=2, rng=np.random.default_rng(17))
    dense = generate_scenario(
        "head_on",
        n_ships=2,
        rng=np.random.default_rng(17),
        initial_distance_scale=0.75,
    )
    for regular_vessel, dense_vessel in zip(regular.vessels, dense.vessels):
        assert dense_vessel.x == pytest.approx(0.75 * regular_vessel.x)
        assert dense_vessel.y == pytest.approx(0.75 * regular_vessel.y)
        assert dense_vessel.goal_x == regular_vessel.goal_x
        assert dense_vessel.goal_y == regular_vessel.goal_y
        assert dense_vessel.heading == regular_vessel.heading
        assert dense_vessel.speed == regular_vessel.speed


def test_head_on_geometry_classifies_both_vessels_as_give_way():
    scenario = generate_scenario("head_on", n_ships=2, rng=np.random.default_rng(3))
    first, second = scenario.vessels
    assert classify_encounter(first, second).encounter is EncounterType.HEAD_ON
    assert classify_encounter(first, second).obligation is Obligation.GIVE_WAY
    assert classify_encounter(second, first).obligation is Obligation.GIVE_WAY


def test_crossing_has_exactly_one_give_way_vessel():
    scenario = generate_scenario("crossing", n_ships=2, rng=np.random.default_rng(5))
    first, second = scenario.vessels
    obligations = {
        classify_encounter(first, second).obligation,
        classify_encounter(second, first).obligation,
    }
    assert obligations == {Obligation.GIVE_WAY, Obligation.STAND_ON}


def test_overtaking_has_faster_overtaker_from_astern():
    # The rigid 6.0/4.0 speeds are gone; overtaking is now a randomised
    # stern-sector approach with a continuous speed ratio. The invariants that
    # must hold are the ones the COLREGs classifier depends on.
    for seed in (9, 4001, 4050, 4123):
        overtaker, target = generate_scenario(
            "overtaking", n_ships=2, rng=np.random.default_rng(seed)
        ).vessels
        result = classify_encounter(overtaker, target)
        assert overtaker.speed > target.speed
        assert 1.15 <= overtaker.speed / target.speed <= 1.85
        assert result.encounter is EncounterType.OVERTAKING
        assert result.obligation is Obligation.GIVE_WAY


def test_same_encounter_kind_varies_geometry_across_seeds():
    first = generate_scenario("head_on", n_ships=2, rng=np.random.default_rng(3))
    second = generate_scenario("head_on", n_ships=2, rng=np.random.default_rng(6))
    assert first.vessels != second.vessels


def test_overtaking_uses_distinct_goal_points():
    # The old duplicate-goal bug (both ships aiming at the same point, forcing a
    # near-miss) must never come back: goals are distinct and each vessel's goal
    # lies ahead along its own initial course.
    overtaker, target = generate_scenario(
        "overtaking", n_ships=2, rng=np.random.default_rng(9)
    ).vessels
    assert (overtaker.goal_x, overtaker.goal_y) != (target.goal_x, target.goal_y)
    for vessel in (overtaker, target):
        forward = (
            (vessel.goal_x - vessel.x) * math.cos(vessel.heading)
            + (vessel.goal_y - vessel.y) * math.sin(vessel.heading)
        )
        assert forward > 0.0


def test_train_and_evaluation_scenario_seeds_do_not_overlap():
    train, evaluation = split_scenario_seeds(train_start=1000, eval_start=2000, count=100)
    assert set(train).isdisjoint(evaluation)
