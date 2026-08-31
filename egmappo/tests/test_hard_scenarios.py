"""The hard evaluation family must be exact, held-out, and calibrated."""
from __future__ import annotations
import math
import numpy as np
import pytest

from egmappo.env.colregs import classify_encounter
from egmappo.env.hard_scenarios import (
    SEED_BASE, SEED_LIMIT, difficulty_profile, generate_hard_scenario,
    hard_suite, realised_geometry,
)
from egmappo.env.multiship_env import MultiShipEnv
from egmappo.env.scenarios import generate_scenario

KINDS = ("head_on", "crossing", "overtaking")


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("d", [0.0, 0.35, 0.7, 1.0])
def test_realised_geometry_equals_the_request(kind, d):
    """CPA/TCPA are back-solved, so the produced scenario must match exactly."""
    p = difficulty_profile(d)
    for i in range(25):
        g = realised_geometry(generate_hard_scenario(kind, d, SEED_BASE + i))
        assert g["tcpa"] == pytest.approx(p["tcpa"], abs=1e-6)
        assert g["cpa"] == pytest.approx(p["cpa"], abs=1e-6)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("orient", ["axis", "random"])
def test_cells_actually_contain_the_encounter_they_claim(kind, orient):
    """A silent head_on -> crossing drift would make the whole cell meaningless."""
    for d in (0.0, 0.5, 1.0):
        suite = hard_suite([d], 40, kinds=(kind,), orientations=(orient,))
        hits = sum(
            classify_encounter(*generate_hard_scenario(k, dd, s, orientation=o).vessels[:2]).encounter.value == kind
            for k, dd, o, s in suite
        )
        assert hits >= 38, f"{kind}/{orient}/d={d}: only {hits}/40 classify as {kind}"


def test_difficulty_is_monotone_in_the_quantities_that_matter():
    prev = None
    for d in np.linspace(0, 1, 11):
        p = difficulty_profile(float(d))
        cur = (-p["tcpa"], -p["cpa"], p["heading_jitter_deg"], p["speed_asym"],
               p["crossing_spread_deg"], p["overtake_ratio"])
        if prev is not None:
            assert all(c >= q for c, q in zip(cur, prev)), (d, cur, prev)
        prev = cur


def test_cpa_ramp_crosses_the_collision_threshold_inside_the_range():
    """If every level is passable without acting, the suite measures nothing."""
    collision_radius = 2 * 2.0
    assert difficulty_profile(0.0)["cpa"] > collision_radius
    assert difficulty_profile(1.0)["cpa"] < collision_radius


def test_tcpa_floor_leaves_rule8_physically_satisfiable():
    """Reaching a 10 deg alteration takes ~5 s; Rule 8 then needs >=5 s of TCPA left."""
    r_max, tau = 0.10, 5.0
    t = next(x * 0.05 for x in range(1, 2000)
             if math.degrees(r_max * (x * 0.05 - tau * (1 - math.exp(-x * 0.05 / tau)))) >= 10.0)
    assert difficulty_profile(1.0)["tcpa"] - t >= 5.0


def test_seeds_are_disjoint_from_training_and_original_evaluation():
    seeds = [s for _, _, _, s in hard_suite([0.0, 0.5, 1.0], 25, orientations=("axis", "random"))]
    assert len(seeds) == len(set(seeds)), "hard-suite seeds collide"
    assert all(SEED_BASE <= s < SEED_LIMIT for s in seeds)
    assert min(seeds) > 4059 and max(seeds) < 1_000_000       # eval 4000-4059, train >=1e6
    with pytest.raises(ValueError):
        generate_hard_scenario("head_on", 0.5, 4000)


def test_orientation_is_a_separate_factor_not_folded_into_difficulty():
    axis = {round(generate_hard_scenario("head_on", 1.0, SEED_BASE + i, orientation="axis").vessels[0].heading, 6)
            for i in range(40)}
    rand = {round(generate_hard_scenario("head_on", 1.0, SEED_BASE + i, orientation="random").vessels[0].heading, 6)
            for i in range(40)}
    assert len(axis) <= 4, "axis mode must reuse the training family's headings"
    assert len(rand) > 30, "random mode must span orientations"
    # difficulty must not change with orientation
    for i in range(10):
        a = realised_geometry(generate_hard_scenario("crossing", 0.6, SEED_BASE + i, orientation="axis"))
        b = realised_geometry(generate_hard_scenario("crossing", 0.6, SEED_BASE + i, orientation="random"))
        assert a["cpa"] == pytest.approx(b["cpa"], abs=1e-6)
        assert a["tcpa"] == pytest.approx(b["tcpa"], abs=1e-6)


def test_injected_scenario_is_used_verbatim_and_leaves_the_env_untouched():
    env = MultiShipEnv(n_ships=2, max_steps=150, goal_radius=8.0)
    scen = generate_hard_scenario("crossing", 0.8, SEED_BASE + 3)
    env.reset(seed=0, options={"scenario": scen})
    assert env.scenario is scen
    for got, want in zip(env.episode_states["agent_0"][:1], scen.vessels[:1]):
        assert (got.x, got.y, got.heading, got.speed) == (want.x, want.y, want.heading, want.speed)
    # the built-in family is unaffected when no scenario is injected
    env.reset(seed=4002)
    assert env.scenario.kind == generate_scenario("head_on", 2, np.random.default_rng(4002)).kind


def test_training_family_is_axis_aligned_which_is_why_orientation_is_a_real_shift():
    # Own heading (the world orientation the egocentric policy is trained under)
    # stays on the four axes, so a random world orientation at eval remains a
    # genuine distribution shift. The *relative* geometry (target heading,
    # approach angle, speed) now varies continuously within each encounter -- that
    # is the intended diversity, and it is checked separately below.
    own_heads = set()
    target_heads = set()
    for s in range(4000, 4060):
        sc = generate_scenario(("crossing", "overtaking", "head_on")[s % 3], 2, np.random.default_rng(s))
        own_heads.add(round(sc.vessels[0].heading, 6))
        target_heads.add(round(sc.vessels[1].heading, 6))
    assert own_heads <= {round(h, 6) for h in (0.0, math.pi / 2.0, math.pi, -math.pi / 2.0)}, own_heads
    assert len(target_heads) > 4, "target headings should vary continuously within an encounter"
