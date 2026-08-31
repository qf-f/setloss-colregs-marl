"""Regression tests locking in the scenario-diversity fix.

Before this fix, ``generate_scenario`` produced one fixed geometry per encounter
class plus a small translation jitter, so 60 evaluation seeds were really 3
geometries and success collapsed onto multiples of 1/3 (effective sample size 3).
These tests fail loudly if that low-resolution regime ever returns.
"""
import math

import numpy as np
import pytest

from egmappo.env.colregs import classify_encounter
from egmappo.env.scenarios import generate_scenario

KINDS = ("head_on", "crossing", "overtaking")
EVAL_SEEDS = range(4000, 4060)


def _cpa_tcpa(scenario):
    a, b = scenario.vessels[:2]
    px, py = b.x - a.x, b.y - a.y
    wx = b.speed * math.cos(b.heading) - a.speed * math.cos(a.heading)
    wy = b.speed * math.sin(b.heading) - a.speed * math.sin(a.heading)
    w2 = wx * wx + wy * wy
    t = -(px * wx + py * wy) / w2
    return math.hypot(px + wx * t, py + wy * t), t


@pytest.mark.parametrize("kind", KINDS)
def test_cpa_is_continuous_not_quantized(kind):
    cpas = {round(_cpa_tcpa(generate_scenario(kind, 2, np.random.default_rng(s)))[0], 3)
            for s in EVAL_SEEDS}
    # 60 seeds must yield near-60 distinct CPA values, not ~3.
    assert len(cpas) >= 50


@pytest.mark.parametrize("kind", KINDS)
def test_every_seed_classifies_to_requested_kind(kind):
    bad = 0
    for s in range(4000, 4300):
        first, second = generate_scenario(kind, 2, np.random.default_rng(s)).vessels
        if classify_encounter(first, second).encounter.value != kind:
            bad += 1
    assert bad == 0


@pytest.mark.parametrize("kind", KINDS)
def test_covers_both_safe_and_collision_course(kind):
    # A useful benchmark must contain scenarios where doing nothing is already
    # safe (tests restraint) AND scenarios on a real collision course (tests
    # avoidance). Collision threshold is 2*safety_radius = 4 m.
    cpas = [_cpa_tcpa(generate_scenario(kind, 2, np.random.default_rng(s)))[0] for s in EVAL_SEEDS]
    assert any(c >= 4.0 for c in cpas)
    assert any(c < 4.0 for c in cpas)


@pytest.mark.parametrize("kind", KINDS)
def test_tcpa_within_feasible_band(kind):
    for s in range(4000, 4060):
        _, tcpa = _cpa_tcpa(generate_scenario(kind, 2, np.random.default_rng(s)))
        # Rule 8 / vessel dynamics floor is ~12 s; anything below is physically
        # unsatisfiable. Upper end stays bounded so episodes do not time out.
        assert 12.0 <= tcpa <= 30.0


def test_goals_are_never_degenerate_between_the_pair():
    for kind in KINDS:
        for s in range(4000, 4060):
            a, b = generate_scenario(kind, 2, np.random.default_rng(s)).vessels[:2]
            assert (a.goal_x, a.goal_y) != (b.goal_x, b.goal_y)
