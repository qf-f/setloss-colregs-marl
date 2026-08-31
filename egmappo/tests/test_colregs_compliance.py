"""Hand-built acceptance scenarios for the COLREGs compliance specification.

These five cases are written BEFORE the evaluator uses the new metric. They
encode what "compliant navigation" must mean, so that a policy cannot obtain
credit by turning away and never coming back -- the failure mode that made the
previous `compliance` metric report 1.0 for episodes with success = 0.
"""
from __future__ import annotations
import math
import pytest

from egmappo.env.kinematics import VesselState
from egmappo.eval.colregs_compliance import (
    EpisodeRecord, RuleAdherenceSpec, assess_episode,
)

SPEED = 5.0
SPEC = RuleAdherenceSpec()


def _leg(state, heading, n, speed=SPEED):
    """Straight leg at a fixed heading."""
    out = []
    x, y = state
    for _ in range(n):
        x += speed * math.cos(heading)
        y += speed * math.sin(heading)
        out.append(VesselState(x, y, heading, speed, 0.0))
    return out


def _head_on(own_legs, target_legs, own_goal, target_goal):
    n = min(len(own_legs), len(target_legs))
    return EpisodeRecord(
        encounter="head_on",
        states={"agent_0": own_legs[:n], "agent_1": target_legs[:n]},
        goals={"agent_0": own_goal, "agent_1": target_goal},
        goal_radius=8.0,
        collided=False,
    )


def _straight_pair(own_hdg_seq, target_hdg_seq, own_start=(-60.0, 0.0), target_start=(60.0, 0.0)):
    own, tgt = [], []
    s = own_start
    for hdg, n in own_hdg_seq:
        seg = _leg(s, hdg, n); own += seg; s = (seg[-1].x, seg[-1].y)
    s = target_start
    for hdg, n in target_hdg_seq:
        seg = _leg(s, hdg, n); tgt += seg; s = (seg[-1].x, seg[-1].y)
    return own, tgt


# ---------------------------------------------------------------- case 1 PASS
def test_case1_correct_starboard_safe_pass_reaches_goal_is_compliant():
    """Both alter to starboard, pass port-to-port, then resume to their goals."""
    stb, back = -0.55, 0.55
    own, tgt = _straight_pair(
        [(0.0, 2), (stb, 6), (0.0, 4), (back, 6), (0.0, 12)],
        [(math.pi, 2), (math.pi + stb, 6), (math.pi, 4), (math.pi + back, 6), (math.pi, 12)],
    )
    rec = _head_on(own, tgt, own_goal=(90.0, 0.0), target_goal=(-90.0, 0.0))
    r = assess_episode(rec, SPEC)
    assert r.min_separation >= SPEC.d_safe, r
    assert r.manoeuvre_correct, r.reasons
    assert r.passing_side_correct, r.reasons
    assert r.resumed_to_goal, r.reasons
    assert r.rule_adherent is True, r.reasons


# ---------------------------------------------------------------- case 2 FAIL
def test_case2_no_manoeuvre_but_lucky_miss_is_not_adherent():
    """Both hold course; a lateral offset makes them miss. No rule action taken."""
    own, tgt = _straight_pair([(0.0, 28)], [(math.pi, 28)],
                              own_start=(-60.0, 4.0), target_start=(60.0, -4.0))
    rec = _head_on(own, tgt, own_goal=(90.0, 4.0), target_goal=(-90.0, -4.0))
    r = assess_episode(rec, SPEC)
    assert r.collision_free
    assert not r.manoeuvre_correct, r.reasons
    assert r.rule_adherent is False
    assert "no_starboard_manoeuvre" in r.reasons


# ---------------------------------------------------------------- case 3 FAIL
def test_case3_starboard_then_flee_forever_is_not_adherent():
    """The exact seed51/52 failure mode: turn away and never return to the goal."""
    own, tgt = _straight_pair(
        [(0.0, 3), (-0.35, 40)],                      # timely starboard, never comes back
        [(math.pi, 3), (math.pi - 0.35, 40)],
    )
    rec = _head_on(own, tgt, own_goal=(90.0, 0.0), target_goal=(-90.0, 0.0))
    r = assess_episode(rec, SPEC)
    assert r.collision_free
    assert r.min_separation >= SPEC.d_safe
    # everything about the avoidance itself is fine ...
    assert r.manoeuvre_correct, r.reasons
    assert r.separation_ok, r.reasons
    # ... it fails purely because it never comes back. This is the seed51/52 mode.
    assert not r.resumed_to_goal, r.reasons
    assert r.rule_adherent is False, r.reasons
    assert "did_not_resume_to_goal" in r.reasons


# ---------------------------------------------------------------- case 4 FAIL
def test_case4_correct_avoidance_but_still_collides_is_not_adherent():
    own, tgt = _straight_pair(
        [(0.0, 8), (-0.12, 20)],                      # token starboard, far too small
        [(math.pi, 8), (math.pi - 0.12, 20)],
    )
    rec = _head_on(own, tgt, own_goal=(90.0, 0.0), target_goal=(-90.0, 0.0))
    rec = EpisodeRecord(**{**rec.__dict__, "collided": True})
    r = assess_episode(rec, SPEC)
    assert not r.collision_free
    assert r.rule_adherent is False, r.reasons
    assert "collision" in r.reasons


# ---------------------------------------------------------------- case 5 FAIL
def test_case5_safe_arrival_but_port_turn_violates_head_on_rule():
    """Reaches the goal safely, but alters to PORT in a head-on: Rule 14 violation."""
    port, back = 0.55, -0.55
    own, tgt = _straight_pair(
        [(0.0, 2), (port, 6), (0.0, 4), (back, 6), (0.0, 12)],
        [(math.pi, 2), (math.pi + port, 6), (math.pi, 4), (math.pi + back, 6), (math.pi, 12)],
    )
    rec = _head_on(own, tgt, own_goal=(90.0, 0.0), target_goal=(-90.0, 0.0))
    r = assess_episode(rec, SPEC)
    assert r.collision_free
    assert r.min_separation >= SPEC.d_safe, r
    assert r.rule_adherent is False, r.reasons
    # Rule 14 requires a port-to-port pass; a port alteration produces the opposite.
    assert "not_port_to_port" in r.reasons


# ------------------------------------------------- compliant success algebra
@pytest.mark.parametrize("succ,free,adh,expected", [
    (True, True, True, True),
    (False, True, True, False),
    (True, False, True, False),
    (True, True, False, False),
])
def test_compliant_success_is_the_conjunction(succ, free, adh, expected):
    from egmappo.eval.colregs_compliance import compliant_success
    assert compliant_success(succ, free, adh) is expected
