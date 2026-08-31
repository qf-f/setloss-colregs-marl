import math

import pytest

from egmappo.env.colregs import EncounterType, Obligation, classify_encounter, relative_bearing
from egmappo.env.scenarios import VesselSpec


def vessel(x, y, heading, speed=5.0):
    return VesselSpec(x=x, y=y, heading=heading, speed=speed, goal_x=x + 100.0, goal_y=y)


def test_relative_bearing_is_negative_on_starboard():
    own = vessel(0.0, 0.0, 0.0)
    target = vessel(10.0, -10.0, 0.0)
    assert relative_bearing(own, target) == pytest.approx(-math.pi / 4)


def test_overtaking_has_priority_over_other_sector_rules():
    target = vessel(0.0, 0.0, 0.0, speed=4.0)
    overtaker = vessel(-20.0, 0.0, 0.0, speed=6.0)
    result = classify_encounter(overtaker, target)
    assert result.encounter is EncounterType.OVERTAKING
    assert result.obligation is Obligation.GIVE_WAY


def test_undefined_geometry_has_no_obligation():
    own = vessel(0.0, 0.0, 0.0)
    target = vessel(-10.0, -10.0, math.pi / 4)
    result = classify_encounter(own, target)
    assert result.encounter is EncounterType.UNDEFINED
    assert result.obligation is Obligation.NONE
