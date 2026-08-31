"""COLREG encounter classification and trajectory-only geometry helpers.

This module must remain independent of ``egmappo.expert``. It classifies
encounters and evaluates outcome geometry; it never emits expert actions.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Protocol

from .kinematics import wrap_to_pi


class VesselLike(Protocol):
    x: float
    y: float
    heading: float
    speed: float


class EncounterType(str, Enum):
    OVERTAKING = "overtaking"
    HEAD_ON = "head_on"
    CROSSING = "crossing"
    UNDEFINED = "undefined"


class Obligation(str, Enum):
    GIVE_WAY = "give_way"
    STAND_ON = "stand_on"
    NONE = "none"


@dataclass(frozen=True)
class Encounter:
    encounter: EncounterType
    obligation: Obligation


def relative_bearing(own: VesselLike, target: VesselLike) -> float:
    absolute = math.atan2(target.y - own.y, target.x - own.x)
    return wrap_to_pi(absolute - own.heading)


def heading_difference(first: VesselLike, second: VesselLike) -> float:
    return abs(wrap_to_pi(second.heading - first.heading))


def _is_overtaking(overtaker: VesselLike, target: VesselLike, abaft_deg: float) -> bool:
    target_view = abs(relative_bearing(target, overtaker))
    same_course = heading_difference(overtaker, target) < math.radians(45.0)
    behind = target_view > math.radians(90.0 + abaft_deg)
    return behind and same_course and overtaker.speed > target.speed


def classify_encounter(
    own: VesselLike,
    target: VesselLike,
    *,
    head_on_deg: float = 13.0,
    crossing_aft_deg: float = 112.5,
    overtaking_abaft_deg: float = 22.5,
) -> Encounter:
    """Classify in fixed priority order: overtaking, head-on, crossing."""
    if _is_overtaking(own, target, overtaking_abaft_deg):
        return Encounter(EncounterType.OVERTAKING, Obligation.GIVE_WAY)
    if _is_overtaking(target, own, overtaking_abaft_deg):
        return Encounter(EncounterType.OVERTAKING, Obligation.STAND_ON)

    own_bearing = relative_bearing(own, target)
    target_bearing = relative_bearing(target, own)
    head_on_limit = math.radians(head_on_deg)
    reciprocal = abs(heading_difference(own, target) - math.pi) < head_on_limit
    if reciprocal and abs(own_bearing) < head_on_limit and abs(target_bearing) < head_on_limit:
        return Encounter(EncounterType.HEAD_ON, Obligation.GIVE_WAY)

    aft_limit = math.radians(crossing_aft_deg)
    if -aft_limit < own_bearing < 0.0:
        return Encounter(EncounterType.CROSSING, Obligation.GIVE_WAY)
    if 0.0 < own_bearing < aft_limit:
        return Encounter(EncounterType.CROSSING, Obligation.STAND_ON)
    return Encounter(EncounterType.UNDEFINED, Obligation.NONE)
