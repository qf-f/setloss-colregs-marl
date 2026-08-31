"""Planar ship kinematics using one repository-wide angle convention.

World x points east and y points north. Heading is measured counter-clockwise
from +x in radians and normalized to (-pi, pi]. Positive yaw rate turns to
port; negative yaw rate turns to starboard. Therefore actions 3 and 4 are the
starboard actions and must decrease heading.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


HARD_PORT = 0
PORT = 1
STRAIGHT = 2
STARBOARD = 3
HARD_STARBOARD = 4
N_ACTIONS = 5


@dataclass(frozen=True)
class VesselState:
    x: float
    y: float
    heading: float
    speed: float
    yaw_rate: float = 0.0


def wrap_to_pi(angle: float) -> float:
    """Normalize an angle to the canonical interval (-pi, pi]."""
    wrapped = (float(angle) + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if wrapped <= -math.pi else wrapped


def action_to_yaw_rate(action: int, r_max: float = 0.10) -> float:
    if action not in range(N_ACTIONS):
        raise ValueError(f"action must be in [0, 4], got {action}")
    return (1.0, 0.5, 0.0, -0.5, -1.0)[action] * float(r_max)


def step_kinematics(
    state: VesselState,
    action: int,
    *,
    dt: float = 1.0,
    r_max: float = 0.10,
    yaw_time_constant: float = 5.0,
) -> VesselState:
    """Advance immutable vessel state with a semi-implicit Euler step."""
    if dt <= 0.0 or yaw_time_constant <= 0.0 or r_max <= 0.0:
        raise ValueError("dt, yaw_time_constant, and r_max must be positive")
    command = action_to_yaw_rate(action, r_max)
    yaw_rate = state.yaw_rate + (command - state.yaw_rate) * dt / yaw_time_constant
    yaw_rate = max(-r_max, min(r_max, yaw_rate))
    heading = wrap_to_pi(state.heading + yaw_rate * dt)
    x = state.x + state.speed * math.cos(heading) * dt
    y = state.y + state.speed * math.sin(heading) * dt
    return VesselState(x=x, y=y, heading=heading, speed=state.speed, yaw_rate=yaw_rate)
