import math

import pytest

from egmappo.env.kinematics import (
    HARD_PORT,
    HARD_STARBOARD,
    STRAIGHT,
    VesselState,
    action_to_yaw_rate,
    step_kinematics,
    wrap_to_pi,
)


def test_wrap_to_pi_uses_single_canonical_interval():
    assert wrap_to_pi(3 * math.pi) == pytest.approx(math.pi)
    assert wrap_to_pi(-3 * math.pi) == pytest.approx(math.pi)
    assert -math.pi < wrap_to_pi(20.0) <= math.pi


def test_starboard_actions_are_negative_yaw_rates():
    assert action_to_yaw_rate(HARD_STARBOARD, r_max=0.1) == pytest.approx(-0.1)
    assert action_to_yaw_rate(HARD_PORT, r_max=0.1) == pytest.approx(0.1)
    assert action_to_yaw_rate(STRAIGHT, r_max=0.1) == 0.0


def test_hard_starboard_monotonically_decreases_heading_and_limits_rate():
    state = VesselState(x=0.0, y=0.0, heading=0.0, speed=5.0, yaw_rate=0.0)
    headings = []
    for _ in range(20):
        state = step_kinematics(state, HARD_STARBOARD, dt=1.0, r_max=0.1, yaw_time_constant=5.0)
        headings.append(state.heading)
        assert abs(state.yaw_rate) <= 0.1
    assert all(next_h < h for h, next_h in zip([0.0] + headings[:-1], headings))


def test_step_kinematics_is_pure_and_reproducible():
    state = VesselState(x=1.0, y=2.0, heading=0.3, speed=5.0, yaw_rate=0.01)
    first = step_kinematics(state, HARD_PORT)
    second = step_kinematics(state, HARD_PORT)
    assert first == second
    assert state == VesselState(x=1.0, y=2.0, heading=0.3, speed=5.0, yaw_rate=0.01)
