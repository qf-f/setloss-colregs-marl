from __future__ import annotations

import math

from egmappo.env.kinematics import VesselState
from scripts.diagnostic_reproduction import (
    ACTION_NAMES,
    checkpoint_filename,
    geometry_record,
    serialize_state,
)


def test_serialize_state_preserves_simulator_replay_fields() -> None:
    state = VesselState(1.25, -2.5, 0.75, 5.0, -0.04)

    assert serialize_state(state) == {
        "x": 1.25,
        "y": -2.5,
        "heading": 0.75,
        "speed": 5.0,
        "yaw_rate": -0.04,
    }


def test_geometry_record_reports_cpa_tcpa_and_separation() -> None:
    own = VesselState(0.0, 0.0, 0.0, 5.0)
    target = VesselState(20.0, 10.0, math.pi, 5.0)

    geometry = geometry_record(own, target)

    assert set(("cpa", "tcpa", "separation")) <= set(geometry)
    assert geometry["tcpa"] > 0.0
    assert geometry["separation"] == math.hypot(20.0, 10.0)
    assert ACTION_NAMES == {
        0: "HARD_PORT",
        1: "PORT",
        2: "STRAIGHT",
        3: "SOFT_STBD",
        4: "HARD_STBD",
    }


def test_checkpoint_filename_uses_requested_seed() -> None:
    assert checkpoint_filename("mappo", 52) == "mappo_seed52.pt"
    assert checkpoint_filename("c7", 53) == "egv3_seed53.pt"
