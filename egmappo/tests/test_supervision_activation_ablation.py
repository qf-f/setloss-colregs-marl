from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from egmappo.env.hard_scenarios import generate_hard_scenario
from egmappo.env.multiship_env import MultiShipEnv
from egmappo.env.kinematics import VesselState
from scripts.supervision_activation_ablation import (
    ARM_SPECS,
    aggregate_mechanism_rows,
    episode_mechanism,
    give_way_pairs,
    paired_factorial_contrasts,
    validate_factorial_design,
)


def _state(x: float, heading_deg: float, yaw_rate: float = 0.0) -> VesselState:
    return VesselState(
        x=x,
        y=0.0,
        heading=math.radians(heading_deg),
        speed=5.0,
        yaw_rate=yaw_rate,
    )


def test_factorial_design_contains_each_target_activation_cell_once() -> None:
    cells = validate_factorial_design(ARM_SPECS)

    assert cells == {
        ("point", "full"),
        ("point", "abstain"),
        ("set", "full"),
        ("set", "abstain"),
    }


def test_factorial_design_rejects_a_missing_cell() -> None:
    with pytest.raises(ValueError, match="missing factorial cells"):
        validate_factorial_design(ARM_SPECS[:-1])


def test_set_full_config_changes_only_overtaking_activation_metadata() -> None:
    project_root = Path(__file__).resolve().parents[1]
    abstain = yaml.safe_load(
        (project_root / "configs/setloss_confirm5.yaml").read_text(encoding="utf-8")
    )
    full = yaml.safe_load(
        (project_root / "configs/setloss_full5.yaml").read_text(encoding="utf-8")
    )

    assert full["expert"].pop("set_overtaking_actions") == [3, 4]
    for key in ("supplementary_method", "ablation", "factorial_cell"):
        full["experiment"].pop(key)
    assert full == abstain


def test_analysis_script_help_runs_as_a_direct_file() -> None:
    project_root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, str(project_root / "scripts/supervision_activation_ablation.py"), "--help"],
        cwd=project_root.parent,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "--per-cell" in completed.stdout


def test_episode_mechanism_uses_only_pre_cpa_risk_actions() -> None:
    states = {
        "agent_0": [
            _state(0.0, 0.0),
            _state(5.0, -3.0, -0.03),
            _state(10.0, -9.0, -0.07),
            _state(15.0, -14.0, -0.08),
            _state(20.0, -8.0, 0.03),
        ],
        "agent_1": [
            _state(30.0, 180.0),
            _state(25.0, 180.0),
            _state(20.0, 180.0),
            _state(15.0, 180.0),
            _state(10.0, 180.0),
        ],
    }
    actions = [
        {"agent_0": 3, "agent_1": 2},
        {"agent_0": 4, "agent_1": 2},
        {"agent_0": 4, "agent_1": 2},
        {"agent_0": 0, "agent_1": 2},
    ]

    result = episode_mechanism(
        states,
        actions,
        encounter="head_on",
        own_agent="agent_0",
        target_agent="agent_1",
    )

    assert result["risk_action_counts"] == [0, 0, 0, 1, 2]
    assert result["risk_action_steps"] == 3
    assert result["soft_starboard_fraction"] == pytest.approx(1 / 3)
    assert result["hard_starboard_fraction"] == pytest.approx(2 / 3)
    assert result["starboard_fraction"] == pytest.approx(1.0)
    assert result["mean_commanded_starboard_rate"] == pytest.approx(1 / 12)
    assert result["max_starboard_alteration_deg"] == pytest.approx(14.0)
    assert result["peak_starboard_yaw_rate"] == pytest.approx(0.08)


def test_episode_mechanism_marks_missing_risk_window() -> None:
    states = {
        "agent_0": [_state(0.0, 0.0), _state(5.0, 0.0)],
        "agent_1": [_state(0.0, 90.0), _state(0.0, 90.0)],
    }

    result = episode_mechanism(
        states,
        [{"agent_0": 2, "agent_1": 2}],
        encounter="crossing",
        own_agent="agent_0",
        target_agent="agent_1",
    )

    assert result["risk_window_present"] is False
    assert result["risk_action_steps"] == 0
    assert result["risk_action_counts"] == [0, 0, 0, 0, 0]


@pytest.mark.parametrize(
    ("encounter", "expected_pairs"),
    (("head_on", 2), ("crossing", 1), ("overtaking", 1)),
)
def test_give_way_pairs_follow_initial_colregs_roles(
    encounter: str, expected_pairs: int
) -> None:
    env = MultiShipEnv(n_ships=2)
    scenario = generate_hard_scenario(encounter, 0.4, 500123, orientation="axis")
    env.reset(seed=0, options={"scenario": scenario})

    assert len(give_way_pairs(env.episode_states)) == expected_pairs


def test_mechanism_aggregation_weights_actions_but_not_episode_alterations() -> None:
    rows = [
        {
            "risk_window_present": True,
            "risk_action_counts": [0, 0, 0, 1, 1],
            "risk_action_steps": 2,
            "max_starboard_alteration_deg": 10.0,
            "peak_starboard_yaw_rate": 0.05,
        },
        {
            "risk_window_present": True,
            "risk_action_counts": [0, 0, 2, 1, 0],
            "risk_action_steps": 3,
            "max_starboard_alteration_deg": 20.0,
            "peak_starboard_yaw_rate": 0.10,
        },
    ]

    result = aggregate_mechanism_rows(rows)

    assert result["risk_action_counts"] == [0, 0, 2, 2, 1]
    assert result["soft_starboard_fraction"] == pytest.approx(0.4)
    assert result["hard_starboard_fraction"] == pytest.approx(0.2)
    assert result["hard_share_among_starboard"] == pytest.approx(1 / 3)
    assert result["max_starboard_alteration_deg"] == pytest.approx(15.0)
    assert result["peak_starboard_yaw_rate"] == pytest.approx(0.075)


def test_paired_factorial_contrasts_include_difference_in_differences() -> None:
    rows = []
    values = {
        "point_full": (1.0, 2.0),
        "point_abstain": (2.0, 4.0),
        "set_full": (4.0, 8.0),
        "set_abstain": (3.0, 6.0),
    }
    for arm, per_seed in values.items():
        for seed, value in zip((21, 22), per_seed):
            rows.append({"arm": arm, "seed": seed, "auc": value})

    contrasts = paired_factorial_contrasts(
        rows, metrics=("auc",), seeds=(21, 22), bootstrap_resamples=100
    )
    by_name = {row["contrast"]: row for row in contrasts}

    assert by_name["set-point | full"]["mean_delta"] == pytest.approx(4.5)
    assert by_name["set-point | abstain"]["mean_delta"] == pytest.approx(1.5)
    assert by_name["full-abstain | point"]["mean_delta"] == pytest.approx(-1.5)
    assert by_name["full-abstain | set"]["mean_delta"] == pytest.approx(1.5)
    assert by_name["target x activation interaction"]["mean_delta"] == pytest.approx(3.0)
