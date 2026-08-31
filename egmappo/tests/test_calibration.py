import json
import sys

from scripts import calibrate
from scripts.calibrate import calibrate_expert


def test_expert_calibration_uses_and_records_initial_distance_scale():
    result = calibrate_expert(
        [2000],
        n_ships=2,
        max_steps=150,
        goal_radius=8.0,
        initial_distance_scale=0.75,
    )
    assert result["initial_distance_scale"] == 0.75


def test_expert_calibration_cli_passes_environment_parameters(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "calibrate.py",
            "--mode",
            "expert",
            "--seeds",
            "2000",
            "--max-steps",
            "150",
            "--goal-radius",
            "8",
            "--initial-distance-scale",
            "0.75",
        ],
    )
    calibrate.main()
    result = json.loads(capsys.readouterr().out)
    assert result["max_steps"] == 150
    assert result["goal_radius"] == 8.0
    assert result["initial_distance_scale"] == 0.75
