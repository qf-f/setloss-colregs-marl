import torch

from egmappo.env.multiship_env import MultiShipEnv
from egmappo.eval import evaluator


class _StraightActor(torch.nn.Module):
    def forward(self, observations):
        logits = torch.zeros((observations.shape[0], 5), dtype=torch.float32)
        logits[:, 2] = 1.0
        return logits


class _StraightAlgorithm:
    actor = _StraightActor()
    device = "cpu"


def test_evaluator_applies_initial_distance_scale_to_held_out_environment(monkeypatch):
    observed_scales = []

    class TrackingEnv(MultiShipEnv):
        def __init__(self, *args, **kwargs):
            observed_scales.append(kwargs.get("initial_distance_scale"))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(evaluator, "MultiShipEnv", TrackingEnv)
    evaluator.evaluate_policy(
        _StraightAlgorithm(),
        [2000],
        n_ships=2,
        goal_radius=8.0,
        max_steps=1,
        initial_distance_scale=0.75,
    )
    assert observed_scales == [0.75]


def test_evaluator_reports_realized_encounter_subgroups():
    result = evaluator.evaluate_policy(
        _StraightAlgorithm(),
        [3000, 3001, 3002],
        n_ships=2,
        max_steps=1,
    )

    assert [episode["encounter_type"] for episode in result["episodes"]] == [
        "head_on",
        "crossing",
        "overtaking",
    ]
    assert set(result["by_encounter"]) == {"head_on", "crossing", "overtaking"}
    assert sum(group["count"] for group in result["by_encounter"].values()) == 3
    for encounter_type, group in result["by_encounter"].items():
        episode = next(
            item for item in result["episodes"] if item["encounter_type"] == encounter_type
        )
        assert group == {
            "count": 1,
            "success_rate": float(episode["success"]),
            "collision_rate": float(episode["collision"]),
            "compliance_mean": episode["compliance"],
            "rule_adherence_rate": float(episode["rule_adherent"]),
            "compliant_success_rate": float(episode["compliant_success"]),
        }
