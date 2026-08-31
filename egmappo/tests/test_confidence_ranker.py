from __future__ import annotations

import numpy as np
import pytest
import torch

from egmappo.env.colregs import EncounterType
from egmappo.env.kinematics import HARD_STARBOARD, STARBOARD, VesselState
from egmappo.expert.confidence_ranker import (
    ActionProjection,
    ConfidenceRanker,
    ProjectionSpec,
    RankNetwork,
    build_rank_features,
    compare_starboard_actions,
    offline_scenario_grid,
    project_candidate_action,
    save_rank_artifact,
    _passing_geometry,
)


def projection(
    action: int,
    *,
    minimum_separation: float,
    passing_ok: bool | None,
    cumulative_reward: float,
) -> ActionProjection:
    return ActionProjection(
        action=action,
        minimum_separation=minimum_separation,
        separation_ok=minimum_separation >= 6.0,
        passing_ok=passing_ok,
        clipped_clearance=min(minimum_separation, 12.0),
        cumulative_reward=cumulative_reward,
    )


def test_offline_scenario_domains_are_unique_and_disjoint_from_frozen_evaluations() -> None:
    train = offline_scenario_grid(600_000, per_cell=2)
    calibration = offline_scenario_grid(700_000, per_cell=2)
    test = offline_scenario_grid(800_000, per_cell=2)

    train_ids = {row.scenario_seed for row in train}
    calibration_ids = {row.scenario_seed for row in calibration}
    test_ids = {row.scenario_seed for row in test}

    assert len(train) == 72
    assert len(train_ids) == len(train)
    assert train_ids.isdisjoint(calibration_ids)
    assert train_ids.isdisjoint(test_ids)
    assert calibration_ids.isdisjoint(test_ids)
    assert all(seed not in range(4_000, 4_060) for seed in train_ids | calibration_ids | test_ids)
    assert all(not 500_000 <= seed < 600_000 for seed in train_ids | calibration_ids | test_ids)


def test_offline_grid_item_offset_quarantines_an_opened_test_subdomain() -> None:
    opened = offline_scenario_grid(800_000, per_cell=10)
    frozen = offline_scenario_grid(800_000, per_cell=10, item_offset=100)

    opened_ids = {row.scenario_seed for row in opened}
    frozen_ids = {row.scenario_seed for row in frozen}
    assert opened_ids.isdisjoint(frozen_ids)
    assert all(800_000 <= seed < 900_000 for seed in frozen_ids)


def test_teacher_abstains_when_safety_and_passing_geometry_conflict() -> None:
    soft = projection(
        STARBOARD,
        minimum_separation=8.0,
        passing_ok=False,
        cumulative_reward=1.0,
    )
    hard = projection(
        HARD_STARBOARD,
        minimum_separation=5.0,
        passing_ok=True,
        cumulative_reward=0.0,
    )

    target = compare_starboard_actions(soft, hard)

    assert target.preferred_action is None
    assert target.reason == "qualitative_conflict"
    assert target.safety_critical


def test_teacher_uses_capped_clearance_before_existing_reward() -> None:
    soft = projection(
        STARBOARD,
        minimum_separation=7.0,
        passing_ok=True,
        cumulative_reward=10.0,
    )
    hard = projection(
        HARD_STARBOARD,
        minimum_separation=11.0,
        passing_ok=True,
        cumulative_reward=0.0,
    )

    target = compare_starboard_actions(soft, hard)

    assert target.preferred_action == HARD_STARBOARD
    assert target.reason == "clipped_clearance"


def test_teacher_uses_reward_only_after_both_clearances_saturate() -> None:
    soft = projection(
        STARBOARD,
        minimum_separation=30.0,
        passing_ok=None,
        cumulative_reward=2.0,
    )
    hard = projection(
        HARD_STARBOARD,
        minimum_separation=40.0,
        passing_ok=None,
        cumulative_reward=1.0,
    )

    target = compare_starboard_actions(soft, hard)

    assert target.preferred_action == STARBOARD
    assert target.reason == "base_reward"


def test_rank_features_contain_only_observation_and_encounter_one_hot() -> None:
    observation = np.arange(15, dtype=np.float32)

    features = build_rank_features(observation, EncounterType.CROSSING)

    np.testing.assert_array_equal(features[:15], observation)
    np.testing.assert_array_equal(features[15:], np.asarray([0.0, 1.0, 0.0], dtype=np.float32))
    assert features.shape == (18,)


def test_rank_features_reject_non_two_ship_observations() -> None:
    with pytest.raises(ValueError, match="15"):
        build_rank_features(np.zeros(24, dtype=np.float32), EncounterType.HEAD_ON)


def test_counterfactual_projection_prefers_soft_when_both_clearances_saturate() -> None:
    own = VesselState(x=0.0, y=0.0, heading=0.0, speed=5.0)
    target = VesselState(x=100.0, y=100.0, heading=0.0, speed=5.0)
    spec = ProjectionSpec(goal=(1000.0, 0.0))

    soft = project_candidate_action(
        own, target, action=STARBOARD, encounter=EncounterType.CROSSING, spec=spec
    )
    hard = project_candidate_action(
        own, target, action=HARD_STARBOARD, encounter=EncounterType.CROSSING, spec=spec
    )
    decision = compare_starboard_actions(soft, hard)

    assert soft.clipped_clearance == 12.0
    assert hard.clipped_clearance == 12.0
    assert soft.passing_ok is hard.passing_ok
    assert soft.cumulative_reward > hard.cumulative_reward
    assert decision.preferred_action == STARBOARD


@pytest.mark.parametrize(
    ("encounter", "own_states", "target_states"),
    [
        (
            EncounterType.CROSSING,
            [
                VesselState(0.0, 0.1, -np.pi / 2.0, 1.0),
                VesselState(-1.0, -0.1, -np.pi / 2.0, 1.0),
            ],
            [VesselState(0.0, 0.0, 0.0, 0.0)] * 2,
        ),
        (
            EncounterType.HEAD_ON,
            [
                VesselState(-0.1, 0.0, 0.0, 1.0),
                VesselState(0.1, -1.0, 0.0, 1.0),
            ],
            [VesselState(0.0, 0.0, 0.0, 0.0)] * 2,
        ),
    ],
)
def test_passing_geometry_uses_first_post_cpa_state_even_when_pre_cpa_is_closer(
    encounter: EncounterType,
    own_states: list[VesselState],
    target_states: list[VesselState],
) -> None:
    assert np.hypot(own_states[0].x, own_states[0].y) < np.hypot(
        own_states[1].x, own_states[1].y
    )

    assert _passing_geometry(encounter, own_states, target_states) is True


def test_confidence_ranker_loads_verified_artifact_and_returns_pairwise_prediction(tmp_path) -> None:
    model = RankNetwork("linear")
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.fill_(float(np.log(9.0)))
    artifact = tmp_path / "ranker.pt"
    digest = save_rank_artifact(
        artifact,
        model=model,
        feature_mean=np.zeros(18, dtype=np.float32),
        feature_scale=np.ones(18, dtype=np.float32),
        temperature=1.0,
        confidence_threshold=0.8,
        metadata={"split": "calibration"},
    )

    ranker = ConfidenceRanker.from_artifact(artifact, expected_sha256=digest)
    prediction = ranker.predict(np.zeros(15, dtype=np.float32), EncounterType.CROSSING)

    assert prediction.preferred_action == HARD_STARBOARD
    assert prediction.preferred_probability == pytest.approx(0.9, abs=1e-6)
    assert prediction.confidence == pytest.approx(0.8, abs=1e-6)
    assert prediction.active


def test_confidence_ranker_rejects_artifact_hash_mismatch(tmp_path) -> None:
    model = RankNetwork("linear")
    artifact = tmp_path / "ranker.pt"
    save_rank_artifact(
        artifact,
        model=model,
        feature_mean=np.zeros(18, dtype=np.float32),
        feature_scale=np.ones(18, dtype=np.float32),
        temperature=1.0,
        confidence_threshold=0.8,
        metadata={},
    )

    with pytest.raises(ValueError, match="SHA-256"):
        ConfidenceRanker.from_artifact(artifact, expected_sha256="0" * 64)
