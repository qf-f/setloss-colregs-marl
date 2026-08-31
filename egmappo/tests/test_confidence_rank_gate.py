from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import scripts.confidence_rank_gate as gate_module

from egmappo.env.colregs import EncounterType
from egmappo.env.hard_scenarios import generate_offline_scenario
from egmappo.env.kinematics import HARD_STARBOARD, STARBOARD
from egmappo.env.multiship_env import MultiShipEnv
from egmappo.expert.confidence_ranker import ActionProjection
from egmappo.expert.rule_expert import RuleExpert
from scripts.confidence_rank_gate import (
    DatasetArrays,
    _evaluate_test,
    _scenario_grid_payload,
    _validate_dataset_rows,
    assert_dataset_domain_openable,
    build_dataset_record,
    calibration_temperature,
    dataset_cache_contract,
    classification_metrics,
    dataset_arrays,
    fit_rank_network,
    offline_gate_verdict,
    predict_logits,
    replay_scenario_records,
    select_confidence_threshold,
    train_partition,
    validate_dataset_cache,
    validate_final_bundle,
)


def _projection(action: int, minimum_separation: float, reward: float) -> ActionProjection:
    return ActionProjection(
        action=action,
        minimum_separation=minimum_separation,
        separation_ok=minimum_separation >= 6.0,
        passing_ok=True,
        clipped_clearance=min(minimum_separation, 12.0),
        cumulative_reward=reward,
    )


def test_train_partition_keeps_every_scenario_in_one_group() -> None:
    assignments = {seed: train_partition(seed) for seed in range(600_000, 600_100)}

    assert set(assignments.values()) == {"fit", "validation"}
    assert all(train_partition(seed) == partition for seed, partition in assignments.items())
    assert 10 <= list(assignments.values()).count("validation") <= 30


def test_scenario_identity_serializes_string_encounters() -> None:
    from egmappo.expert.confidence_ranker import offline_scenario_grid

    scenario = offline_scenario_grid(600_000, per_cell=1)[0]

    assert _scenario_grid_payload([scenario])[0]["encounter"] == "head_on"


def test_row_validation_allows_observation_encounter_to_change_during_replay() -> None:
    from egmappo.expert.confidence_ranker import offline_scenario_grid

    scenario = offline_scenario_grid(600_000, per_cell=1)[0]
    checkpoint = SimpleNamespace(method="MAPPO", seed=21)
    row = {
        "scenario_seed": scenario.scenario_seed,
        "difficulty": scenario.difficulty,
        "orientation": scenario.orientation,
        "encounter": "crossing",
        "method": "MAPPO",
        "train_seed": 21,
        "features": [0.0] * 18,
        "hard_preferred": True,
        "teacher_reason": "clipped_clearance",
        "safety_critical": False,
        "soft": {},
        "hard": {},
    }

    _validate_dataset_rows([row], [scenario], [checkpoint])


def test_test_domain_requires_a_complete_model_freeze_marker(tmp_path) -> None:
    assert_dataset_domain_openable(tmp_path / "train.jsonl", 600_000)
    assert_dataset_domain_openable(tmp_path / "calibration.jsonl", 700_000)

    with pytest.raises(RuntimeError, match="freeze"):
        assert_dataset_domain_openable(tmp_path / "test_frozen.jsonl", 800_000)

    artifact = tmp_path / "confidence_ranker.pt"
    artifact.write_bytes(b"ranker")
    train = tmp_path / "train.jsonl"
    train.write_text("{}\n", encoding="utf-8")
    calibration = tmp_path / "calibration.jsonl"
    calibration.write_text("{}\n", encoding="utf-8")
    train_identity = tmp_path / "train.jsonl.manifest.json"
    train_identity.write_text("{}\n", encoding="utf-8")
    calibration_identity = tmp_path / "calibration.jsonl.manifest.json"
    calibration_identity.write_text("{}\n", encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text("environment: {}\n", encoding="utf-8")

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    inventory = []
    for index in range(15):
        checkpoint = tmp_path / f"checkpoint_{index}.pt"
        metadata = tmp_path / f"checkpoint_{index}.json"
        checkpoint.write_bytes(f"checkpoint-{index}".encode())
        metadata.write_text(json.dumps({"index": index}), encoding="utf-8")
        inventory.append(
            {
                "method": ("MAPPO", "EG", "SETLOSS")[index % 3],
                "seed": 21 + index // 3,
                "checkpoint": checkpoint.name,
                "checkpoint_sha256": sha(checkpoint),
                "metadata": metadata.name,
                "metadata_sha256": sha(metadata),
            }
        )

    (tmp_path / "model_freeze.json").write_text(
        json.dumps(
            {
                "protocol_version": 2,
                "artifact": artifact.name,
                "artifact_sha256": sha(artifact),
                "config": config.name,
                "config_sha256": sha(config),
                "development_datasets": {
                    "train": {
                        "path": train.name,
                        "sha256": sha(train),
                        "identity_manifest_sha256": sha(train_identity),
                    },
                    "calibration": {
                        "path": calibration.name,
                        "sha256": sha(calibration),
                        "identity_manifest_sha256": sha(calibration_identity),
                    },
                },
                "training_contract": {
                    "architectures": ["linear", "mlp"],
                    "seed": 20260819,
                },
                "checkpoint_inventory": inventory,
                "checkpoint_inventory_sha256": hashlib.sha256(
                    json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest(),
                "source_inventory": [],
                "selected_architecture": "linear",
                "temperature": 1.0,
                "confidence_threshold": 0.8,
            }
        ),
        encoding="utf-8",
    )
    assert_dataset_domain_openable(tmp_path / "test_frozen.jsonl", 800_000)

    artifact.write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="artifact.*SHA-256"):
        assert_dataset_domain_openable(tmp_path / "test_frozen.jsonl", 800_000)


def test_threshold_is_selected_on_maximum_coverage_subject_to_precision() -> None:
    probabilities = np.asarray([0.95, 0.80, 0.60, 0.40])
    labels = np.asarray([1, 1, 0, 0])

    selection = select_confidence_threshold(
        probabilities,
        labels,
        min_precision=0.80,
        min_coverage=0.25,
    )

    assert selection.threshold == pytest.approx(0.80)
    assert selection.precision == 1.0
    assert selection.coverage == 0.5


def test_temperature_calibration_does_not_increase_binary_nll() -> None:
    logits = np.asarray([5.0, -5.0, 2.0, -2.0], dtype=np.float64)
    labels = np.asarray([1.0, 0.0, 0.0, 1.0], dtype=np.float64)

    result = calibration_temperature(logits, labels)

    assert result.temperature > 1.0
    assert result.calibrated_nll <= result.uncalibrated_nll + 1e-10


def test_classification_metrics_reports_balanced_and_safety_critical_accuracy() -> None:
    probabilities = np.asarray([0.9, 0.7, 0.4, 0.1])
    labels = np.asarray([1, 0, 1, 0])
    safety_critical = np.asarray([True, True, False, False])

    metrics = classification_metrics(probabilities, labels, safety_critical)

    assert metrics["accuracy"] == 0.5
    assert metrics["balanced_accuracy"] == 0.5
    assert metrics["safety_critical_accuracy"] == 0.5


def test_empty_subgroup_metrics_are_strict_json_nulls() -> None:
    metrics = classification_metrics(
        np.asarray([], dtype=np.float64),
        np.asarray([], dtype=np.int64),
        np.asarray([], dtype=bool),
    )

    assert metrics["accuracy"] is None
    assert metrics["balanced_accuracy"] is None
    assert metrics["safety_critical_accuracy"] is None
    assert "NaN" not in json.dumps(metrics, allow_nan=False)


def test_offline_gate_requires_every_preregistered_condition() -> None:
    passing = {
        "crossing_balanced_accuracy_ci_low": 0.51,
        "safety_critical_accuracy": 0.81,
        "safety_critical_accuracy_ci_low": 0.71,
        "high_confidence_precision": 0.80,
        "high_confidence_coverage": 0.25,
        "ece": 0.10,
        "crossing_axis_accuracy": 0.60,
        "crossing_random_accuracy": 0.60,
        "head_on_accuracy": 0.80,
    }

    assert offline_gate_verdict(passing) == "OFFLINE_GATE_PASS"
    failing = dict(passing, high_confidence_coverage=0.249)
    assert offline_gate_verdict(failing) == "OFFLINE_GATE_FAIL"


def test_dataset_arrays_read_only_frozen_scorer_features_and_teacher_fields() -> None:
    rows = [
        {
            "features": [float(index) for index in range(18)],
            "hard_preferred": True,
            "safety_critical": False,
            "scenario_seed": 600_001,
            "encounter": "crossing",
            "orientation": "axis",
            "difficulty": 0.4,
            "actual_action": "must-not-be-consumed",
            "eventual_collision": "must-not-be-consumed",
        }
    ]

    arrays = dataset_arrays(rows)

    np.testing.assert_array_equal(arrays.features[0], np.arange(18, dtype=np.float32))
    np.testing.assert_array_equal(arrays.labels, np.asarray([1], dtype=np.int64))
    np.testing.assert_array_equal(arrays.scenario_seeds, np.asarray([600_001]))


def test_dataset_record_exposes_no_policy_action_or_eventual_outcome() -> None:
    row = build_dataset_record(
        observation=np.arange(15, dtype=np.float32),
        encounter=EncounterType.CROSSING,
        scenario_seed=600_001,
        difficulty=0.4,
        orientation="axis",
        method="MAPPO",
        train_seed=21,
        timestep=3,
        agent="agent_0",
        soft=_projection(STARBOARD, 7.0, 1.0),
        hard=_projection(HARD_STARBOARD, 11.0, 0.0),
    )

    assert row["hard_preferred"] is True
    assert row["features"][-3:] == [0.0, 1.0, 0.0]
    assert "actual_action" not in row
    assert "eventual_collision" not in row


def test_real_scenario_replay_emits_only_active_give_way_teacher_rows() -> None:
    environment = MultiShipEnv(n_ships=2)
    scenario = generate_offline_scenario("crossing", 0.6, 600_001, orientation="axis")
    expert = RuleExpert(n_neighbors=1, magnitude_mode="encounter")

    rows = replay_scenario_records(
        environment,
        scenario,
        policy=lambda env: np.asarray([2, 2], dtype=np.int64),
        expert=expert,
        scenario_seed=600_001,
        difficulty=0.6,
        orientation="axis",
        method="MAPPO",
        train_seed=21,
    )

    assert rows
    assert all(row["encounter"] == "crossing" for row in rows)
    assert all(len(row["features"]) == 18 for row in rows)
    assert all("actual_action" not in row for row in rows)


def test_fixed_linear_ranker_learns_a_separable_pairwise_problem() -> None:
    rng = np.random.default_rng(7)
    features = rng.normal(scale=0.02, size=(160, 18)).astype(np.float32)
    labels = (np.arange(160) % 2).astype(np.int64)
    features[:, 0] = np.where(labels == 1, 2.0, -2.0)
    fit = np.arange(160) % 5 != 0

    model = fit_rank_network(
        "linear",
        features[fit],
        labels[fit],
        np.ones(int(fit.sum()), dtype=np.float32),
        features[~fit],
        labels[~fit],
        max_epochs=200,
        patience=15,
    )
    probabilities = 1.0 / (1.0 + np.exp(-predict_logits(model, features[~fit])))

    assert ((probabilities >= 0.5) == labels[~fit]).mean() >= 0.90


def test_test_report_includes_difficulty_and_orientation_breakdowns() -> None:
    probabilities = np.asarray([0.9, 0.2, 0.8, 0.4, 0.7, 0.3])
    labels = np.asarray([1, 0, 1, 0, 1, 0])
    arrays = DatasetArrays(
        features=np.zeros((6, 18), dtype=np.float32),
        labels=labels,
        safety_critical=np.asarray([True, False, True, False, True, False]),
        scenario_seeds=np.arange(800_000, 800_006),
        encounters=np.asarray(
            ["head_on", "head_on", "crossing", "crossing", "overtaking", "overtaking"],
            dtype=object,
        ),
        orientations=np.asarray(["axis", "random"] * 3, dtype=object),
        difficulties=np.asarray([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]),
    )

    report, _ = _evaluate_test(probabilities, arrays, threshold=0.6)

    assert set(report["by_difficulty"]) == {"0.0", "0.2", "0.4", "0.6", "0.8", "1.0"}
    assert set(report["by_orientation"]) == {"axis", "random"}
    assert report["by_encounter_difficulty_orientation"]["crossing"]["0.4"]["axis"]["count"] == 1.0


def test_cached_dataset_is_bound_to_exact_generation_contract(tmp_path) -> None:
    dataset = tmp_path / "test.jsonl"
    dataset.write_text('{"scenario_seed":800001}\n', encoding="utf-8")
    contract = dataset_cache_contract(
        seed_base=800_000,
        per_cell=10,
        item_offset=200,
        scenario_grid_sha256="1" * 64,
        checkpoint_inventory_sha256="2" * 64,
        config_sha256="3" * 64,
    )
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    dataset.with_suffix(".jsonl.manifest.json").write_text(
        json.dumps({"generation_contract": contract, "dataset_sha256": digest}),
        encoding="utf-8",
    )

    validate_dataset_cache(dataset, contract)

    wrong_offset = dict(contract, item_offset=100)
    with pytest.raises(RuntimeError, match="generation contract"):
        validate_dataset_cache(dataset, wrong_offset)

    dataset.write_text('{"scenario_seed":800002}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256"):
        validate_dataset_cache(dataset, contract)


def test_final_bundle_validation_binds_report_to_frozen_test_bytes(tmp_path, monkeypatch) -> None:
    artifact = tmp_path / "confidence_ranker.pt"
    artifact.write_bytes(b"artifact")
    test = tmp_path / "test_frozen.jsonl"
    test.write_text("{}\n", encoding="utf-8")
    contract = {"protocol_version": 2, "item_offset": 200}
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    identity = test.with_suffix(".jsonl.manifest.json")
    identity.write_text(
        json.dumps({"generation_contract": contract, "dataset_sha256": digest(test)}),
        encoding="utf-8",
    )
    failing_metrics = {
        "crossing_balanced_accuracy_ci_low": 0.6,
        "safety_critical_accuracy": 0.7,
        "safety_critical_accuracy_ci_low": 0.7,
        "high_confidence_precision": 0.8,
        "high_confidence_coverage": 0.25,
        "ece": 0.1,
        "crossing_axis_accuracy": 0.6,
        "crossing_random_accuracy": 0.6,
        "head_on_accuracy": 0.8,
    }
    report = {
        "protocol_version": 2,
        "verdict": "OFFLINE_GATE_FAIL",
        "no_rl_training": True,
        "frozen_test_item_offset": 200,
        "artifact": artifact.name,
        "artifact_sha256": digest(artifact),
        "test": {"gate_metrics": failing_metrics},
    }
    manifest = {
        "protocol_version": 2,
        "artifact": artifact.name,
        "artifact_sha256": digest(artifact),
        "splits": {
            "test": {
                "seed_base": 800_000,
                "per_cell": 10,
                "item_offset": 200,
                "sha256": digest(test),
                "identity_manifest_sha256": digest(identity),
                "generation_contract": contract,
            }
        },
    }
    freeze = {"artifact_sha256": digest(artifact)}
    (tmp_path / "offline_gate_report.json").write_text(json.dumps(report), encoding="utf-8")
    (tmp_path / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "model_freeze.json").write_text(json.dumps(freeze), encoding="utf-8")
    monkeypatch.setattr(gate_module, "assert_dataset_domain_openable", lambda *_: None)

    validate_final_bundle(tmp_path)

    test.write_text('{"tampered":true}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="test dataset SHA-256"):
        validate_final_bundle(tmp_path)
