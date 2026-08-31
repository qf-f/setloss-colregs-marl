"""Offline counterfactual confidence/ranking gate for SETLOSS.

The command is intentionally staged: dataset generation, model fitting, calibration,
and one-time test evaluation write separate artifacts.  No reinforcement-learning
training code is imported or invoked by this module.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Iterable

import numpy as np
from scipy.optimize import minimize_scalar
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egmappo.env.colregs import EncounterType
from egmappo.env.hard_scenarios import generate_offline_scenario
from egmappo.env.multiship_env import MultiShipEnv
from egmappo.env.scenarios import Scenario
from egmappo.expert.confidence_ranker import (
    ActionProjection,
    ProjectionSpec,
    RANK_FEATURE_DIM,
    RankNetwork,
    build_rank_features,
    compare_starboard_actions,
    offline_scenario_grid,
    project_candidate_action,
    save_rank_artifact,
)
from egmappo.env.kinematics import HARD_STARBOARD, STARBOARD
from egmappo.expert.rule_expert import RuleExpert
from egmappo.train.runner import _environment
from scripts.hard_eval import policy_fn
from scripts.hard_eval_confirm5 import _load_actor, checkpoint_specs


@dataclass(frozen=True)
class ThresholdSelection:
    threshold: float
    precision: float
    coverage: float


@dataclass(frozen=True)
class TemperatureCalibration:
    temperature: float
    uncalibrated_nll: float
    calibrated_nll: float


@dataclass(frozen=True)
class DatasetArrays:
    features: np.ndarray
    labels: np.ndarray
    safety_critical: np.ndarray
    scenario_seeds: np.ndarray
    encounters: np.ndarray
    orientations: np.ndarray
    difficulties: np.ndarray


def _projection_payload(projection: ActionProjection) -> dict[str, object]:
    return {
        "action": int(projection.action),
        "minimum_separation": float(projection.minimum_separation),
        "separation_ok": bool(projection.separation_ok),
        "passing_ok": projection.passing_ok,
        "clipped_clearance": float(projection.clipped_clearance),
        "cumulative_reward": float(projection.cumulative_reward),
    }


def build_dataset_record(
    *,
    observation: np.ndarray,
    encounter: EncounterType,
    scenario_seed: int,
    difficulty: float,
    orientation: str,
    method: str,
    train_seed: int,
    timestep: int,
    agent: str,
    soft: ActionProjection,
    hard: ActionProjection,
) -> dict[str, object]:
    target = compare_starboard_actions(soft, hard)
    return {
        "scenario_seed": int(scenario_seed),
        "difficulty": float(difficulty),
        "orientation": str(orientation),
        "encounter": encounter.value,
        "method": str(method),
        "train_seed": int(train_seed),
        "timestep": int(timestep),
        "agent": str(agent),
        "features": build_rank_features(observation, encounter).astype(float).tolist(),
        "preferred_action": target.preferred_action,
        "hard_preferred": target.hard_preferred,
        "teacher_reason": target.reason,
        "safety_critical": bool(target.safety_critical),
        "soft": _projection_payload(soft),
        "hard": _projection_payload(hard),
    }


def replay_scenario_records(
    environment: MultiShipEnv,
    scenario: Scenario,
    *,
    policy,
    expert: RuleExpert,
    scenario_seed: int,
    difficulty: float,
    orientation: str,
    method: str,
    train_seed: int,
) -> list[dict[str, object]]:
    """Replay one real scenario and label active give-way observations."""
    observations, _ = environment.reset(seed=0, options={"scenario": scenario})
    rows: list[dict[str, object]] = []
    while environment.agents:
        actions = np.asarray(policy(environment), dtype=np.int64)
        if actions.shape != (len(environment.possible_agents),):
            raise ValueError("policy must return one action per possible agent")
        for agent in environment.possible_agents:
            output = expert.act(observations[agent])
            if output.mask <= 0 or output.encounter is None:
                continue
            other = next(name for name in environment.possible_agents if name != agent)
            projection_spec = ProjectionSpec(
                goal=environment._goals[agent],
                horizon=12,
                dt=environment.dt,
                r_max=environment.r_max,
                yaw_time_constant=environment.yaw_time_constant,
                safety_radius=environment.safety_radius,
                goal_radius=environment.goal_radius,
                progress_coef=environment.progress_coef,
                collision_penalty=environment.collision_penalty,
                time_cost=environment.time_cost,
                control_cost=environment.control_cost,
                goal_reward=environment.goal_reward,
            )
            own = environment._states[agent]
            target = environment._states[other]
            soft = project_candidate_action(
                own,
                target,
                action=STARBOARD,
                encounter=output.encounter,
                spec=projection_spec,
            )
            hard = project_candidate_action(
                own,
                target,
                action=HARD_STARBOARD,
                encounter=output.encounter,
                spec=projection_spec,
            )
            rows.append(
                build_dataset_record(
                    observation=observations[agent],
                    encounter=output.encounter,
                    scenario_seed=scenario_seed,
                    difficulty=difficulty,
                    orientation=orientation,
                    method=method,
                    train_seed=train_seed,
                    timestep=environment._step_count,
                    agent=agent,
                    soft=soft,
                    hard=hard,
                )
            )
        observations, _, _, _, _ = environment.step(
            {
                agent: int(action)
                for agent, action in zip(environment.possible_agents, actions)
            }
        )
    return rows


def dataset_arrays(rows: list[dict[str, object]]) -> DatasetArrays:
    """Materialize only the frozen scorer inputs and teacher evaluation fields."""
    eligible = [row for row in rows if row.get("hard_preferred") is not None]
    features = np.asarray([row["features"] for row in eligible], dtype=np.float32)
    if features.ndim != 2 or features.shape[1:] != (RANK_FEATURE_DIM,):
        raise ValueError("every dataset row must contain exactly 18 scorer features")
    labels = np.asarray([int(bool(row["hard_preferred"])) for row in eligible], dtype=np.int64)
    safety = np.asarray([bool(row["safety_critical"]) for row in eligible], dtype=bool)
    scenario_seeds = np.asarray([int(row["scenario_seed"]) for row in eligible], dtype=np.int64)
    encounters = np.asarray([str(row["encounter"]) for row in eligible], dtype=object)
    orientations = np.asarray([str(row["orientation"]) for row in eligible], dtype=object)
    difficulties = np.asarray([float(row["difficulty"]) for row in eligible], dtype=np.float64)
    return DatasetArrays(
        features,
        labels,
        safety,
        scenario_seeds,
        encounters,
        orientations,
        difficulties,
    )


def predict_logits(model: RankNetwork, features: np.ndarray) -> np.ndarray:
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != RANK_FEATURE_DIM:
        raise ValueError("rank features must have shape [N, 18]")
    model.eval()
    with torch.no_grad():
        return model(torch.as_tensor(values, dtype=torch.float32)).cpu().numpy().astype(np.float64)


def fit_rank_network(
    architecture: str,
    fit_features: np.ndarray,
    fit_labels: np.ndarray,
    fit_weights: np.ndarray,
    validation_features: np.ndarray,
    validation_labels: np.ndarray,
    *,
    max_epochs: int = 200,
    patience: int = 15,
    batch_size: int = 512,
    seed: int = 20260819,
) -> RankNetwork:
    """Fit one fixed-capacity scorer with validation-NLL early stopping."""
    x_fit = np.asarray(fit_features, dtype=np.float32)
    y_fit = np.asarray(fit_labels, dtype=np.float32)
    w_fit = np.asarray(fit_weights, dtype=np.float32)
    x_validation = np.asarray(validation_features, dtype=np.float32)
    y_validation = np.asarray(validation_labels, dtype=np.float32)
    if x_fit.ndim != 2 or x_fit.shape[1] != RANK_FEATURE_DIM or x_fit.shape[0] == 0:
        raise ValueError("fit_features must have nonempty shape [N, 18]")
    if x_validation.ndim != 2 or x_validation.shape[1] != RANK_FEATURE_DIM or x_validation.shape[0] == 0:
        raise ValueError("validation_features must have nonempty shape [N, 18]")
    if y_fit.shape != x_fit.shape[:1] or w_fit.shape != y_fit.shape or y_validation.shape != x_validation.shape[:1]:
        raise ValueError("labels and weights must match their feature rows")
    if not np.isin(y_fit, (0.0, 1.0)).all() or not np.isin(y_validation, (0.0, 1.0)).all():
        raise ValueError("rank labels must be binary")
    if not np.isfinite(w_fit).all() or np.any(w_fit <= 0.0):
        raise ValueError("fit weights must be positive and finite")
    if max_epochs <= 0 or patience <= 0 or batch_size <= 0:
        raise ValueError("training controls must be positive")

    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))
    model = RankNetwork(architecture)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    dataset = TensorDataset(
        torch.as_tensor(x_fit),
        torch.as_tensor(y_fit),
        torch.as_tensor(w_fit),
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=True,
        generator=generator,
    )
    validation_x = torch.as_tensor(x_validation)
    validation_y = torch.as_tensor(y_validation)
    best_loss = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    for _ in range(max_epochs):
        model.train()
        for batch_x, batch_y, batch_weight in loader:
            optimizer.zero_grad(set_to_none=True)
            per_row = F.binary_cross_entropy_with_logits(model(batch_x), batch_y, reduction="none")
            loss = (per_row * batch_weight).sum() / batch_weight.sum()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = float(
                F.binary_cross_entropy_with_logits(model(validation_x), validation_y).item()
            )
        if validation_loss < best_loss - 1e-8:
            best_loss = validation_loss
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
    if best_state is None:
        raise RuntimeError("ranker training produced no finite validation state")
    model.load_state_dict(best_state)
    return model.eval()


def train_partition(scenario_seed: int) -> str:
    """Assign an entire scenario to fit or validation deterministically."""
    digest = hashlib.sha256(str(int(scenario_seed)).encode("ascii")).digest()
    return "validation" if int.from_bytes(digest[:4], "big") % 5 == 0 else "fit"


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _binary_nll(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    probabilities = np.clip(_sigmoid(logits / temperature), 1e-12, 1.0 - 1e-12)
    targets = np.asarray(labels, dtype=np.float64)
    return float(-np.mean(targets * np.log(probabilities) + (1.0 - targets) * np.log(1.0 - probabilities)))


def calibration_temperature(
    logits: np.ndarray, labels: np.ndarray
) -> TemperatureCalibration:
    values = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(labels, dtype=np.float64)
    if values.ndim != 1 or targets.shape != values.shape or values.size == 0:
        raise ValueError("logits and labels must be nonempty one-dimensional arrays")
    if not np.isfinite(values).all() or not np.isin(targets, (0.0, 1.0)).all():
        raise ValueError("calibration values must be finite with binary labels")
    uncalibrated = _binary_nll(values, targets, 1.0)
    result = minimize_scalar(
        lambda log_temperature: _binary_nll(values, targets, math.exp(float(log_temperature))),
        bounds=(math.log(0.05), math.log(100.0)),
        method="bounded",
        options={"xatol": 1e-10},
    )
    temperature = float(math.exp(float(result.x)))
    calibrated = _binary_nll(values, targets, temperature)
    if calibrated > uncalibrated:
        temperature, calibrated = 1.0, uncalibrated
    return TemperatureCalibration(temperature, uncalibrated, calibrated)


def select_confidence_threshold(
    probabilities: np.ndarray,
    labels: np.ndarray,
    *,
    min_precision: float,
    min_coverage: float,
) -> ThresholdSelection:
    values = np.asarray(probabilities, dtype=np.float64)
    targets = np.asarray(labels, dtype=np.int64)
    if values.ndim != 1 or targets.shape != values.shape or values.size == 0:
        raise ValueError("probabilities and labels must be nonempty one-dimensional arrays")
    if not np.isfinite(values).all() or np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("probabilities must be finite values in [0, 1]")
    if not np.isin(targets, (0, 1)).all():
        raise ValueError("labels must be binary")
    confidence = np.maximum(values, 1.0 - values)
    correct = (values >= 0.5) == targets.astype(bool)
    candidates: list[ThresholdSelection] = []
    for threshold in sorted(set(confidence.tolist()) | {0.5}):
        selected = confidence + 1e-12 >= threshold
        coverage = float(selected.mean())
        precision = float(correct[selected].mean()) if bool(selected.any()) else 0.0
        if precision + 1e-12 >= min_precision and coverage + 1e-12 >= min_coverage:
            candidates.append(ThresholdSelection(float(threshold), precision, coverage))
    if not candidates:
        return ThresholdSelection(1.0, 0.0, 0.0)
    return max(candidates, key=lambda item: (item.coverage, item.precision, -item.threshold))


def classification_metrics(
    probabilities: np.ndarray,
    labels: np.ndarray,
    safety_critical: np.ndarray,
) -> dict[str, float | None]:
    values = np.asarray(probabilities, dtype=np.float64)
    targets = np.asarray(labels, dtype=np.int64)
    safety = np.asarray(safety_critical, dtype=bool)
    if values.ndim != 1 or targets.shape != values.shape or safety.shape != values.shape:
        raise ValueError("metric arrays must share one-dimensional shape")
    predictions = values >= 0.5
    correct = predictions == targets.astype(bool)
    positive = targets == 1
    negative = ~positive
    positive_recall = float(correct[positive].mean()) if bool(positive.any()) else None
    negative_recall = float(correct[negative].mean()) if bool(negative.any()) else None
    finite_recalls = [
        item for item in (positive_recall, negative_recall) if item is not None
    ]
    return {
        "count": float(values.size),
        "accuracy": float(correct.mean()) if values.size else None,
        "balanced_accuracy": float(np.mean(finite_recalls)) if finite_recalls else None,
        "safety_critical_accuracy": float(correct[safety].mean()) if bool(safety.any()) else None,
    }


def offline_gate_verdict(metrics: dict[str, float]) -> str:
    checks = (
        metrics["crossing_balanced_accuracy_ci_low"] > 0.50,
        metrics["safety_critical_accuracy"] >= 0.80,
        metrics["safety_critical_accuracy_ci_low"] >= 0.70,
        metrics["high_confidence_precision"] >= 0.80,
        metrics["high_confidence_coverage"] >= 0.25,
        metrics["ece"] <= 0.10,
        metrics["crossing_axis_accuracy"] >= 0.60,
        metrics["crossing_random_accuracy"] >= 0.60,
        metrics["head_on_accuracy"] >= 0.80,
    )
    return "OFFLINE_GATE_PASS" if all(checks) else "OFFLINE_GATE_FAIL"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def dataset_cache_contract(
    *,
    seed_base: int,
    per_cell: int,
    item_offset: int,
    scenario_grid_sha256: str,
    checkpoint_inventory_sha256: str,
    config_sha256: str,
) -> dict[str, object]:
    return {
        "protocol_version": 2,
        "teacher_version": "first_post_cpa_v2",
        "schema_version": 2,
        "seed_base": int(seed_base),
        "per_cell": int(per_cell),
        "item_offset": int(item_offset),
        "scenario_grid_sha256": str(scenario_grid_sha256),
        "checkpoint_inventory_sha256": str(checkpoint_inventory_sha256),
        "config_sha256": str(config_sha256),
    }


def validate_dataset_cache(output: Path, expected_contract: dict[str, object]) -> None:
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    if not output.is_file() or not manifest_path.is_file():
        raise RuntimeError("cached dataset or its identity manifest is missing")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError("cached dataset identity manifest is invalid") from exc
    if manifest.get("generation_contract") != expected_contract:
        raise RuntimeError("cached dataset generation contract mismatch")
    if _file_sha256(output) != str(manifest.get("dataset_sha256", "")):
        raise RuntimeError("cached dataset SHA-256 mismatch")


def _recorded_path(path: Path, base: Path) -> str:
    return Path(os.path.relpath(path.resolve(), base.resolve())).as_posix()


def _checkpoint_inventory(specs, *, base: Path) -> list[dict[str, object]]:
    return [
        {
            "method": spec.method,
            "seed": int(spec.seed),
            "checkpoint": _recorded_path(spec.checkpoint, base),
            "checkpoint_sha256": _file_sha256(spec.checkpoint),
            "metadata": _recorded_path(spec.metadata, base),
            "metadata_sha256": _file_sha256(spec.metadata),
        }
        for spec in specs
    ]


def _source_inventory(*, base: Path) -> list[dict[str, str]]:
    paths = (
        ROOT / "egmappo/expert/confidence_ranker.py",
        ROOT / "egmappo/env/hard_scenarios.py",
        Path(__file__).resolve(),
    )
    return [
        {"path": _recorded_path(path, base), "sha256": _file_sha256(path)}
        for path in paths
    ]


def _scenario_grid_payload(scenarios) -> list[dict[str, object]]:
    return [
        {
            "scenario_seed": item.scenario_seed,
            "encounter": str(item.encounter),
            "difficulty": item.difficulty,
            "orientation": item.orientation,
        }
        for item in scenarios
    ]


def _validate_dataset_rows(rows, scenarios, specs) -> None:
    expected_scenarios = {int(item.scenario_seed): item for item in scenarios}
    expected_checkpoints = {(str(spec.method), int(spec.seed)) for spec in specs}
    required = {
        "scenario_seed", "difficulty", "orientation", "encounter", "method",
        "train_seed", "features", "hard_preferred", "teacher_reason",
        "safety_critical", "soft", "hard",
    }
    for index, row in enumerate(rows):
        if not required.issubset(row):
            raise RuntimeError(f"dataset row {index} does not match schema version 2")
        seed = int(row["scenario_seed"])
        scenario = expected_scenarios.get(seed)
        if scenario is None:
            raise RuntimeError(f"dataset row {index} is outside the requested scenario grid")
        if str(row["encounter"]) not in {"head_on", "crossing", "overtaking"}:
            raise RuntimeError(f"dataset row {index} observation encounter is invalid")
        if (
            not math.isclose(float(row["difficulty"]), scenario.difficulty, abs_tol=1e-12)
            or str(row["orientation"]) != scenario.orientation
        ):
            raise RuntimeError(f"dataset row {index} scenario metadata mismatch")
        if (str(row["method"]), int(row["train_seed"])) not in expected_checkpoints:
            raise RuntimeError(f"dataset row {index} checkpoint identity mismatch")
        if len(row["features"]) != RANK_FEATURE_DIM:
            raise RuntimeError(f"dataset row {index} feature dimension mismatch")
        if "actual_action" in row or "eventual_collision" in row:
            raise RuntimeError(f"dataset row {index} contains a forbidden leakage field")


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _read_strict_json(path: Path) -> dict[str, object]:
    def reject_constant(value: str):
        raise ValueError(f"non-finite JSON constant {value}")

    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"), parse_constant=reject_constant
        )
    except (json.JSONDecodeError, ValueError) as exc:
        raise RuntimeError(f"invalid strict JSON artifact: {path.name}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"JSON artifact must contain an object: {path.name}")
    return payload


def _scenario_weights(seeds: np.ndarray) -> np.ndarray:
    counts = Counter(int(seed) for seed in seeds)
    weights = np.asarray([1.0 / counts[int(seed)] for seed in seeds], dtype=np.float32)
    return weights / float(weights.mean())


def _expected_calibration_error(
    probabilities: np.ndarray, labels: np.ndarray, *, bins: int = 10
) -> float:
    values = np.asarray(probabilities, dtype=np.float64)
    targets = np.asarray(labels, dtype=np.int64)
    confidence = np.maximum(values, 1.0 - values)
    correct = ((values >= 0.5) == targets.astype(bool)).astype(np.float64)
    total = max(len(values), 1)
    error = 0.0
    for low, high in zip(np.linspace(0.5, 1.0, bins + 1)[:-1], np.linspace(0.5, 1.0, bins + 1)[1:]):
        selected = (confidence >= low) & (
            confidence <= high if high == 1.0 else confidence < high
        )
        if bool(selected.any()):
            error += float(selected.sum()) / total * abs(
                float(correct[selected].mean()) - float(confidence[selected].mean())
            )
    return float(error)


def _cluster_bootstrap_interval(
    probabilities: np.ndarray,
    labels: np.ndarray,
    safety: np.ndarray,
    scenario_seeds: np.ndarray,
    *,
    metric: str,
    samples: int = 1000,
    seed: int = 20260819,
) -> tuple[float, float]:
    unique = np.unique(scenario_seeds)
    if unique.size == 0:
        return math.nan, math.nan
    row_indices = {int(group): np.flatnonzero(scenario_seeds == group) for group in unique}
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for _ in range(samples):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([row_indices[int(group)] for group in sampled])
        metrics = classification_metrics(
            probabilities[indices], labels[indices], safety[indices]
        )
        value = (
            metrics["balanced_accuracy"]
            if metric == "balanced_accuracy"
            else metrics["safety_critical_accuracy"]
        )
        if value is not None and math.isfinite(value):
            estimates.append(float(value))
    if not estimates:
        return math.nan, math.nan
    return float(np.percentile(estimates, 2.5)), float(np.percentile(estimates, 97.5))


def _normalization(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.asarray(features, dtype=np.float32).mean(axis=0)
    scale = np.asarray(features, dtype=np.float32).std(axis=0)
    scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)
    return mean.astype(np.float32), scale


def _normalized(features: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return ((np.asarray(features, dtype=np.float32) - mean) / scale).astype(np.float32)


def _accuracy_for_mask(
    probabilities: np.ndarray, labels: np.ndarray, mask: np.ndarray
) -> float:
    return (
        float(((probabilities[mask] >= 0.5) == labels[mask].astype(bool)).mean())
        if bool(mask.any())
        else math.nan
    )


def _confidence_bins(probabilities: np.ndarray, labels: np.ndarray) -> list[dict[str, object]]:
    confidence = np.maximum(probabilities, 1.0 - probabilities)
    correct = (probabilities >= 0.5) == labels.astype(bool)
    rows: list[dict[str, object]] = []
    for low, high in zip((0.5, 0.6, 0.7, 0.8, 0.9), (0.6, 0.7, 0.8, 0.9, 1.0)):
        selected = (confidence >= low) & (confidence <= high if high == 1.0 else confidence < high)
        rows.append(
            {
                "low": low,
                "high": high,
                "count": int(selected.sum()),
                "mean_confidence": float(confidence[selected].mean()) if bool(selected.any()) else None,
                "accuracy": float(correct[selected].mean()) if bool(selected.any()) else None,
            }
        )
    return rows


def _dataset_summary(rows: list[dict[str, object]]) -> dict[str, object]:
    eligible = [row for row in rows if row["hard_preferred"] is not None]
    return {
        "rows": len(rows),
        "teacher_labeled": len(eligible),
        "teacher_abstained": len(rows) - len(eligible),
        "unique_scenarios": len({int(row["scenario_seed"]) for row in rows}),
        "by_encounter": dict(Counter(str(row["encounter"]) for row in rows)),
        "teacher_reasons": dict(Counter(str(row["teacher_reason"]) for row in rows)),
    }


def assert_dataset_domain_openable(output: Path, seed_base: int) -> None:
    if seed_base != 800_000:
        return
    marker = output.parent / "model_freeze.json"
    if not marker.is_file():
        raise RuntimeError("test-domain generation requires a model freeze marker")
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError("model freeze marker is invalid") from exc
    required = {
        "protocol_version",
        "artifact",
        "artifact_sha256",
        "config",
        "config_sha256",
        "development_datasets",
        "training_contract",
        "checkpoint_inventory",
        "checkpoint_inventory_sha256",
        "source_inventory",
        "selected_architecture",
        "temperature",
        "confidence_threshold",
    }
    if not required.issubset(payload) or not str(payload["artifact_sha256"]):
        raise RuntimeError("model freeze marker is incomplete")
    if int(payload["protocol_version"]) != 2:
        raise RuntimeError("model freeze marker protocol version is unsupported")

    def verify_file(path_value: object, digest_value: object, label: str) -> Path:
        path = Path(str(path_value))
        if not path.is_absolute():
            path = marker.parent / path
        if not path.is_file():
            raise RuntimeError(f"frozen {label} file is missing")
        if _file_sha256(path) != str(digest_value):
            raise RuntimeError(f"frozen {label} SHA-256 mismatch")
        return path

    verify_file(payload["artifact"], payload["artifact_sha256"], "artifact")
    verify_file(payload["config"], payload["config_sha256"], "config")
    datasets = payload["development_datasets"]
    if not isinstance(datasets, dict) or set(datasets) != {"train", "calibration"}:
        raise RuntimeError("model freeze marker development datasets are incomplete")
    for name in ("train", "calibration"):
        record = datasets[name]
        if not isinstance(record, dict) or not {"path", "sha256"}.issubset(record):
            raise RuntimeError(f"model freeze marker {name} dataset is incomplete")
        dataset_path = verify_file(record["path"], record["sha256"], f"{name} dataset")
        if "identity_manifest_sha256" not in record:
            raise RuntimeError(f"model freeze marker {name} dataset identity is incomplete")
        verify_file(
            dataset_path.name + ".manifest.json",
            record["identity_manifest_sha256"],
            f"{name} dataset identity manifest",
        )
    contract = payload["training_contract"]
    if not isinstance(contract, dict) or contract.get("architectures") != ["linear", "mlp"] or int(contract.get("seed", -1)) != 20260819:
        raise RuntimeError("model freeze marker training contract is invalid")
    inventory = payload["checkpoint_inventory"]
    if not isinstance(inventory, list) or len(inventory) != 15:
        raise RuntimeError("model freeze marker checkpoint inventory is invalid")
    for index, record in enumerate(inventory):
        if not isinstance(record, dict) or not {
            "method", "seed", "checkpoint", "checkpoint_sha256", "metadata", "metadata_sha256"
        }.issubset(record):
            raise RuntimeError(f"checkpoint inventory entry {index} is incomplete")
        verify_file(record["checkpoint"], record["checkpoint_sha256"], f"checkpoint {index}")
        verify_file(record["metadata"], record["metadata_sha256"], f"checkpoint metadata {index}")
    if _canonical_sha256(inventory) != str(payload["checkpoint_inventory_sha256"]):
        raise RuntimeError("model freeze marker checkpoint inventory SHA-256 mismatch")
    identities = {(str(record["method"]), int(record["seed"])) for record in inventory}
    if len(identities) != 15 or Counter(method for method, _ in identities) != Counter(
        {"MAPPO": 5, "EG": 5, "SETLOSS": 5}
    ):
        raise RuntimeError("model freeze marker does not identify 15 distinct confirmation checkpoints")
    sources = payload["source_inventory"]
    if not isinstance(sources, list):
        raise RuntimeError("model freeze marker source inventory is invalid")
    for index, record in enumerate(sources):
        if not isinstance(record, dict) or not {"path", "sha256"}.issubset(record):
            raise RuntimeError(f"source inventory entry {index} is incomplete")
        verify_file(record["path"], record["sha256"], f"source {index}")


def generate_dataset_file(
    output: Path,
    *,
    seed_base: int,
    per_cell: int,
    item_offset: int = 0,
    checkpoints,
    checkpoint_inventory_sha256: str,
    config_sha256: str,
    config: dict[str, object],
) -> dict[str, object]:
    assert_dataset_domain_openable(output, seed_base)
    scenarios = offline_scenario_grid(
        seed_base, per_cell=per_cell, item_offset=item_offset
    )
    generation_contract = dataset_cache_contract(
        seed_base=seed_base,
        per_cell=per_cell,
        item_offset=item_offset,
        scenario_grid_sha256=_canonical_sha256(_scenario_grid_payload(scenarios)),
        checkpoint_inventory_sha256=checkpoint_inventory_sha256,
        config_sha256=config_sha256,
    )
    if output.exists():
        validate_dataset_cache(output, generation_contract)
        rows = _read_jsonl(output)
        _validate_dataset_rows(rows, scenarios, checkpoints)
        return {
            **_dataset_summary(rows),
            "sha256": _file_sha256(output),
            "identity_manifest_sha256": _file_sha256(
                output.with_suffix(output.suffix + ".manifest.json")
            ),
            "generation_contract": generation_contract,
            "reused": True,
        }
    temporary = output.with_suffix(output.suffix + ".tmp")
    output.parent.mkdir(parents=True, exist_ok=True)
    row_count = 0
    reason_counts: Counter[str] = Counter()
    encounter_counts: Counter[str] = Counter()
    with temporary.open("w", encoding="utf-8") as handle:
        for checkpoint_index, checkpoint in enumerate(checkpoints, start=1):
            actor = _load_actor(checkpoint, config)
            policy = policy_fn(actor)
            environment = _environment(config)
            expert = RuleExpert(n_neighbors=1, magnitude_mode="encounter")
            for scenario_index, scenario_spec in enumerate(scenarios, start=1):
                scenario = generate_offline_scenario(
                    scenario_spec.encounter,
                    scenario_spec.difficulty,
                    scenario_spec.scenario_seed,
                    orientation=scenario_spec.orientation,
                )
                rows = replay_scenario_records(
                    environment,
                    scenario,
                    policy=policy,
                    expert=expert,
                    scenario_seed=scenario_spec.scenario_seed,
                    difficulty=scenario_spec.difficulty,
                    orientation=scenario_spec.orientation,
                    method=checkpoint.method,
                    train_seed=checkpoint.seed,
                )
                for row in rows:
                    handle.write(
                        json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                    )
                    row_count += 1
                    reason_counts[str(row["teacher_reason"])] += 1
                    encounter_counts[str(row["encounter"])] += 1
                if scenario_index % 100 == 0 or scenario_index == len(scenarios):
                    print(
                        f"dataset {seed_base}: checkpoint {checkpoint_index}/{len(checkpoints)} "
                        f"scenario {scenario_index}/{len(scenarios)} rows={row_count}",
                        flush=True,
                    )
    temporary.replace(output)
    rows = _read_jsonl(output)
    _validate_dataset_rows(rows, scenarios, checkpoints)
    dataset_sha256 = _file_sha256(output)
    identity_path = output.with_suffix(output.suffix + ".manifest.json")
    temporary_identity = identity_path.with_suffix(identity_path.suffix + ".tmp")
    temporary_identity.write_text(
        json.dumps(
            {
                "generation_contract": generation_contract,
                "dataset_sha256": dataset_sha256,
                "summary": _dataset_summary(rows),
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary_identity.replace(identity_path)
    return {
        "rows": row_count,
        "teacher_labeled": row_count - reason_counts.get("qualitative_conflict", 0) - reason_counts.get("numerical_tie", 0),
        "teacher_abstained": reason_counts.get("qualitative_conflict", 0) + reason_counts.get("numerical_tie", 0),
        "unique_scenarios": len(scenarios),
        "item_offset": item_offset,
        "by_encounter": dict(encounter_counts),
        "teacher_reasons": dict(reason_counts),
        "sha256": dataset_sha256,
        "identity_manifest_sha256": _file_sha256(identity_path),
        "generation_contract": generation_contract,
        "reused": False,
    }


def _validation_score(
    model: RankNetwork,
    arrays: DatasetArrays,
    mask: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
) -> dict[str, float]:
    logits = predict_logits(model, _normalized(arrays.features[mask], mean, scale))
    probabilities = _sigmoid(logits)
    crossing = arrays.encounters[mask] == "crossing"
    metrics = classification_metrics(
        probabilities[crossing],
        arrays.labels[mask][crossing],
        arrays.safety_critical[mask][crossing],
    )
    return metrics


def _evaluate_test(
    probabilities: np.ndarray,
    arrays: DatasetArrays,
    *,
    threshold: float,
) -> tuple[dict[str, object], dict[str, float]]:
    crossing = arrays.encounters == "crossing"
    head_on = arrays.encounters == "head_on"
    overtaking = arrays.encounters == "overtaking"
    crossing_metrics = classification_metrics(
        probabilities[crossing], arrays.labels[crossing], arrays.safety_critical[crossing]
    )
    balanced_ci = _cluster_bootstrap_interval(
        probabilities[crossing],
        arrays.labels[crossing],
        arrays.safety_critical[crossing],
        arrays.scenario_seeds[crossing],
        metric="balanced_accuracy",
    )
    critical_mask = crossing & arrays.safety_critical
    critical_ci = _cluster_bootstrap_interval(
        probabilities[critical_mask],
        arrays.labels[critical_mask],
        arrays.safety_critical[critical_mask],
        arrays.scenario_seeds[critical_mask],
        metric="safety_critical_accuracy",
    )
    confidence = np.maximum(probabilities, 1.0 - probabilities)
    high_confidence = crossing & (confidence + 1e-12 >= threshold)
    correct = (probabilities >= 0.5) == arrays.labels.astype(bool)
    orientation_accuracy = {
        orientation: _accuracy_for_mask(
            probabilities,
            arrays.labels,
            crossing & (arrays.orientations == orientation),
        )
        for orientation in ("axis", "random")
    }
    difficulty_values = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    orientation_values = ("axis", "random")

    def metrics_for(mask: np.ndarray) -> dict[str, float]:
        return classification_metrics(
            probabilities[mask], arrays.labels[mask], arrays.safety_critical[mask]
        )

    by_difficulty = {
        str(difficulty): metrics_for(np.isclose(arrays.difficulties, difficulty))
        for difficulty in difficulty_values
    }
    by_orientation = {
        orientation: metrics_for(arrays.orientations == orientation)
        for orientation in orientation_values
    }
    by_cell = {
        encounter: {
            str(difficulty): {
                orientation: metrics_for(
                    (arrays.encounters == encounter)
                    & np.isclose(arrays.difficulties, difficulty)
                    & (arrays.orientations == orientation)
                )
                for orientation in orientation_values
            }
            for difficulty in difficulty_values
        }
        for encounter in ("head_on", "crossing", "overtaking")
    }
    gate_metrics = {
        "crossing_balanced_accuracy_ci_low": balanced_ci[0],
        "safety_critical_accuracy": crossing_metrics["safety_critical_accuracy"],
        "safety_critical_accuracy_ci_low": critical_ci[0],
        "high_confidence_precision": float(correct[high_confidence].mean()) if bool(high_confidence.any()) else 0.0,
        "high_confidence_coverage": float(high_confidence.sum() / max(crossing.sum(), 1)),
        "ece": _expected_calibration_error(probabilities[crossing], arrays.labels[crossing]),
        "crossing_axis_accuracy": orientation_accuracy["axis"],
        "crossing_random_accuracy": orientation_accuracy["random"],
        "head_on_accuracy": _accuracy_for_mask(probabilities, arrays.labels, head_on),
    }
    report = {
        "overall": classification_metrics(probabilities, arrays.labels, arrays.safety_critical),
        "by_encounter": {
            "head_on": classification_metrics(probabilities[head_on], arrays.labels[head_on], arrays.safety_critical[head_on]),
            "crossing": crossing_metrics,
            "overtaking": classification_metrics(probabilities[overtaking], arrays.labels[overtaking], arrays.safety_critical[overtaking]),
        },
        "by_difficulty": by_difficulty,
        "by_orientation": by_orientation,
        "by_encounter_difficulty_orientation": by_cell,
        "crossing_by_orientation": orientation_accuracy,
        "crossing_balanced_accuracy_ci95": list(balanced_ci),
        "crossing_safety_critical_accuracy_ci95": list(critical_ci),
        "confidence_bins": _confidence_bins(probabilities[crossing], arrays.labels[crossing]),
        "gate_metrics": gate_metrics,
    }
    return report, gate_metrics


def validate_final_bundle(output_dir: Path) -> dict[str, object]:
    """Verify every byte and identity used by an existing one-time test report."""
    report = _read_strict_json(output_dir / "offline_gate_report.json")
    manifest = _read_strict_json(output_dir / "split_manifest.json")
    freeze = _read_strict_json(output_dir / "model_freeze.json")
    if any(int(payload.get("protocol_version", -1)) != 2 for payload in (report, manifest)):
        raise RuntimeError("final bundle protocol version mismatch")
    assert_dataset_domain_openable(output_dir / "test_frozen.jsonl", 800_000)

    artifact_path = output_dir / str(report.get("artifact", ""))
    artifact_sha256 = str(report.get("artifact_sha256", ""))
    if not artifact_path.is_file() or _file_sha256(artifact_path) != artifact_sha256:
        raise RuntimeError("final artifact SHA-256 mismatch")
    if artifact_sha256 != str(manifest.get("artifact_sha256", "")) or artifact_sha256 != str(
        freeze.get("artifact_sha256", "")
    ):
        raise RuntimeError("artifact identity is inconsistent across final records")

    splits = manifest.get("splits")
    if not isinstance(splits, dict) or not isinstance(splits.get("test"), dict):
        raise RuntimeError("final split manifest has no test identity")
    test_record = splits["test"]
    if (
        int(test_record.get("seed_base", -1)) != 800_000
        or int(test_record.get("item_offset", -1)) != 200
        or int(report.get("frozen_test_item_offset", -1)) != 200
    ):
        raise RuntimeError("final test subdomain identity mismatch")
    test_path = output_dir / "test_frozen.jsonl"
    if not test_path.is_file() or _file_sha256(test_path) != str(
        test_record.get("sha256", "")
    ):
        raise RuntimeError("final test dataset SHA-256 mismatch")
    identity_path = test_path.with_suffix(test_path.suffix + ".manifest.json")
    if not identity_path.is_file() or _file_sha256(identity_path) != str(
        test_record.get("identity_manifest_sha256", "")
    ):
        raise RuntimeError("final test identity manifest SHA-256 mismatch")
    contract = test_record.get("generation_contract")
    if not isinstance(contract, dict) or int(contract.get("item_offset", -1)) != 200:
        raise RuntimeError("final test generation contract mismatch")
    validate_dataset_cache(test_path, contract)

    gate_metrics = report.get("test", {}).get("gate_metrics")
    if not isinstance(gate_metrics, dict):
        raise RuntimeError("final report has no gate metrics")
    if report.get("verdict") != offline_gate_verdict(gate_metrics):
        raise RuntimeError("final report verdict is inconsistent with its gate metrics")
    if report.get("no_rl_training") is not True:
        raise RuntimeError("final report does not preserve the no-RL stop condition")
    return report


def run_offline_gate(
    *,
    output_dir: Path,
    checkpoint_root: Path,
    config_path: Path,
    train_per_cell: int = 20,
    calibration_per_cell: int = 10,
    test_per_cell: int = 10,
) -> dict[str, object]:
    report_path = output_dir / "offline_gate_report.json"
    if report_path.is_file():
        report = validate_final_bundle(output_dir)
        print(f"existing one-time test report: {report['verdict']}", flush=True)
        return report
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if int(config["environment"]["n_ships"]) != 2:
        raise ValueError("confidence ranking offline gate requires n_ships=2")
    output_dir.mkdir(parents=True, exist_ok=True)
    config_sha256 = _file_sha256(config_path)
    checkpoints = checkpoint_specs(checkpoint_root)
    inventory = _checkpoint_inventory(checkpoints, base=output_dir)
    inventory_sha256 = _canonical_sha256(inventory)
    development_split_specs = {
        "train": (600_000, train_per_cell),
        "calibration": (700_000, calibration_per_cell),
    }
    split_manifest: dict[str, object] = {}
    for name, (seed_base, per_cell) in development_split_specs.items():
        split_manifest[name] = {
            "seed_base": seed_base,
            "per_cell": per_cell,
            "item_offset": 0,
            **generate_dataset_file(
                output_dir / f"{name}.jsonl",
                seed_base=seed_base,
                per_cell=per_cell,
                item_offset=0,
                checkpoints=checkpoints,
                checkpoint_inventory_sha256=inventory_sha256,
                config_sha256=config_sha256,
                config=config,
            ),
        }

    train_rows = _read_jsonl(output_dir / "train.jsonl")
    calibration_rows = _read_jsonl(output_dir / "calibration.jsonl")
    train = dataset_arrays(train_rows)
    calibration = dataset_arrays(calibration_rows)
    partitions = np.asarray([train_partition(seed) for seed in train.scenario_seeds])
    fit_mask = partitions == "fit"
    validation_mask = partitions == "validation"
    if not bool(fit_mask.any()) or not bool(validation_mask.any()):
        raise RuntimeError("scenario-group train partition produced an empty split")
    mean, scale = _normalization(train.features[fit_mask])
    fit_features = _normalized(train.features[fit_mask], mean, scale)
    validation_features = _normalized(train.features[validation_mask], mean, scale)
    models: dict[str, RankNetwork] = {}
    validation: dict[str, dict[str, float]] = {}
    for architecture in ("linear", "mlp"):
        model = fit_rank_network(
            architecture,
            fit_features,
            train.labels[fit_mask],
            _scenario_weights(train.scenario_seeds[fit_mask]),
            validation_features,
            train.labels[validation_mask],
        )
        models[architecture] = model
        validation[architecture] = _validation_score(
            model, train, validation_mask, mean, scale
        )
    linear = validation["linear"]
    mlp = validation["mlp"]
    selected_architecture = (
        "linear"
        if mlp["balanced_accuracy"] - linear["balanced_accuracy"] <= 0.01
        and mlp["safety_critical_accuracy"] - linear["safety_critical_accuracy"] <= 0.01
        else "mlp"
    )
    selected_model = models[selected_architecture]
    calibration_logits = predict_logits(
        selected_model, _normalized(calibration.features, mean, scale)
    )
    temperature = calibration_temperature(calibration_logits, calibration.labels)
    calibration_probabilities = _sigmoid(calibration_logits / temperature.temperature)
    calibration_crossing = calibration.encounters == "crossing"
    threshold = select_confidence_threshold(
        calibration_probabilities[calibration_crossing],
        calibration.labels[calibration_crossing],
        min_precision=0.80,
        min_coverage=0.25,
    )
    artifact_path = output_dir / "confidence_ranker.pt"
    artifact_sha256 = save_rank_artifact(
        artifact_path,
        model=selected_model,
        feature_mean=mean,
        feature_scale=scale,
        temperature=temperature.temperature,
        confidence_threshold=threshold.threshold,
        metadata={
            "selected_architecture": selected_architecture,
            "train_seed": 20260819,
            "calibration_precision": threshold.precision,
            "calibration_coverage": threshold.coverage,
        },
    )

    freeze_payload = {
        "protocol_version": 2,
        "teacher_version": "first_post_cpa_v2",
        "artifact": _recorded_path(artifact_path, output_dir),
        "artifact_sha256": artifact_sha256,
        "config": _recorded_path(config_path, output_dir),
        "config_sha256": config_sha256,
        "development_datasets": {
            name: {
                "path": _recorded_path(output_dir / f"{name}.jsonl", output_dir),
                "sha256": split_manifest[name]["sha256"],
                "identity_manifest_sha256": split_manifest[name]["identity_manifest_sha256"],
            }
            for name in ("train", "calibration")
        },
        "training_contract": {
            "architectures": ["linear", "mlp"],
            "mlp": [18, 32, 1],
            "activation": "Tanh",
            "optimizer": "Adam",
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "batch_size": 512,
            "max_epochs": 200,
            "patience": 15,
            "seed": 20260819,
        },
        "checkpoint_inventory": inventory,
        "checkpoint_inventory_sha256": inventory_sha256,
        "source_inventory": _source_inventory(base=output_dir),
        "selected_architecture": selected_architecture,
        "temperature": temperature.temperature,
        "confidence_threshold": threshold.threshold,
        "validation": validation,
        "calibration_precision": threshold.precision,
        "calibration_coverage": threshold.coverage,
    }
    freeze_path = output_dir / "model_freeze.json"
    temporary_freeze = freeze_path.with_suffix(".json.tmp")
    temporary_freeze.write_text(
        json.dumps(freeze_payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_freeze.replace(freeze_path)

    # Protocol-v1 opened item indices 0..9 before freeze and 100..109 with the
    # pre-CPA passing-geometry defect.  Protocol-v2 uses the disjoint, never
    # previously evaluated item indices 200..209.
    test_path = output_dir / "test_frozen.jsonl"
    split_manifest["test"] = {
        "seed_base": 800_000,
        "per_cell": test_per_cell,
        "item_offset": 200,
        **generate_dataset_file(
            test_path,
            seed_base=800_000,
            per_cell=test_per_cell,
            item_offset=200,
            checkpoints=checkpoints,
            checkpoint_inventory_sha256=inventory_sha256,
            config_sha256=config_sha256,
            config=config,
        ),
    }
    manifest_payload = {
        "protocol_version": 2,
        "teacher_version": "first_post_cpa_v2",
        "config": _recorded_path(config_path, output_dir),
        "config_sha256": config_sha256,
        "checkpoint_root": _recorded_path(checkpoint_root, output_dir),
        "checkpoint_inventory": inventory,
        "checkpoint_inventory_sha256": inventory_sha256,
        "source_inventory": _source_inventory(base=output_dir),
        "artifact": _recorded_path(artifact_path, output_dir),
        "artifact_sha256": artifact_sha256,
        "splits": split_manifest,
        "forbidden_seed_domains": ["4000-4059", "500000-599999", ">=1000000"],
        "quarantined_artifacts": [
            {
                "path": _recorded_path(path, output_dir),
                "sha256": _file_sha256(path),
                "item_offset": offset,
                "reason": reason,
            }
            for path, offset, reason in (
                (
                    ROOT / "results/confidence_rank_gate/test.jsonl",
                    0,
                    "opened before the protocol-v1 model freeze; never used for fitting, calibration, or evaluation",
                ),
                (
                    ROOT / "results/confidence_rank_gate/test_frozen.jsonl",
                    100,
                    "evaluated with the superseded pre-CPA passing-geometry teacher; excluded from protocol-v2",
                ),
            )
            if path.is_file()
        ],
    }
    (output_dir / "split_manifest.json").write_text(
        json.dumps(manifest_payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    test_rows = _read_jsonl(test_path)
    test = dataset_arrays(test_rows)

    # The held-out test domain is touched only after architecture, temperature,
    # confidence threshold, and artifact bytes have been frozen above.
    test_logits = predict_logits(selected_model, _normalized(test.features, mean, scale))
    test_probabilities = _sigmoid(test_logits / temperature.temperature)
    test_report, gate_metrics = _evaluate_test(
        test_probabilities, test, threshold=threshold.threshold
    )
    verdict = offline_gate_verdict(gate_metrics)
    report = {
        "protocol_version": 2,
        "teacher_version": "first_post_cpa_v2",
        "verdict": verdict,
        "no_rl_training": True,
        "frozen_test_subdomain_opened_after_freeze": True,
        "frozen_test_item_offset": 200,
        "selected_architecture": selected_architecture,
        "validation": validation,
        "calibration": {
            "temperature": temperature.temperature,
            "uncalibrated_nll": temperature.uncalibrated_nll,
            "calibrated_nll": temperature.calibrated_nll,
            "confidence_threshold": threshold.threshold,
            "high_confidence_precision": threshold.precision,
            "high_confidence_coverage": threshold.coverage,
        },
        "artifact": _recorded_path(artifact_path, output_dir),
        "artifact_sha256": artifact_sha256,
        "test": test_report,
    }
    temporary_report = report_path.with_suffix(".json.tmp")
    temporary_report.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary_report.replace(report_path)
    markdown = [
        "# Confidence Ranking Offline Gate",
        "",
        f"**Verdict:** `{verdict}`",
        "",
        f"Selected scorer: `{selected_architecture}`; temperature `{temperature.temperature:.6f}`; "
        f"confidence threshold `{threshold.threshold:.6f}`.",
        "",
        "The protocol-v2 test subdomain (item indices 200..209) was opened only after model selection and calibration. No RL training ran.",
        "",
        "## Frozen gate metrics",
        "",
    ]
    markdown.extend(f"- `{key}`: `{value}`" for key, value in gate_metrics.items())
    (output_dir / "REPORT.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"verdict": verdict, "gate_metrics": gate_metrics},
            indent=2,
            allow_nan=False,
        ),
        flush=True,
    )
    return report


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/confidence_rank_gate_v2"
    )
    parser.add_argument(
        "--checkpoint-root", type=Path, default=ROOT / "results/setloss_confirm5"
    )
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/setloss_confirm5.yaml"
    )
    parser.add_argument("--train-per-cell", type=int, default=20)
    parser.add_argument("--calibration-per-cell", type=int, default=10)
    parser.add_argument("--test-per-cell", type=int, default=10)
    args = parser.parse_args(list(argv) if argv is not None else None)
    if min(args.train_per_cell, args.calibration_per_cell, args.test_per_cell) <= 0:
        parser.error("per-cell counts must be positive")
    report = run_offline_gate(
        output_dir=args.output,
        checkpoint_root=args.checkpoint_root,
        config_path=args.config,
        train_per_cell=args.train_per_cell,
        calibration_per_cell=args.calibration_per_cell,
        test_per_cell=args.test_per_cell,
    )
    return 0 if report["verdict"] == "OFFLINE_GATE_PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
