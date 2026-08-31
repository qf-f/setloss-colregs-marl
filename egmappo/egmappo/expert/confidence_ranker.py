"""Training-only confidence ranking primitives for SETLOSS.

The functions in this module deliberately separate the counterfactual teacher
from the learned scorer.  Teacher targets may use simulator projections;
runtime scorer features may use only the decentralized two-ship observation
and the encounter class derived from that same observation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn

from egmappo.env.colregs import EncounterType, relative_bearing
from egmappo.env.kinematics import (
    HARD_STARBOARD,
    STARBOARD,
    STRAIGHT,
    VesselState,
    step_kinematics,
)


OFFLINE_DIFFICULTIES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
OFFLINE_ORIENTATIONS = ("axis", "random")
OFFLINE_ENCOUNTERS = ("head_on", "crossing", "overtaking")
TWO_SHIP_OBSERVATION_DIM = 15
RANK_FEATURE_DIM = 18


@dataclass(frozen=True)
class OfflineScenarioSpec:
    encounter: str
    difficulty: float
    orientation: str
    scenario_seed: int


@dataclass(frozen=True)
class ActionProjection:
    action: int
    minimum_separation: float
    separation_ok: bool
    passing_ok: bool | None
    clipped_clearance: float
    cumulative_reward: float


@dataclass(frozen=True)
class PairwiseTeacherTarget:
    preferred_action: int | None
    reason: str
    safety_critical: bool

    @property
    def hard_preferred(self) -> bool | None:
        if self.preferred_action is None:
            return None
        return self.preferred_action == HARD_STARBOARD


@dataclass(frozen=True)
class ProjectionSpec:
    goal: tuple[float, float]
    horizon: int = 12
    dt: float = 1.0
    r_max: float = 0.10
    yaw_time_constant: float = 5.0
    d_safe: float = 6.0
    d_cpa_risk: float = 12.0
    safety_radius: float = 2.0
    goal_radius: float = 8.0
    progress_coef: float = 0.1
    collision_penalty: float = 10.0
    time_cost: float = 0.01
    control_cost: float = 0.002
    goal_reward: float = 10.0


@dataclass(frozen=True)
class RankPrediction:
    preferred_action: int
    preferred_probability: float
    confidence: float
    active: bool


class RankNetwork(nn.Module):
    """Fixed-capacity pairwise ranker used by the offline gate and runtime."""

    def __init__(self, architecture: str):
        super().__init__()
        if architecture not in ("linear", "mlp"):
            raise ValueError("architecture must be 'linear' or 'mlp'")
        self.architecture = architecture
        self.hidden = (
            nn.Sequential(nn.Linear(RANK_FEATURE_DIM, 32), nn.Tanh())
            if architecture == "mlp"
            else None
        )
        self.output = nn.Linear(32 if architecture == "mlp" else RANK_FEATURE_DIM, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = self.hidden(features) if self.hidden is not None else features
        return self.output(hidden).squeeze(-1)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_rank_artifact(
    path: str | Path,
    *,
    model: RankNetwork,
    feature_mean: np.ndarray,
    feature_scale: np.ndarray,
    temperature: float,
    confidence_threshold: float,
    metadata: dict[str, object],
) -> str:
    destination = Path(path)
    mean = np.asarray(feature_mean, dtype=np.float32)
    scale = np.asarray(feature_scale, dtype=np.float32)
    if mean.shape != (RANK_FEATURE_DIM,) or scale.shape != (RANK_FEATURE_DIM,):
        raise ValueError("feature normalization must have shape [18]")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0.0):
        raise ValueError("feature normalization must be finite with positive scale")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be positive and finite")
    if not 0.5 <= confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold must be in [0.5, 1.0]")
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "architecture": model.architecture,
            "input_dim": RANK_FEATURE_DIM,
            "state_dict": model.state_dict(),
            "feature_mean": mean,
            "feature_scale": scale,
            "temperature": float(temperature),
            "confidence_threshold": float(confidence_threshold),
            "metadata": dict(metadata),
        },
        destination,
    )
    return _sha256(destination)


class ConfidenceRanker:
    def __init__(
        self,
        *,
        model: RankNetwork,
        feature_mean: np.ndarray,
        feature_scale: np.ndarray,
        temperature: float,
        confidence_threshold: float,
        metadata: dict[str, object],
    ):
        self.model = model.eval()
        self.feature_mean = np.asarray(feature_mean, dtype=np.float32)
        self.feature_scale = np.asarray(feature_scale, dtype=np.float32)
        self.temperature = float(temperature)
        self.confidence_threshold = float(confidence_threshold)
        self.metadata = dict(metadata)

    @classmethod
    def from_artifact(
        cls, path: str | Path, *, expected_sha256: str | None = None
    ) -> "ConfidenceRanker":
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"missing confidence ranker artifact: {source}")
        actual_sha256 = _sha256(source)
        if expected_sha256 is not None and actual_sha256.lower() != expected_sha256.lower():
            raise ValueError("confidence ranker artifact SHA-256 mismatch")
        payload = torch.load(source, map_location="cpu", weights_only=False)
        if payload.get("format_version") != 1 or payload.get("input_dim") != RANK_FEATURE_DIM:
            raise ValueError("unsupported confidence ranker artifact format or input dimension")
        model = RankNetwork(str(payload["architecture"]))
        model.load_state_dict(payload["state_dict"])
        mean = np.asarray(payload["feature_mean"], dtype=np.float32)
        scale = np.asarray(payload["feature_scale"], dtype=np.float32)
        temperature = float(payload["temperature"])
        threshold = float(payload["confidence_threshold"])
        if mean.shape != (RANK_FEATURE_DIM,) or scale.shape != (RANK_FEATURE_DIM,):
            raise ValueError("artifact feature normalization must have shape [18]")
        if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0.0):
            raise ValueError("artifact feature normalization is invalid")
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError("artifact temperature must be positive and finite")
        if not 0.5 <= threshold <= 1.0:
            raise ValueError("artifact confidence threshold must be in [0.5, 1.0]")
        return cls(
            model=model,
            feature_mean=mean,
            feature_scale=scale,
            temperature=temperature,
            confidence_threshold=threshold,
            metadata=dict(payload.get("metadata", {})),
        )

    def predict(
        self, observation: np.ndarray | Iterable[float], encounter: EncounterType
    ) -> RankPrediction:
        features = build_rank_features(observation, encounter)
        normalized = (features - self.feature_mean) / self.feature_scale
        with torch.no_grad():
            logit = float(
                self.model(torch.as_tensor(normalized, dtype=torch.float32).unsqueeze(0)).item()
            )
        hard_probability = 1.0 / (1.0 + math.exp(-logit / self.temperature))
        preferred_action = HARD_STARBOARD if hard_probability >= 0.5 else STARBOARD
        preferred_probability = max(hard_probability, 1.0 - hard_probability)
        return RankPrediction(
            preferred_action=preferred_action,
            preferred_probability=float(preferred_probability),
            confidence=float(abs(2.0 * hard_probability - 1.0)),
            active=bool(preferred_probability >= self.confidence_threshold),
        )


def offline_scenario_grid(
    seed_base: int,
    *,
    per_cell: int,
    item_offset: int = 0,
    difficulties: Iterable[float] = OFFLINE_DIFFICULTIES,
    encounters: Iterable[str] = OFFLINE_ENCOUNTERS,
    orientations: Iterable[str] = OFFLINE_ORIENTATIONS,
) -> list[OfflineScenarioSpec]:
    """Build a deterministic grid inside one 100,000-seed offline domain."""
    if per_cell <= 0:
        raise ValueError("per_cell must be positive")
    if item_offset < 0 or item_offset + per_cell > 1_000:
        raise ValueError("item_offset and per_cell must stay within one 1000-seed cell")
    if seed_base < 600_000 or seed_base >= 900_000 or seed_base % 100_000:
        raise ValueError("seed_base must be one of 600000, 700000, or 800000")
    rows: list[OfflineScenarioSpec] = []
    for orientation_index, orientation in enumerate(tuple(orientations)):
        for encounter_index, encounter in enumerate(tuple(encounters)):
            for difficulty_index, difficulty in enumerate(tuple(difficulties)):
                for item_index in range(item_offset, item_offset + per_cell):
                    seed = (
                        seed_base
                        + orientation_index * 50_000
                        + encounter_index * 12_000
                        + difficulty_index * 1_000
                        + item_index
                    )
                    if seed >= seed_base + 100_000:
                        raise ValueError("offline scenario grid exceeds its seed domain")
                    rows.append(
                        OfflineScenarioSpec(
                            encounter=str(encounter),
                            difficulty=float(difficulty),
                            orientation=str(orientation),
                            scenario_seed=int(seed),
                        )
                    )
    if len({row.scenario_seed for row in rows}) != len(rows):
        raise ValueError("offline scenario grid contains duplicate seeds")
    return rows


def build_rank_features(
    observation: np.ndarray | Iterable[float], encounter: EncounterType
) -> np.ndarray:
    """Return scorer input derived only from actor-visible state."""
    values = np.asarray(observation, dtype=np.float32)
    if values.shape != (TWO_SHIP_OBSERVATION_DIM,):
        raise ValueError("confidence ranking requires a 15-element two-ship observation")
    encounter_order = (
        EncounterType.HEAD_ON,
        EncounterType.CROSSING,
        EncounterType.OVERTAKING,
    )
    if encounter not in encounter_order:
        raise ValueError("confidence ranking supports head_on, crossing, and overtaking")
    one_hot = np.zeros(3, dtype=np.float32)
    one_hot[encounter_order.index(encounter)] = 1.0
    return np.concatenate((values.copy(), one_hot))


def _continuous_minimum_separation(
    own_states: list[VesselState], target_states: list[VesselState]
) -> float:
    best = math.inf
    for own0, own1, target0, target1 in zip(
        own_states,
        own_states[1:],
        target_states,
        target_states[1:],
    ):
        px0, py0 = own0.x - target0.x, own0.y - target0.y
        px1, py1 = own1.x - target1.x, own1.y - target1.y
        dx, dy = px1 - px0, py1 - py0
        denominator = dx * dx + dy * dy
        fraction = (
            0.0
            if denominator <= 1e-12
            else max(0.0, min(1.0, -(px0 * dx + py0 * dy) / denominator))
        )
        best = min(best, math.hypot(px0 + fraction * dx, py0 + fraction * dy))
    if len(own_states) == 1:
        best = math.hypot(
            own_states[0].x - target_states[0].x,
            own_states[0].y - target_states[0].y,
        )
    return float(best)


def _tcpa(own: VesselState, target: VesselState) -> float:
    px, py = target.x - own.x, target.y - own.y
    vx = target.speed * math.cos(target.heading) - own.speed * math.cos(own.heading)
    vy = target.speed * math.sin(target.heading) - own.speed * math.sin(own.heading)
    speed_squared = vx * vx + vy * vy
    if speed_squared <= 1e-9:
        return math.inf
    return float(-(px * vx + py * vy) / speed_squared)


def _passing_geometry(
    encounter: EncounterType,
    own_states: list[VesselState],
    target_states: list[VesselState],
) -> bool | None:
    resolved_indices = [
        index
        for index, (own, target) in enumerate(zip(own_states[1:], target_states[1:]), start=1)
        if _tcpa(own, target) <= 0.0
    ]
    if not resolved_indices:
        return None
    # Passing side is a post-CPA outcome.  The globally closest sampled state
    # can still be immediately before CPA and can therefore report the wrong
    # side of the target.  Use the first state whose instantaneous TCPA has
    # resolved instead; this is deterministic and never consults a pre-CPA
    # geometry sample.
    closest = resolved_indices[0]
    if encounter is EncounterType.HEAD_ON:
        return bool(relative_bearing(own_states[closest], target_states[closest]) > 0.0)
    if encounter is EncounterType.CROSSING:
        bearing = relative_bearing(target_states[closest], own_states[closest])
        return bool(abs(bearing) > math.pi / 2.0)
    if encounter is EncounterType.OVERTAKING:
        target = target_states[-1]
        own = own_states[-1]
        direction_x = math.cos(target.heading)
        direction_y = math.sin(target.heading)
        return bool((own.x - target.x) * direction_x + (own.y - target.y) * direction_y > 0.0)
    raise ValueError(f"unsupported encounter: {encounter}")


def project_candidate_action(
    own: VesselState,
    target: VesselState,
    *,
    action: int,
    encounter: EncounterType,
    spec: ProjectionSpec,
) -> ActionProjection:
    """Hold one candidate action while the target maintains course and speed."""
    if action not in (STARBOARD, HARD_STARBOARD):
        raise ValueError("counterfactual ranking only projects starboard actions")
    if spec.horizon <= 0:
        raise ValueError("projection horizon must be positive")
    own_states = [own]
    target_states = [target]
    previous_goal_distance = math.hypot(spec.goal[0] - own.x, spec.goal[1] - own.y)
    cumulative_reward = 0.0
    goal_paid = previous_goal_distance <= spec.goal_radius
    for _ in range(spec.horizon):
        next_own = step_kinematics(
            own_states[-1],
            action,
            dt=spec.dt,
            r_max=spec.r_max,
            yaw_time_constant=spec.yaw_time_constant,
        )
        next_target = step_kinematics(
            target_states[-1],
            STRAIGHT,
            dt=spec.dt,
            r_max=spec.r_max,
            yaw_time_constant=spec.yaw_time_constant,
        )
        own_states.append(next_own)
        target_states.append(next_target)
        collision = (
            math.hypot(next_own.x - next_target.x, next_own.y - next_target.y)
            < 2.0 * spec.safety_radius
        )
        if not goal_paid:
            goal_distance = math.hypot(spec.goal[0] - next_own.x, spec.goal[1] - next_own.y)
            cumulative_reward += spec.progress_coef * (previous_goal_distance - goal_distance)
            cumulative_reward -= spec.time_cost
            cumulative_reward -= spec.control_cost * abs(action - STRAIGHT)
            if goal_distance <= spec.goal_radius:
                cumulative_reward += spec.goal_reward
                goal_paid = True
            previous_goal_distance = goal_distance
        if collision:
            cumulative_reward -= spec.collision_penalty
            break
    minimum_separation = _continuous_minimum_separation(own_states, target_states)
    return ActionProjection(
        action=int(action),
        minimum_separation=minimum_separation,
        separation_ok=bool(minimum_separation >= spec.d_safe),
        passing_ok=_passing_geometry(encounter, own_states, target_states),
        clipped_clearance=float(min(minimum_separation, spec.d_cpa_risk)),
        cumulative_reward=float(cumulative_reward),
    )


def compare_starboard_actions(
    soft: ActionProjection,
    hard: ActionProjection,
    *,
    epsilon: float = 1e-6,
) -> PairwiseTeacherTarget:
    """Choose a starboard magnitude without scalarizing conflicting safety facts."""
    if soft.action != STARBOARD or hard.action != HARD_STARBOARD:
        raise ValueError("expected SOFT_STBD and HARD_STBD projections")
    if epsilon < 0.0:
        raise ValueError("epsilon must be non-negative")

    soft_qualitative = [bool(soft.separation_ok)]
    hard_qualitative = [bool(hard.separation_ok)]
    if soft.passing_ok is not None and hard.passing_ok is not None:
        soft_qualitative.append(bool(soft.passing_ok))
        hard_qualitative.append(bool(hard.passing_ok))
    soft_better = any(a and not b for a, b in zip(soft_qualitative, hard_qualitative))
    hard_better = any(b and not a for a, b in zip(soft_qualitative, hard_qualitative))
    safety_critical = soft_better or hard_better
    if soft_better and hard_better:
        return PairwiseTeacherTarget(None, "qualitative_conflict", safety_critical=True)
    if soft_better:
        return PairwiseTeacherTarget(STARBOARD, "qualitative_dominance", safety_critical)
    if hard_better:
        return PairwiseTeacherTarget(HARD_STARBOARD, "qualitative_dominance", safety_critical)

    clearance_delta = hard.clipped_clearance - soft.clipped_clearance
    if abs(clearance_delta) > epsilon:
        preferred = HARD_STARBOARD if clearance_delta > 0.0 else STARBOARD
        return PairwiseTeacherTarget(preferred, "clipped_clearance", safety_critical)

    reward_delta = hard.cumulative_reward - soft.cumulative_reward
    if abs(reward_delta) > epsilon:
        preferred = HARD_STARBOARD if reward_delta > 0.0 else STARBOARD
        return PairwiseTeacherTarget(preferred, "base_reward", safety_critical)
    return PairwiseTeacherTarget(None, "numerical_tie", safety_critical)
