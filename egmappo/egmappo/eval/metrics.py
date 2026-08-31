"""Trajectory-only safety and COLREG outcome metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence
import math

from egmappo.env.colregs import EncounterType, Obligation


@dataclass(frozen=True)
class EncounterGeometry:
    own_agent: str
    target_agent: str
    encounter: EncounterType
    obligation: Obligation


def _min_pair_distance(first: Sequence[tuple[float, float]], second: Sequence[tuple[float, float]]) -> float:
    return min(
        math.hypot(a[0] - b[0], a[1] - b[1])
        for a, b in zip(first, second)
    )


def _forward_projection(
    point: tuple[float, float], origin: tuple[float, float], target_path: Sequence[tuple[float, float]]
) -> float:
    direction_x = target_path[-1][0] - target_path[0][0]
    direction_y = target_path[-1][1] - target_path[0][1]
    norm = math.hypot(direction_x, direction_y)
    if norm <= 1e-8:
        return 0.0
    return ((point[0] - origin[0]) * direction_x + (point[1] - origin[1]) * direction_y) / norm


def _path_direction(path: Sequence[tuple[float, float]]) -> tuple[float, float]:
    if len(path) < 2:
        return (0.0, 0.0)
    for start, end in zip(path, path[1:]):
        direction_x = end[0] - start[0]
        direction_y = end[1] - start[1]
        norm = math.hypot(direction_x, direction_y)
        if norm > 1e-8:
            return (direction_x / norm, direction_y / norm)
    return (0.0, 0.0)


def _signed_lateral_offset(
    own: Sequence[tuple[float, float]], target: Sequence[tuple[float, float]]
) -> float:
    direction_x, direction_y = _path_direction(own)
    relative_x = target[-1][0] - own[-1][0]
    relative_y = target[-1][1] - own[-1][1]
    return direction_x * relative_y - direction_y * relative_x


def compliance_geometric(
    trajectory: Mapping[str, Sequence[tuple[float, float]]],
    encounter_geometry: Sequence[EncounterGeometry],
    *,
    d_safe: float = 10.0,
) -> float:
    """Return the fraction of encounter constraints satisfied by trajectories."""
    if not encounter_geometry:
        return 1.0
    scores = []
    for encounter in encounter_geometry:
        own = trajectory[encounter.own_agent]
        target = trajectory[encounter.target_agent]
        safe = _min_pair_distance(own, target) >= d_safe
        if not safe:
            scores.append(0.0)
            continue
        if encounter.encounter is EncounterType.OVERTAKING:
            completed = _forward_projection(own[-1], target[-1], target) > 0.0
            scores.append(1.0 if completed else 0.0)
        elif encounter.encounter is EncounterType.CROSSING:
            # A give-way vessel must finish behind the stand-on vessel. The
            # crossing fixture and generated scenes use the target's forward
            # x direction; safe separation remains the primary requirement.
            completed_behind = _forward_projection(own[-1], target[-1], target) <= 0.0
            scores.append(1.0 if completed_behind else 0.0)
        elif encounter.encounter is EncounterType.HEAD_ON:
            # A head-on encounter is compliant only when the target finishes
            # on own ship's port side, indicating a starboard alteration.
            scores.append(1.0 if _signed_lateral_offset(own, target) > 0.0 else 0.0)
        else:
            scores.append(0.0)
    return float(sum(scores) / len(scores))
