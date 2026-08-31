"""Seeded encounter scenario generation.

Each ``generate_scenario`` call now produces a *continuously randomised* geometry
within the requested encounter class, instead of one fixed geometry per class plus
a small translation jitter. The realised encounter is back-solved from a requested
(TCPA, CPA) pair the same way the HARD held-out family is (see ``hard_scenarios``),
so every seed is a genuinely different, well-posed encounter rather than one of
three canonical layouts.

Motivation (recorded so this is not silently reverted): the previous generator
drew a single scalar ``lateral ~ U(-4, 4)`` and hard-coded everything else, so the
60 evaluation seeds were really 3 fixed geometries x a translation. Success values
collapsed onto multiples of 1/3 and the effective sample size was 3, which is the
root cause of the "significant at 3 seeds, gone at 10 seeds" instability. This file
gives both training and the held-out evaluation genuine geometric diversity
(initial range, approach angle, speed asymmetry, heading perturbation, and a graded
CPA/TCPA difficulty), while keeping every generated scenario a *correctly
classified* COLREGs encounter.

Nothing about the environment dynamics, reward, observation, algorithm, or expert
changes. The public API (``generate_scenario``, ``split_scenario_seeds``,
``VesselSpec``, ``Scenario``) is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np


ScenarioKind = Literal["head_on", "crossing", "overtaking"]

# Training/eval headings stay axis-aligned, as before. The observation is built
# from relative position/velocity/bearing, so world orientation is a pure
# distribution shift (measured to be ~free); keeping it fixed here means the
# diversity we add is genuine *encounter* geometry, not a coordinate rotation.
AXIS_HEADINGS = (0.0, math.pi / 2.0, math.pi, -math.pi / 2.0)

# Conservative bands (narrower than the HARD suite on purpose): every draw must
# remain an unambiguously classified encounter, because unit tests and the risk
# expert both rely on classify_encounter agreeing with the requested kind. The
# HARD suite deliberately pushes past these limits to break the ceiling.
_TRAIN_DIFFICULTY = (0.00, 0.90)   # drawn per scenario; spans genuinely-safe (CPA~6m) to collision-course
_BASE_SPEED = 5.0


@dataclass(frozen=True)
class VesselSpec:
    x: float
    y: float
    heading: float
    speed: float
    goal_x: float
    goal_y: float


@dataclass(frozen=True)
class Scenario:
    kind: ScenarioKind
    vessels: tuple[VesselSpec, ...]


def _u(angle: float) -> tuple[float, float]:
    return math.cos(angle), math.sin(angle)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _training_profile(d: float) -> dict[str, float]:
    """Map a difficulty scalar to continuous geometry parameters.

    Kept intentionally milder than ``hard_scenarios.difficulty_profile``:
    - CPA never starts at a value that makes "do nothing" safe for the whole band,
      and never reaches 0 (that is the HARD suite's job);
    - crossing spread stays <=30 deg so the heading difference never drops below
      45 deg and the cell can never be silently reclassified as overtaking;
    - head-on jitter is capped at 11 deg (< the 13 deg Rule 14 cone).
    """
    return {
        "tcpa": _lerp(28.0, 14.0, d),
        "cpa": _lerp(6.0, 1.0, d),
        "heading_jitter_deg": _lerp(0.0, 15.0, d),
        "speed_asym": _lerp(0.0, 0.25, d),
        "crossing_spread_deg": _lerp(0.0, 30.0, d),
        "overtake_ratio": _lerp(1.20, 1.70, d),
    }


def _backsolve_pair(
    kind: ScenarioKind, psi_o: float, rng: np.random.Generator, p: dict[str, float]
) -> tuple[VesselSpec, VesselSpec]:
    """Own vessel at the origin on heading ``psi_o``; target back-solved so the
    realised (TCPA, CPA) equals the requested pair exactly.

    Returns absolute VesselSpecs (goals placed along each initial course, beyond
    CPA). Positions are NOT scaled here; ``generate_scenario`` applies
    ``initial_distance_scale`` to positions only, leaving goals fixed.
    """
    jitter = math.radians(p["heading_jitter_deg"])
    asym = p["speed_asym"]

    if kind == "head_on":
        head_on_jitter = min(jitter, math.radians(11.0))
        psi_t = psi_o + math.pi + float(rng.uniform(-head_on_jitter, head_on_jitter))
        v_o = _BASE_SPEED * (1.0 + float(rng.uniform(-asym, asym)))
        v_t = _BASE_SPEED * (1.0 + float(rng.uniform(-asym, asym)))
        side = float(rng.choice((-1.0, 1.0)))
    elif kind == "crossing":
        spread = math.radians(p["crossing_spread_deg"])
        angle = math.pi / 2.0 + float(rng.uniform(-spread, spread))
        psi_t = psi_o + angle + float(rng.uniform(-jitter, jitter))
        v_o = _BASE_SPEED * (1.0 + float(rng.uniform(-asym, asym)))
        v_t = _BASE_SPEED * (1.0 + float(rng.uniform(-asym, asym)))
        side = -1.0                                    # target approaches from starboard -> own gives way
    elif kind == "overtaking":
        psi_t = psi_o + float(rng.uniform(-jitter, jitter)) * 0.5
        v_t = _BASE_SPEED * (1.0 + float(rng.uniform(-asym, asym)) * 0.5)
        v_o = v_t * p["overtake_ratio"]                # own is the faster overtaker, from astern
        side = float(rng.choice((-1.0, 1.0)))
    else:
        raise ValueError(f"unknown scenario kind: {kind}")

    uo, ut = _u(psi_o), _u(psi_t)
    wx = v_t * ut[0] - v_o * uo[0]
    wy = v_t * ut[1] - v_o * uo[1]
    w = math.hypot(wx, wy)
    if w < 1e-6:                                        # degenerate: no relative motion
        raise ValueError("degenerate relative velocity; resample the seed")
    nx, ny = -wy / w, wx / w                            # unit normal to relative velocity
    T, c = p["tcpa"], p["cpa"]
    px = -wx * T + side * c * nx
    py = -wy * T + side * c * ny

    run = T + 12.0                                      # goal a course-length beyond CPA (tight, no huge-detour slack)
    own = VesselSpec(0.0, 0.0, psi_o, v_o, uo[0] * v_o * run, uo[1] * v_o * run)
    tgt = VesselSpec(px, py, psi_t, v_t, px + ut[0] * v_t * run, py + ut[1] * v_t * run)
    return own, tgt


def _third_vessel(psi_o: float, rng: np.random.Generator, p: dict[str, float]) -> VesselSpec:
    """A third ship crossing the interaction zone, randomised but well-posed.

    Placed on the axis perpendicular to own's heading, closing toward the region
    where the primary pair reaches CPA, so the 3-ship case is a real multi-way
    interaction rather than a distant bystander.
    """
    T = p["tcpa"]
    approach = psi_o + math.pi / 2.0 * float(rng.choice((-1.0, 1.0)))
    ua = _u(approach)
    v = _BASE_SPEED * (1.0 + float(rng.uniform(-p["speed_asym"], p["speed_asym"])))
    # crossing point near own's forward CPA region, with lateral/temporal jitter
    lead = _u(psi_o)
    cx = lead[0] * v * T * float(rng.uniform(0.4, 0.8)) + float(rng.uniform(-4.0, 4.0))
    cy = lead[1] * v * T * float(rng.uniform(0.4, 0.8)) + float(rng.uniform(-4.0, 4.0))
    start = (cx - ua[0] * v * T, cy - ua[1] * v * T)
    run = T + 12.0
    return VesselSpec(start[0], start[1], approach, v, start[0] + ua[0] * v * run, start[1] + ua[1] * v * run)


def generate_scenario(
    kind: ScenarioKind,
    n_ships: int,
    rng: np.random.Generator,
    initial_distance_scale: float = 1.0,
) -> Scenario:
    if n_ships not in (2, 3):
        raise ValueError("n_ships must be 2 or 3")
    if initial_distance_scale <= 0.0:
        raise ValueError("initial_distance_scale must be positive")

    d = float(rng.uniform(*_TRAIN_DIFFICULTY))
    p = _training_profile(d)
    psi_o = float(rng.choice(AXIS_HEADINGS))
    own, tgt = _backsolve_pair(kind, psi_o, rng, p)
    vessels = [own, tgt]
    if n_ships == 3:
        vessels.append(_third_vessel(psi_o, rng, p))

    # Translate the whole scene by a random world offset. This changes nothing
    # about the encounter (CPA/TCPA/bearings are all relative) but keeps starting
    # positions from collapsing onto a single point, so the scenario set has
    # positional as well as geometric diversity.
    ox = float(rng.uniform(-8.0, 8.0))
    oy = float(rng.uniform(-8.0, 8.0))
    vessels = [
        VesselSpec(v.x + ox, v.y + oy, v.heading, v.speed, v.goal_x + ox, v.goal_y + oy)
        for v in vessels
    ]

    # Apply initial_distance_scale to starting positions only; goals stay fixed
    # (a denser encounter, same destinations) -- preserves prior semantics.
    vessels = [
        VesselSpec(
            v.x * initial_distance_scale,
            v.y * initial_distance_scale,
            v.heading,
            v.speed,
            v.goal_x,
            v.goal_y,
        )
        for v in vessels
    ]
    return Scenario(kind=kind, vessels=tuple(vessels))


def split_scenario_seeds(train_start: int, eval_start: int, count: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if count <= 0:
        raise ValueError("count must be positive")
    train = tuple(range(train_start, train_start + count))
    evaluation = tuple(range(eval_start, eval_start + count))
    if not set(train).isdisjoint(evaluation):
        raise ValueError("training and evaluation scenario seeds overlap")
    return train, evaluation
