"""Continuously-parameterised HARD held-out evaluation scenarios.

The training/evaluation family in ``scenarios.py`` has one qualitative geometry
per encounter class plus a small translation jitter, so a competent policy
saturates it (success 1.000, sd 0.000). Nothing can be compared at the ceiling.

This family instead *specifies the encounter* and back-solves the initial state,
so the realised geometry equals the requested geometry exactly:

    given own state (p_o, psi_o, v_o), target heading psi_t and speed v_t,
    let  w = v_t*u(psi_t) - v_o*u(psi_o)          (relative velocity)
    put  p = -w*T + c*n_hat,   n_hat unit, n_hat . w = 0
    then TCPA = -(p.w)/|w|^2 = T   and   CPA = |p + w*T| = c    exactly.

A single scalar ``difficulty`` in [0,1] then moves, continuously:

    TCPA               30 s -> 10 s      (later entry, less time to act)
    initial CPA        12 m ->  1 m      (closer to a real collision course)
    heading jitter      0   -> +-25 deg
    speed asymmetry     0   -> +-30 %
    crossing angle     90   -> uniform in 90 +- 60 deg
    overtaking ratio   1.15 -> 1.80

Seeds live in [500000, 600000), disjoint from both the training domain
(>= 1_000_000) and the original evaluation seeds (4000-4059).
"""
from __future__ import annotations

import math
from typing import Literal

import numpy as np

from .scenarios import Scenario, VesselSpec

HardKind = Literal["head_on", "crossing", "overtaking"]
SEED_BASE = 500_000
SEED_LIMIT = 600_000
OFFLINE_SEED_BASE = 600_000
OFFLINE_SEED_LIMIT = 900_000


def _u(a: float) -> tuple[float, float]:
    return math.cos(a), math.sin(a)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def difficulty_profile(d: float) -> dict[str, float]:
    if not 0.0 <= d <= 1.0:
        raise ValueError("difficulty must be in [0, 1]")
    return {
        # Calibrated against reference controllers, not guessed. The collision
        # threshold is 2*safety_radius = 4 m and the compliance line is 6 m, so
        # a CPA ramp that starts at 12 m leaves the first four levels passable
        # by doing nothing at all. Starting at 6 m makes every level demand
        # action: d>=0.0 already violates the compliance margin, and the
        # collision threshold is crossed at d~0.33.
        # TCPA floor is set by the vessel, not by taste: with yaw_time_constant=5
        # and r_max=0.1 it takes ~5 s to reach the 10 deg "substantial alteration"
        # threshold, and Rule 8 assessment additionally requires >=5 s of TCPA
        # remaining at that moment. A floor below ~12 s makes rule adherence
        # physically unsatisfiable, which was measured: the reference controller
        # scored alteration_too_late on 100% of episodes at tcpa=8 s.
        "tcpa": _lerp(28.0, 12.0, d),
        "cpa": _lerp(6.0, 0.0, d),
        "heading_jitter_deg": _lerp(0.0, 25.0, d),
        "speed_asym": _lerp(0.0, 0.30, d),
        "crossing_spread_deg": _lerp(0.0, 60.0, d),
        "overtake_ratio": _lerp(1.15, 1.80, d),
    }


AXIS_HEADINGS = (0.0, math.pi / 2.0, math.pi, -math.pi / 2.0)


def generate_hard_scenario(
    kind: HardKind,
    difficulty: float,
    seed: int,
    orientation: str = "axis",
) -> Scenario:
    if not SEED_BASE <= seed < SEED_LIMIT:
        raise ValueError(f"hard-evaluation seeds must be in [{SEED_BASE}, {SEED_LIMIT})")
    return _generate_scenario_geometry(kind, difficulty, seed, orientation)


def generate_offline_scenario(
    kind: HardKind,
    difficulty: float,
    seed: int,
    orientation: str = "axis",
) -> Scenario:
    """Generate the same geometry family in preregistered offline-only domains."""
    if not OFFLINE_SEED_BASE <= seed < OFFLINE_SEED_LIMIT:
        raise ValueError(
            f"offline-ranking seeds must be in [{OFFLINE_SEED_BASE}, {OFFLINE_SEED_LIMIT})"
        )
    return _generate_scenario_geometry(kind, difficulty, seed, orientation)


def _generate_scenario_geometry(
    kind: HardKind,
    difficulty: float,
    seed: int,
    orientation: str,
) -> Scenario:
    p = difficulty_profile(difficulty)
    rng = np.random.default_rng(seed)

    base_speed = 5.0
    # Orientation is a SEPARATE factor, not part of the difficulty scalar: the
    # training family only ever uses axis-aligned headings (0, pi/2, pi), so a
    # random world orientation is a distribution shift rather than a harder
    # geometry. Keeping them separate lets the two effects be decomposed.
    if orientation == "axis":
        psi_o = float(rng.choice(AXIS_HEADINGS))
    elif orientation == "random":
        psi_o = float(rng.uniform(-math.pi, math.pi))
    else:
        raise ValueError("orientation must be 'axis' or 'random'")
    jitter = math.radians(p["heading_jitter_deg"])
    asym = p["speed_asym"]

    if kind == "head_on":
        # COLREGs Rule 14 head-on is defined within ~13 deg of reciprocal, so an
        # unbounded jitter silently converts the cell into a crossing. Cap it.
        head_on_jitter = min(jitter, math.radians(11.0))
        psi_t = psi_o + math.pi + float(rng.uniform(-head_on_jitter, head_on_jitter))
        v_o = base_speed * (1.0 + float(rng.uniform(-asym, asym)))
        v_t = base_speed * (1.0 + float(rng.uniform(-asym, asym)))
        side = 1.0                                          # target ends to port
    elif kind == "crossing":
        spread = math.radians(p["crossing_spread_deg"])
        angle = math.pi / 2.0 + float(rng.uniform(-spread, spread))
        psi_t = psi_o + angle + float(rng.uniform(-jitter, jitter))
        v_o = base_speed * (1.0 + float(rng.uniform(-asym, asym)))
        v_t = base_speed * (1.0 + float(rng.uniform(-asym, asym)))
        side = -1.0                                         # target approaches from starboard
    elif kind == "overtaking":
        psi_t = psi_o + float(rng.uniform(-jitter, jitter)) * 0.5
        v_t = base_speed * (1.0 + float(rng.uniform(-asym, asym)) * 0.5)
        v_o = v_t * p["overtake_ratio"]
        side = float(rng.choice([-1.0, 1.0]))
    else:
        raise ValueError(f"unknown hard scenario kind: {kind}")

    uo, ut = _u(psi_o), _u(psi_t)
    wx = v_t * ut[0] - v_o * uo[0]
    wy = v_t * ut[1] - v_o * uo[1]
    w = math.hypot(wx, wy)
    if w < 1e-6:                                            # degenerate: no relative motion
        raise ValueError("degenerate relative velocity; resample the seed")
    nx, ny = -wy / w, wx / w                                # unit normal to w
    T, c = p["tcpa"], p["cpa"]
    px = -wx * T + side * c * nx
    py = -wy * T + side * c * ny

    ox, oy = 0.0, 0.0
    tx, ty = ox + px, oy + py
    # goals well beyond CPA, along each vessel's initial course
    # Time budget: generous slack lets a policy make an enormous detour and
    # still arrive, which hides the "resume to goal" failure mode. Keep it tight.
    run = (T + 12.0)
    own = VesselSpec(ox, oy, psi_o, v_o, ox + uo[0] * v_o * run, oy + uo[1] * v_o * run)
    tgt = VesselSpec(tx, ty, psi_t, v_t, tx + ut[0] * v_t * run, ty + ut[1] * v_t * run)
    return Scenario(kind=kind, vessels=(own, tgt))


def realised_geometry(s: Scenario) -> dict[str, float]:
    """Recompute CPA / TCPA / speed ratio from the produced scenario."""
    a, b = s.vessels[:2]
    px, py = b.x - a.x, b.y - a.y
    wx = b.speed * math.cos(b.heading) - a.speed * math.cos(a.heading)
    wy = b.speed * math.sin(b.heading) - a.speed * math.sin(a.heading)
    w2 = wx * wx + wy * wy
    t = -(px * wx + py * wy) / w2
    return {
        "tcpa": t,
        "cpa": math.hypot(px + wx * t, py + wy * t),
        "range": math.hypot(px, py),
        "speed_ratio": a.speed / b.speed,
        "heading_diff_deg": math.degrees(abs(((b.heading - a.heading + math.pi) % (2 * math.pi)) - math.pi)),
    }


def hard_suite(difficulties, per_cell: int, kinds=("head_on", "crossing", "overtaking"),
               orientations=("axis",)):
    """Deterministic (kind, difficulty, orientation, seed) grid.

    Identical for every policy, so all comparisons are paired at the scenario level.
    """
    out = []
    for oi, orient in enumerate(orientations):
        for ki, kind in enumerate(kinds):
            for di, d in enumerate(difficulties):
                for i in range(per_cell):
                    seed = SEED_BASE + oi * 50_000 + ki * 12_000 + di * 1_000 + i
                    out.append((kind, float(d), orient, seed))
    return out
