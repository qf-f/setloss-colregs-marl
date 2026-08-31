"""Process-based COLREGs compliance.

The previous metric asked a single static question at the end of the episode
("is the target now on my port side?"). A policy could satisfy it by turning
away and never returning, which produced episodes with
``success=0, collision=0, compliance=1``.

This module replaces that with a *process* assessment over the risk window:

    enter risk  ->  correct, substantial, timely alteration
                ->  adequate separation maintained
                ->  correct passing geometry
                ->  risk clears
                ->  vessel resumes towards its goal

and reports two separable outcomes:

    rule_adherence     the manoeuvre was COLREGs-correct
    compliant_success  rule_adherence AND collision-free AND task completed

``compliant_success`` is a conjunction, so "turn away and flee" cannot earn it:
that episode fails both ``resumed_to_goal`` and ``success``.

Angle convention (repository-wide): heading is CCW from +x, so a STARBOARD
alteration DECREASES heading.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Mapping, Sequence

from egmappo.env.kinematics import VesselState, wrap_to_pi


@dataclass(frozen=True)
class RuleAdherenceSpec:
    d_safe: float = 6.0            # required minimum separation (m)
    d_cpa_risk: float = 12.0       # CPA below this with TCPA>0 opens the risk window
    min_alteration_deg: float = 10.0   # "substantial" action, Rule 8
    late_tcpa: float = 5.0         # an alteration begun after this is not "early"
    resume_tolerance: float = 1.0  # m of goal progress required after risk clears
    resume_heading_deg: float = 60.0   # must actually be pointing at the goal at the end


@dataclass
class EpisodeRecord:
    encounter: str                                   # head_on | crossing | overtaking
    states: Mapping[str, Sequence[VesselState]]      # per-agent state history
    goals: Mapping[str, tuple[float, float]]
    goal_radius: float
    collided: bool
    own: str = "agent_0"
    target: str = "agent_1"
    obligation: str = "give_way"                     # of `own`


@dataclass
class AdherenceResult:
    encounter: str
    risk_window: tuple[int, int] | None
    min_separation: float
    collision_free: bool
    manoeuvre_correct: bool
    separation_ok: bool
    passing_side_correct: bool
    resumed_to_goal: bool
    rule_adherent: bool
    net_alteration_deg: float
    reasons: list[str] = field(default_factory=list)


def _cpa_tcpa(a: VesselState, b: VesselState) -> tuple[float, float]:
    px, py = b.x - a.x, b.y - a.y
    vx = b.speed * math.cos(b.heading) - a.speed * math.cos(a.heading)
    vy = b.speed * math.sin(b.heading) - a.speed * math.sin(a.heading)
    s2 = vx * vx + vy * vy
    if s2 <= 1e-9:
        return math.hypot(px, py), math.inf
    t = -(px * vx + py * vy) / s2
    if t < 0.0:
        return math.hypot(px, py), t
    return math.hypot(px + vx * t, py + vy * t), t


def _segment_min_distance(a: Sequence[VesselState], b: Sequence[VesselState]) -> float:
    """Continuous-time minimum separation (not just at sampling instants)."""
    best = math.inf
    n = min(len(a), len(b))
    for k in range(n - 1):
        p0 = (a[k].x - b[k].x, a[k].y - b[k].y)
        p1 = (a[k + 1].x - b[k + 1].x, a[k + 1].y - b[k + 1].y)
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        den = dx * dx + dy * dy
        u = 0.0 if den < 1e-12 else max(0.0, min(1.0, -(p0[0] * dx + p0[1] * dy) / den))
        best = min(best, math.hypot(p0[0] + u * dx, p0[1] + u * dy))
    if n == 1:
        best = math.hypot(a[0].x - b[0].x, a[0].y - b[0].y)
    return best


def _risk_window(own, tgt, spec) -> tuple[int, int] | None:
    """From first risk detection until the vessels are past CPA.

    The window must NOT close as soon as CPA grows, otherwise a correct early
    alteration would close the window before the alteration is observable and
    every compliant episode would be scored as "no manoeuvre".
    """
    n = min(len(own), len(tgt))
    start = None
    for k in range(n):
        cpa, tcpa = _cpa_tcpa(own[k], tgt[k])
        if tcpa > 0.0 and cpa < spec.d_cpa_risk:
            start = k
            break
    if start is None:
        return None
    end = n - 1
    for k in range(start + 1, n):
        _, tcpa = _cpa_tcpa(own[k], tgt[k])
        if tcpa <= 0.0:          # past closest approach: risk resolved
            end = k
            break
    return (start, end)


def _relative_bearing(a: VesselState, b: VesselState) -> float:
    return wrap_to_pi(math.atan2(b.y - a.y, b.x - a.x) - a.heading)


def assess_episode(rec: EpisodeRecord, spec: RuleAdherenceSpec | None = None) -> AdherenceResult:
    spec = spec or RuleAdherenceSpec()
    own = list(rec.states[rec.own])
    tgt = list(rec.states[rec.target])
    reasons: list[str] = []

    min_sep = _segment_min_distance(own, tgt)
    collision_free = not rec.collided
    if not collision_free:
        reasons.append("collision")
    separation_ok = min_sep >= spec.d_safe
    if not separation_ok:
        reasons.append(f"min_separation_{min_sep:.2f}m_below_{spec.d_safe}m")

    window = _risk_window(own, tgt, spec)
    if window is None:
        # No encounter developed: nothing to comply with. Adherence is vacuous.
        return AdherenceResult(
            encounter=rec.encounter, risk_window=None, min_separation=min_sep,
            collision_free=collision_free, manoeuvre_correct=True,
            separation_ok=separation_ok, passing_side_correct=True,
            resumed_to_goal=True,
            rule_adherent=collision_free and separation_ok,
            net_alteration_deg=0.0, reasons=reasons or ["no_risk_window"],
        )

    start, end = window
    # The avoidance action must happen BEFORE closest approach; anything after
    # CPA is the return leg and must not be counted as an avoidance manoeuvre.
    cpa_k = min(range(start, min(end + 1, len(own))),
                key=lambda k: math.hypot(own[k].x - tgt[k].x, own[k].y - tgt[k].y))
    h0 = own[start].heading
    # signed alteration during the window; negative = starboard in this convention
    deltas = [wrap_to_pi(own[k].heading - h0) for k in range(start, cpa_k + 1)]
    net = max(deltas, key=abs)
    net_deg = math.degrees(net)
    need = math.radians(spec.min_alteration_deg)

    # --- 1. correct, substantial, timely manoeuvre -------------------------
    if rec.encounter in ("head_on", "crossing"):
        # starboard required -> heading must DECREASE
        substantial = min(deltas) <= -need
        first = next((k for k in range(start, cpa_k + 1)
                      if wrap_to_pi(own[k].heading - h0) <= -need), None)
    else:  # overtaking: either side is permitted (Rule 13), but action is required
        substantial = max(abs(d) for d in deltas) >= need
        first = next((k for k in range(start, cpa_k + 1)
                      if abs(wrap_to_pi(own[k].heading - h0)) >= need), None)
    manoeuvre_correct = bool(substantial)
    if not manoeuvre_correct:
        reasons.append("no_starboard_manoeuvre" if rec.encounter != "overtaking"
                       else "no_keep_clear_manoeuvre")
    elif first is not None:
        _, tcpa_at_action = _cpa_tcpa(own[first], tgt[first])
        if tcpa_at_action < spec.late_tcpa:
            manoeuvre_correct = False
            reasons.append(f"alteration_too_late_tcpa_{tcpa_at_action:.1f}s")

    # --- 2. passing geometry ----------------------------------------------
    if rec.encounter == "head_on":
        # port-to-port: at CPA the target lies to port (positive relative bearing)
        passing_side_correct = _relative_bearing(own[cpa_k], tgt[cpa_k]) > 0.0
        if not passing_side_correct:
            reasons.append("not_port_to_port")
    elif rec.encounter == "crossing":
        # give-way vessel passes astern of the stand-on vessel
        rel = _relative_bearing(tgt[cpa_k], own[cpa_k])
        passing_side_correct = abs(rel) > math.pi / 2.0
        if not passing_side_correct:
            reasons.append("crossed_ahead_of_stand_on")
    else:
        dx = tgt[-1].x - tgt[0].x
        dy = tgt[-1].y - tgt[0].y
        n = math.hypot(dx, dy)
        ahead = 0.0 if n <= 1e-8 else (
            ((own[-1].x - tgt[-1].x) * dx + (own[-1].y - tgt[-1].y) * dy) / n)
        passing_side_correct = ahead > 0.0
        if not passing_side_correct:
            reasons.append("overtaking_not_completed")

    # --- 3. resume towards the goal once the risk has cleared -------------
    gx, gy = rec.goals[rec.own]
    d_at_clear = math.hypot(gx - own[end].x, gy - own[end].y)
    tail = own[end:] or [own[-1]]
    reached = min(math.hypot(gx - s.x, gy - s.y) for s in tail) <= rec.goal_radius
    last = own[-1]
    d_last = math.hypot(gx - last.x, gy - last.y)
    goal_bearing_error = abs(wrap_to_pi(math.atan2(gy - last.y, gx - last.x) - last.heading))
    heading_home = goal_bearing_error <= math.radians(spec.resume_heading_deg)
    made_progress = (d_at_clear - d_last) > spec.resume_tolerance
    resumed_to_goal = bool(reached or (made_progress and heading_home))
    if not resumed_to_goal:
        reasons.append("did_not_resume_to_goal")

    rule_adherent = bool(
        collision_free and separation_ok and manoeuvre_correct
        and passing_side_correct and resumed_to_goal
    )
    return AdherenceResult(
        encounter=rec.encounter, risk_window=window, min_separation=min_sep,
        collision_free=collision_free, manoeuvre_correct=manoeuvre_correct,
        separation_ok=separation_ok, passing_side_correct=passing_side_correct,
        resumed_to_goal=resumed_to_goal, rule_adherent=rule_adherent,
        net_alteration_deg=net_deg, reasons=reasons,
    )


def compliant_success(success: bool, collision_free: bool, rule_adherent: bool) -> bool:
    """CS = Success AND CollisionFree AND RuleAdherent."""
    return bool(success and collision_free and rule_adherent)
