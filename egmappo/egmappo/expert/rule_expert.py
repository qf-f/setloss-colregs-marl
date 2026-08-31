"""COLREGs rule expert using only the decentralized actor observation."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Iterable, Mapping

import numpy as np

from egmappo.env.colregs import EncounterType, Obligation, classify_encounter
from egmappo.env.kinematics import HARD_STARBOARD, STRAIGHT, STARBOARD, wrap_to_pi
from egmappo.eval.colregs_compliance import RuleAdherenceSpec
from egmappo.env.scenarios import VesselSpec


LEGACY_CPA_THRESHOLD_M = 10.0
OBS_DISTANCE_SCALE_M = 100.0
SAFE_DISTANCE_M = RuleAdherenceSpec().d_safe


@dataclass(frozen=True)
class ExpertOutput:
    action: int
    mask: int
    guidance_weight: float = field(default=1.0, compare=False)
    allowed_actions: tuple[int, ...] = field(default=(), compare=False)
    encounter: EncounterType | None = field(default=None, compare=False)

    @property
    def a_expert(self) -> int:
        return self.action

    @property
    def m(self) -> int:
        return self.mask

    @property
    def w(self) -> float:
        return self.guidance_weight


class ExpertLabelBatch(dict):
    def __init__(self, *args, expert_id: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.expert_id = expert_id


class RuleExpert:
    """Conservative COLREGs expert; inactive or ambiguous cases are masked."""

    #: C7 -- action magnitude by encounter class, taken directly from the G1
    #: counterfactual audit (P(action is optimal | expert active)):
    #:   head_on    HARD_STARBOARD 0.715  vs STARBOARD 0.000
    #:   crossing   HARD_STARBOARD 0.655  vs STARBOARD 0.000
    #:   overtaking STARBOARD      1.000  vs HARD_STARBOARD 0.000
    ENCOUNTER_MAGNITUDE = {
        EncounterType.HEAD_ON: HARD_STARBOARD,
        EncounterType.CROSSING: HARD_STARBOARD,
        EncounterType.OVERTAKING: STARBOARD,
    }
    LEGACY_CPA_THRESHOLD_M = LEGACY_CPA_THRESHOLD_M
    RISK_GATES = frozenset(("legacy", "encounter_cpa6", "graded_cpa"))

    def __init__(
        self,
        n_neighbors: int,
        supervised_encounters: Iterable[EncounterType] | None = None,
        magnitude_mode: str = "fixed",
        risk_gate: str = "legacy",
        overtaking_allowed_set: bool = False,
        overtaking_allowed_actions: tuple[int, ...] | None = None,
        shield_d: float = 14.0,
        shield_tcpa: float = 40.0,
        shield_d_hard: float = 6.0,
        shield_tcpa_hard: float = 30.0,
        overtaking_commit_steps: int = 0,
        overtaking_commit_min_deg: float = 0.0,
    ):
        if n_neighbors not in (1, 2):
            raise ValueError("n_neighbors must be 1 or 2")
        if magnitude_mode not in ("fixed", "encounter"):
            raise ValueError("magnitude_mode must be 'fixed' or 'encounter'")
        if risk_gate not in self.RISK_GATES:
            raise ValueError(f"risk_gate must be one of {sorted(self.RISK_GATES)}")
        self.magnitude_mode = magnitude_mode
        self.risk_gate = risk_gate
        self.overtaking_allowed_set = bool(overtaking_allowed_set)
        if overtaking_allowed_actions is not None:
            actions = tuple(int(action) for action in overtaking_allowed_actions)
            if not actions or len(set(actions)) != len(actions):
                raise ValueError("overtaking_allowed_actions must be non-empty and unique")
            if any(action < 0 or action > 4 for action in actions):
                raise ValueError("overtaking_allowed_actions must contain actions in [0, 4]")
            self.overtaking_allowed_actions = actions
        else:
            self.overtaking_allowed_actions = None
        if shield_d <= 0 or shield_tcpa <= 0 or shield_d_hard <= 0 or shield_tcpa_hard <= 0:
            raise ValueError("shield thresholds must be positive")
        self.shield_d = float(shield_d)
        self.shield_tcpa = float(shield_tcpa)
        self.shield_d_hard = float(shield_d_hard)
        self.shield_tcpa_hard = float(shield_tcpa_hard)
        if overtaking_commit_steps < 0:
            raise ValueError("overtaking_commit_steps must be non-negative")
        if overtaking_commit_min_deg < 0:
            raise ValueError("overtaking_commit_min_deg must be non-negative")
        self.overtaking_commit_steps = int(overtaking_commit_steps)
        self.overtaking_commit_min_deg = float(overtaking_commit_min_deg)
        self._overtaking_commitments: dict[str, dict[str, float | int]] = {}
        self.n_neighbors = n_neighbors
        self.observation_dim = 6 + 9 * n_neighbors
        if supervised_encounters is None:
            supervised_encounters = (
                EncounterType.OVERTAKING,
                EncounterType.HEAD_ON,
                EncounterType.CROSSING,
            )
        self.supervised_encounters = frozenset(supervised_encounters)

    def reset_shield(self) -> None:
        """Clear per-episode shield commitment state."""
        self._overtaking_commitments.clear()

    def shield_admissible(
        self,
        obs_i: np.ndarray | Iterable[float],
        agent_id: str | None = None,
    ) -> np.ndarray:
        """Return the runtime action mask for the conservative shield.

        The mask is deliberately independent of the soft supervision fields. It
        activates only for an unambiguous give-way encounter inside the shield
        risk window, and always leaves at least one starboard action available.
        """
        observation = np.asarray(obs_i, dtype=np.float32)
        if observation.shape != (self.observation_dim,):
            raise ValueError(
                f"expected observation shape {(self.observation_dim,)}, got {observation.shape}"
            )
        own_speed = float(observation[0]) * 10.0
        own_heading = math.atan2(float(observation[1]), float(observation[2]))
        own = VesselSpec(0.0, 0.0, own_heading, own_speed, 0.0, 0.0)
        encounters = []
        obligations = []
        reverse_encounters = []
        reverse_obligations = []
        risk = []
        hard = []
        own_vx = own_speed * math.cos(own_heading)
        own_vy = own_speed * math.sin(own_heading)
        for index in range(self.n_neighbors):
            start = 6 + 9 * index
            rel_x, rel_y = float(observation[start]) * 100.0, float(observation[start + 1]) * 100.0
            rel_vx, rel_vy = float(observation[start + 2]) * 10.0, float(observation[start + 3]) * 10.0
            target_vx, target_vy = own_vx + rel_vx, own_vy + rel_vy
            target_speed = math.hypot(target_vx, target_vy)
            target_heading = math.atan2(target_vy, target_vx) if target_speed > 1e-8 else own_heading
            result = classify_encounter(
                own,
                VesselSpec(rel_x, rel_y, target_heading, target_speed, rel_x, rel_y),
            )
            target = VesselSpec(rel_x, rel_y, target_heading, target_speed, rel_x, rel_y)
            reverse = classify_encounter(target, own)
            cpa = float(observation[start + 5]) * OBS_DISTANCE_SCALE_M
            tcpa = float(observation[start + 6]) * 100.0
            encounters.append(result.encounter)
            obligations.append(result.obligation)
            reverse_encounters.append(reverse.encounter)
            reverse_obligations.append(reverse.obligation)
            risk.append(cpa < self.shield_d and 0.0 < tcpa <= self.shield_tcpa)
            hard.append(cpa < self.shield_d_hard or tcpa < self.shield_tcpa_hard)
        commitment_key = str(agent_id) if agent_id is not None else None
        released_commitment = False
        if commitment_key is not None and commitment_key in self._overtaking_commitments:
            commitment = self._overtaking_commitments[commitment_key]
            turn_deg = max(
                0.0,
                -math.degrees(
                    wrap_to_pi(own_heading - float(commitment["start_heading"]))
                ),
            )
            still_overtaking = (
                encounters
                and all(encounter is EncounterType.OVERTAKING for encounter in encounters)
                and all(reverse_obligation is Obligation.STAND_ON for reverse_obligation in reverse_obligations)
            )
            reached_turn = (
                self.overtaking_commit_min_deg > 0.0
                and turn_deg >= self.overtaking_commit_min_deg
            )
            remaining = int(commitment["remaining"])
            if still_overtaking and not reached_turn and remaining > 0:
                commitment["remaining"] = remaining - 1
                return np.asarray([False, False, False, False, True], dtype=np.bool_)
            self._overtaking_commitments.pop(commitment_key, None)
            released_commitment = True
        if not (
            encounters
            and len(set(encounters)) == 1
            and all(reverse_encounter is encounters[0] for reverse_encounter in reverse_encounters)
            and all(risk)
            and all(obligation in (Obligation.GIVE_WAY, Obligation.STAND_ON) for obligation in obligations)
            and len(set(obligations)) == 1
        ):
            return np.ones(5, dtype=np.bool_)
        obligation = obligations[0]
        # A stand-on mask is valid only when the counterpart is actually
        # give-way. Two stand-on classifications are an ambiguous transient
        # geometry (often caused by a turn out of head-on), so leave both ships
        # unconstrained instead of locking either one into Rule 17.
        if obligation is Obligation.STAND_ON and not all(
            reverse_obligation is Obligation.GIVE_WAY
            for reverse_obligation in reverse_obligations
        ):
            return np.ones(5, dtype=np.bool_)
        if commitment_key is not None and self.overtaking_commit_steps > 0 and not released_commitment:
            remaining = self._overtaking_commitments.get(commitment_key)
            if (
                remaining is None
                and
                encounters[0] is EncounterType.OVERTAKING
                and obligation is Obligation.GIVE_WAY
                and all(reverse_obligation is Obligation.STAND_ON for reverse_obligation in reverse_obligations)
            ):
                self._overtaking_commitments[commitment_key] = {
                    "remaining": self.overtaking_commit_steps - 1,
                    "start_heading": own_heading,
                }
                return np.asarray([False, False, False, False, True], dtype=np.bool_)
        if obligation is Obligation.GIVE_WAY:
            return np.asarray(
                [False, False, False, False, True], dtype=np.bool_
            ) if any(hard) else np.asarray(
                [False, False, False, True, True], dtype=np.bool_
            )
        # Rule 17: stand-on holds course in the normal risk window; in
        # extremis it may manoeuvre, but port turns remain inadmissible.
        return np.asarray([False, False, True, True, True], dtype=np.bool_) if any(hard) else np.asarray(
            [False, False, True, False, False], dtype=np.bool_
        )

    def act(self, obs_i: np.ndarray | Iterable[float]) -> ExpertOutput:
        observation = np.asarray(obs_i, dtype=np.float32)
        if observation.shape != (self.observation_dim,):
            raise ValueError(
                f"expected observation shape {(self.observation_dim,)}, got {observation.shape}"
            )
        own_speed = float(observation[0]) * 10.0
        own_heading = math.atan2(float(observation[1]), float(observation[2]))
        own = VesselSpec(0.0, 0.0, own_heading, own_speed, 0.0, 0.0)
        obligations: list[Obligation] = []
        encounters: list[EncounterType] = []
        active_conflicts: list[bool] = []
        risk_conflicts: list[bool] = []
        guidance_weights: list[float] = []
        own_vx = own_speed * math.cos(own_heading)
        own_vy = own_speed * math.sin(own_heading)
        for index in range(self.n_neighbors):
            start = 6 + 9 * index
            rel_x, rel_y = float(observation[start]) * 100.0, float(observation[start + 1]) * 100.0
            rel_vx, rel_vy = float(observation[start + 2]) * 10.0, float(observation[start + 3]) * 10.0
            target_vx, target_vy = own_vx + rel_vx, own_vy + rel_vy
            target_speed = math.hypot(target_vx, target_vy)
            target_heading = math.atan2(target_vy, target_vx) if target_speed > 1e-8 else own_heading
            target = VesselSpec(rel_x, rel_y, target_heading, target_speed, rel_x, rel_y)
            result = classify_encounter(own, target)
            obligations.append(result.obligation)
            encounters.append(result.encounter)
            cpa_normalized = float(observation[start + 5])
            tcpa_normalized = float(observation[start + 6])
            cpa_m = cpa_normalized * OBS_DISTANCE_SCALE_M
            active_conflicts.append(
                cpa_m < LEGACY_CPA_THRESHOLD_M and 0.0 < tcpa_normalized <= 1.0
            )
            risk_conflicts.append(
                self.risk_gate != "encounter_cpa6"
                or encounter_risk_gate(encounters[-1], cpa_m)
            )
            guidance_weights.append(
                encounter_guidance_weight(encounters[-1], cpa_m)
                if self.risk_gate == "graded_cpa"
                else 1.0
            )

        # Every supervised pair must be an unambiguous active give-way case.
        classes = set(encounters)
        output_encounter = next(iter(classes)) if len(classes) == 1 else None
        if (
            obligations
            and all(obligation is Obligation.GIVE_WAY for obligation in obligations)
            and all(encounter in self.supervised_encounters for encounter in encounters)
            and all(active_conflicts)
            and all(risk_conflicts)
        ):
            guidance_weight = float(min(guidance_weights))
            if all(
                encounter in (EncounterType.HEAD_ON, EncounterType.CROSSING)
                for encounter in encounters
            ):
                allowed_actions = (STARBOARD, HARD_STARBOARD)
            elif all(encounter is EncounterType.OVERTAKING for encounter in encounters):
                if self.overtaking_allowed_actions is not None:
                    allowed_actions = self.overtaking_allowed_actions
                elif self.overtaking_allowed_set:
                    allowed_actions = (STRAIGHT, STARBOARD)
                else:
                    allowed_actions = ()
            else:
                allowed_actions = ()
            if self.magnitude_mode == "fixed":
                return ExpertOutput(
                    action=STARBOARD,
                    mask=1,
                    guidance_weight=guidance_weight,
                    allowed_actions=allowed_actions,
                    encounter=output_encounter,
                )
            # Encounter-conditioned magnitude. With one neighbour there is exactly
            # one encounter; with two, fall back to the conservative soft rudder
            # unless both neighbours agree on the class.
            if len(classes) == 1:
                action = self.ENCOUNTER_MAGNITUDE.get(next(iter(classes)), STARBOARD)
            else:
                action = STARBOARD
            return ExpertOutput(
                action=int(action),
                mask=1,
                guidance_weight=guidance_weight,
                allowed_actions=allowed_actions,
                encounter=output_encounter,
            )
        return ExpertOutput(
            action=STRAIGHT,
            mask=0,
            guidance_weight=0.0,
            encounter=output_encounter,
        )


def encounter_risk_gate(encounter: EncounterType, cpa: float) -> bool:
    """Return whether the encounter-specific risk gate permits supervision.

    The old CPA/TCPA applicability window remains the outer gate. This helper
    only adds the final overtaking applicability check; action selection stays
    entirely in ``RuleExpert.ENCOUNTER_MAGNITUDE``.
    """
    if encounter is EncounterType.OVERTAKING:
        return float(cpa) < SAFE_DISTANCE_M
    return True


def encounter_guidance_weight(encounter: EncounterType, cpa: float) -> float:
    """Return the parameter-free graded C7 influence for one encounter."""
    if encounter is not EncounterType.OVERTAKING:
        return 1.0
    span = LEGACY_CPA_THRESHOLD_M - SAFE_DISTANCE_M
    if span <= 0.0:
        raise RuntimeError("legacy CPA threshold must exceed RuleAdherenceSpec.d_safe")
    return float(
        max(0.0, min(1.0, (LEGACY_CPA_THRESHOLD_M - float(cpa)) / span))
    )


def matched_expert_labels(
    expert: RuleExpert, observations: Mapping[str, np.ndarray | Iterable[float]]
) -> ExpertLabelBatch:
    """Produce one matched label batch; the caller passes the same object to RS and EG."""
    return ExpertLabelBatch(
        {agent: expert.act(observation) for agent, observation in observations.items()},
        expert_id=id(expert),
    )
