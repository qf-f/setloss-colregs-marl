from __future__ import annotations

import numpy as np
import pytest

from egmappo.env.multiship_env import MultiShipEnv
from egmappo.env.colregs import EncounterType
from egmappo.eval.colregs_compliance import RuleAdherenceSpec
from egmappo.expert.rule_expert import (
    ExpertOutput,
    RuleExpert,
    encounter_guidance_weight,
)


def _set_cpa(observation: np.ndarray, cpa: float) -> np.ndarray:
    updated = observation.copy()
    updated[11] = cpa / 100.0
    updated[12] = 0.20  # positive TCPA, within the legacy trigger window
    return updated


def test_risk_gate_overtaking_safe_state_abstains() -> None:
    env = MultiShipEnv(n_ships=2)
    observations, _ = env.reset(seed=2)

    expert = RuleExpert(n_neighbors=1, magnitude_mode="encounter", risk_gate="encounter_cpa6")

    output = expert.act(_set_cpa(observations["agent_0"], 8.0))

    assert output == ExpertOutput(action=2, mask=0)


def test_risk_gate_overtaking_dangerous_state_keeps_original_action() -> None:
    env = MultiShipEnv(n_ships=2)
    observations, _ = env.reset(seed=2)

    old = RuleExpert(n_neighbors=1, magnitude_mode="encounter")
    gated = RuleExpert(n_neighbors=1, magnitude_mode="encounter", risk_gate="encounter_cpa6")

    assert gated.act(_set_cpa(observations["agent_0"], 5.0)) == old.act(
        _set_cpa(observations["agent_0"], 5.0)
    ) == ExpertOutput(action=3, mask=1)


def test_risk_gate_preserves_head_on_and_crossing_trigger() -> None:
    env = MultiShipEnv(n_ships=2)
    head_on, _ = env.reset(seed=0)
    crossing, _ = env.reset(seed=1)
    gated = RuleExpert(n_neighbors=1, magnitude_mode="encounter", risk_gate="encounter_cpa6")

    assert gated.act(head_on["agent_0"]).mask == 1
    assert gated.act(crossing["agent_0"]).mask == 1


def test_graded_cpa_weight_uses_existing_boundaries_without_changing_c7_action() -> None:
    env = MultiShipEnv(n_ships=2)
    observations, _ = env.reset(seed=2)
    graded = RuleExpert(n_neighbors=1, magnitude_mode="encounter", risk_gate="graded_cpa")
    legacy = RuleExpert(n_neighbors=1, magnitude_mode="encounter", risk_gate="legacy")
    d_safe = RuleAdherenceSpec().d_safe
    threshold = RuleExpert.LEGACY_CPA_THRESHOLD_M

    assert encounter_guidance_weight(EncounterType.OVERTAKING, threshold) == 0.0

    for cpa, expected_weight in (
        (threshold - 0.01, 0.0025),
        ((threshold + d_safe) / 2.0, 0.5),
        (d_safe, 1.0),
        (d_safe - 1.0, 1.0),
    ):
        observation = _set_cpa(observations["agent_0"], cpa)
        old = legacy.act(observation)
        output = graded.act(observation)
        assert output.action == old.action == 3
        assert output.mask == old.mask == 1
        assert output.guidance_weight == pytest.approx(expected_weight, abs=1e-6)


def test_graded_cpa_preserves_full_weight_for_head_on_and_crossing() -> None:
    env = MultiShipEnv(n_ships=2)
    head_on, _ = env.reset(seed=0)
    crossing, _ = env.reset(seed=1)
    graded = RuleExpert(n_neighbors=1, magnitude_mode="encounter", risk_gate="graded_cpa")

    assert graded.act(head_on["agent_0"]).guidance_weight == 1.0
    assert graded.act(crossing["agent_0"]).guidance_weight == 1.0


def test_graded_cpa_has_no_floor_parameter_and_rejects_unknown_mode() -> None:
    assert "risk_weight_floor" not in RuleExpert.__init__.__code__.co_varnames
    with pytest.raises(ValueError):
        RuleExpert(n_neighbors=1, risk_gate="unknown")
