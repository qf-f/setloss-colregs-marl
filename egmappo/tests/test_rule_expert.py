import numpy as np

from egmappo.env.multiship_env import MultiShipEnv
from egmappo.env.hard_scenarios import generate_hard_scenario
from egmappo.env.colregs import EncounterType
from egmappo.env.kinematics import HARD_STARBOARD, STRAIGHT, STARBOARD
from egmappo.expert.rule_expert import ExpertOutput, RuleExpert


def test_crossing_only_give_way_gets_starboard_supervision():
    env = MultiShipEnv(n_ships=2)
    observations, _ = env.reset(seed=1)  # seed 1 selects crossing
    expert = RuleExpert(n_neighbors=1)
    assert expert.act(observations["agent_0"]) == ExpertOutput(action=3, mask=1)
    assert expert.act(observations["agent_1"]).mask == 0


def test_head_on_gives_both_agents_starboard_supervision():
    env = MultiShipEnv(n_ships=2)
    observations, _ = env.reset(seed=0)
    expert = RuleExpert(n_neighbors=1)
    assert expert.act(observations["agent_0"]) == ExpertOutput(action=3, mask=1)
    assert expert.act(observations["agent_1"]) == ExpertOutput(action=3, mask=1)


def test_overtaking_only_faster_behind_vessel_is_supervised():
    env = MultiShipEnv(n_ships=2)
    observations, _ = env.reset(seed=2)
    expert = RuleExpert(n_neighbors=1)
    assert expert.act(observations["agent_0"]) == ExpertOutput(action=3, mask=1)
    assert expert.act(observations["agent_1"]).mask == 0


def test_restricted_mask_excludes_overtaking_supervision():
    env = MultiShipEnv(n_ships=2)
    observations, _ = env.reset(seed=2)
    expert = RuleExpert(
        n_neighbors=1,
        supervised_encounters=(EncounterType.HEAD_ON, EncounterType.CROSSING),
    )
    assert expert.act(observations["agent_0"]) == ExpertOutput(action=2, mask=0)


def test_restricted_mask_keeps_head_on_and_crossing_supervision():
    env = MultiShipEnv(n_ships=2)
    head_on, _ = env.reset(seed=0)
    crossing, _ = env.reset(seed=1)
    expert = RuleExpert(
        n_neighbors=1,
        supervised_encounters=(EncounterType.HEAD_ON, EncounterType.CROSSING),
    )
    assert expert.act(head_on["agent_0"]) == ExpertOutput(action=3, mask=1)
    assert expert.act(crossing["agent_0"]) == ExpertOutput(action=3, mask=1)


def test_conflicting_three_ship_obligations_are_not_supervised():
    env = MultiShipEnv(n_ships=3)
    observations, _ = env.reset(seed=1)
    expert = RuleExpert(n_neighbors=2)
    output = expert.act(observations["agent_0"])
    assert output == ExpertOutput(action=2, mask=0)


def test_expert_reads_only_fixed_observation_shape():
    expert = RuleExpert(n_neighbors=1)
    with np.testing.assert_raises(ValueError):
        expert.act(np.zeros(6, dtype=np.float32))


def test_resolved_or_distant_encounter_is_masked_out():
    env = MultiShipEnv(n_ships=2)
    observations, _ = env.reset(seed=1)
    distant = observations["agent_0"].copy()
    distant[11] = 0.5  # CPA = 50 m, above active conflict threshold
    assert RuleExpert(n_neighbors=1).act(distant).mask == 0


def test_set_expert_allows_both_starboard_magnitudes_for_head_on_and_crossing():
    env = MultiShipEnv(n_ships=2)
    expert = RuleExpert(n_neighbors=1, magnitude_mode="encounter")
    head_on, _ = env.reset(seed=0)
    crossing, _ = env.reset(seed=1)

    assert expert.act(head_on["agent_0"]).allowed_actions == (
        STARBOARD,
        HARD_STARBOARD,
    )
    assert expert.act(crossing["agent_0"]).allowed_actions == (
        STARBOARD,
        HARD_STARBOARD,
    )
    assert expert.act(crossing["agent_1"]).allowed_actions == ()


def test_set_expert_abstains_for_overtaking_without_changing_one_hot_label():
    env = MultiShipEnv(n_ships=2)
    observations, _ = env.reset(seed=2)
    output = RuleExpert(n_neighbors=1).act(observations["agent_0"])

    assert output.action == STARBOARD
    assert output.mask == 1
    assert output.allowed_actions == ()
    assert output.encounter is EncounterType.OVERTAKING


def test_set_expert_allows_straight_or_starboard_for_overtaking_when_enabled():
    env = MultiShipEnv(n_ships=2)
    observations, _ = env.reset(seed=2)
    output = RuleExpert(
        n_neighbors=1,
        overtaking_allowed_set=True,
    ).act(observations["agent_0"])

    assert output.action == STARBOARD
    assert output.mask == 1
    assert output.allowed_actions == (STRAIGHT, STARBOARD)
    assert output.encounter is EncounterType.OVERTAKING


def test_set_expert_uses_configured_overtaking_action_set():
    env = MultiShipEnv(n_ships=2)
    observations, _ = env.reset(seed=2)
    output = RuleExpert(
        n_neighbors=1,
        overtaking_allowed_actions=(STARBOARD, HARD_STARBOARD),
    ).act(observations["agent_0"])

    assert output.action == STARBOARD
    assert output.mask == 1
    assert output.allowed_actions == (STARBOARD, HARD_STARBOARD)
    assert output.encounter is EncounterType.OVERTAKING


def test_set_expert_abstains_when_existing_applicability_is_inactive():
    env = MultiShipEnv(n_ships=2)
    observations, _ = env.reset(seed=1)
    distant = observations["agent_0"].copy()
    distant[11] = 0.5
    output = RuleExpert(n_neighbors=1).act(distant)

    assert output.mask == 0
    assert output.allowed_actions == ()


def test_shield_stand_on_holds_course_in_moderate_risk():
    env = MultiShipEnv(n_ships=2)
    observations, _ = env.reset(seed=1)
    observation = observations["agent_1"].copy()
    observation[11] = 0.08  # CPA = 8 m, inside shield but outside extremis
    observation[12] = 0.35  # TCPA = 35 s, outside extremis
    assert RuleExpert(1).shield_admissible(observation).tolist() == [False, False, True, False, False]


def test_shield_stand_on_extremis_excludes_port_actions():
    env = MultiShipEnv(n_ships=2)
    observations, _ = env.reset(seed=1)
    observation = observations["agent_1"].copy()
    observation[11] = 0.05
    observation[12] = 0.20  # TCPA = 20 s, extremis
    assert RuleExpert(1).shield_admissible(observation).tolist() == [False, False, True, True, True]


def test_shield_applies_different_masks_to_give_way_and_stand_on_ships():
    env = MultiShipEnv(n_ships=2)
    observations, _ = env.reset(seed=1)
    expert = RuleExpert(1)
    give_way = expert.shield_admissible(observations["agent_0"])
    stand_on = expert.shield_admissible(observations["agent_1"])
    assert give_way.tolist() == [False, False, False, False, True]
    assert stand_on.tolist() == [False, False, True, True, True]
    assert not np.array_equal(give_way, stand_on)


def test_shield_rejects_transient_two_stand_on_head_on_geometry():
    env = MultiShipEnv(n_ships=2, max_steps=150, goal_radius=8.0)
    scenario = generate_hard_scenario("head_on", 0.4, 502012, orientation="axis")
    env.reset(seed=0, options={"scenario": scenario})
    # Reproduce the turn sequence that made the old per-step classifier label
    # both vessels STAND_ON after an initially valid head-on encounter.
    for step in range(15):
        action = 4 if step < 3 or step >= 7 else 0
        env.step({agent: action for agent in env.possible_agents})
    observations = env._observations()
    expert = RuleExpert(n_neighbors=1)
    assert expert.shield_admissible(observations["agent_0"]).tolist() == [True] * 5
    assert expert.shield_admissible(observations["agent_1"]).tolist() == [True] * 5


def test_overtaking_commitment_holds_hard_starboard_then_releases():
    env = MultiShipEnv(n_ships=2)
    observations, _ = env.reset(seed=2)
    observations["agent_0"][11] = 0.08  # moderate-risk CPA, not extremis
    observations["agent_0"][12] = 0.39
    expert = RuleExpert(n_neighbors=1, overtaking_commit_steps=3)
    first = expert.shield_admissible(observations["agent_0"], "agent_0")
    second = expert.shield_admissible(observations["agent_0"], "agent_0")
    third = expert.shield_admissible(observations["agent_0"], "agent_0")
    fourth = expert.shield_admissible(observations["agent_0"], "agent_0")
    assert first.tolist() == [False, False, False, False, True]
    assert second.tolist() == first.tolist()
    assert third.tolist() == first.tolist()
    assert fourth.tolist() != first.tolist()
    expert.reset_shield()
    assert expert.shield_admissible(observations["agent_0"], "agent_0").tolist() == first.tolist()
