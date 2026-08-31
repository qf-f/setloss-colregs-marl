import numpy as np
import pytest

from egmappo.env.multiship_env import MultiShipEnv


def test_parallel_env_has_fixed_spaces_and_local_observations():
    env = MultiShipEnv(n_ships=3, max_steps=8)
    obs, infos = env.reset(seed=42)
    assert set(obs) == {"agent_0", "agent_1", "agent_2"}
    assert all(value.shape == (6 + 9 * 2,) for value in obs.values())
    assert all(value.dtype == np.float32 for value in obs.values())
    assert all(env.observation_space(agent).shape == (24,) for agent in env.agents)
    assert all(env.action_space(agent).n == 5 for agent in env.agents)
    assert all("expert" not in info for info in infos.values())


def test_parallel_step_returns_standard_api_and_base_reward_only():
    env = MultiShipEnv(n_ships=2, max_steps=3)
    obs, _ = env.reset(seed=7)
    next_obs, rewards, terms, truncs, infos = env.step({agent: 2 for agent in env.agents})
    assert set(next_obs) == set(obs)
    assert set(rewards) == set(obs)
    assert set(terms) == set(obs)
    assert set(truncs) == set(obs)
    assert all(isinstance(value, float) for value in rewards.values())
    assert all("colreg" not in info and "expert" not in info for info in infos.values())


def test_same_seed_reproduces_first_observation_and_reward():
    first = MultiShipEnv(n_ships=2, max_steps=4)
    second = MultiShipEnv(n_ships=2, max_steps=4)
    obs_a, _ = first.reset(seed=101)
    obs_b, _ = second.reset(seed=101)
    assert all(np.array_equal(obs_a[key], obs_b[key]) for key in obs_a)
    actions = {agent: 2 for agent in first.agents}
    _, rewards_a, _, _, _ = first.step(actions)
    _, rewards_b, _, _, _ = second.step(actions)
    assert rewards_a == rewards_b


def test_zero_risk_penalty_preserves_base_reward_exactly():
    base = MultiShipEnv(n_ships=2, max_steps=4)
    zero = MultiShipEnv(n_ships=2, max_steps=4, risk_penalty_lambda=0.0)
    base.reset(seed=101)
    zero.reset(seed=101)
    actions = {agent: 2 for agent in base.agents}
    _, base_rewards, _, _, _ = base.step(actions)
    _, zero_rewards, _, _, _ = zero.step(actions)
    assert zero_rewards == base_rewards


def test_risk_penalty_is_linear_only_inside_near_miss_band():
    base = MultiShipEnv(n_ships=2, max_steps=4, risk_penalty_lambda=0.0)
    shaped = MultiShipEnv(n_ships=2, max_steps=4, risk_penalty_lambda=0.5)
    for env in (base, shaped):
        env.reset(seed=4)
        state_type = env._states["agent_0"].__class__
        env._states["agent_0"] = state_type(0.0, 0.0, 0.0, 0.0, 0.0)
        env._states["agent_1"] = state_type(5.0, 0.0, 0.0, 0.0, 0.0)
        env._previous_goal_dist = {
            agent: env._goal_distance(agent) for agent in env.agents
        }

    actions = {agent: 2 for agent in base.agents}
    _, base_rewards, base_terms, _, _ = base.step(actions)
    _, shaped_rewards, shaped_terms, _, _ = shaped.step(actions)

    assert not any(base_terms.values())
    assert shaped_terms == base_terms
    for agent in base.possible_agents:
        assert shaped_rewards[agent] == pytest.approx(base_rewards[agent] - 0.25)


def test_risk_penalty_rejects_negative_weight():
    with pytest.raises(ValueError, match="non-negative"):
        MultiShipEnv(n_ships=2, risk_penalty_lambda=-0.1)


def test_environment_applies_configured_initial_distance_scale():
    regular = MultiShipEnv(n_ships=2)
    dense = MultiShipEnv(n_ships=2, initial_distance_scale=0.75)
    regular.reset(seed=0)
    dense.reset(seed=0)
    for regular_vessel, dense_vessel in zip(regular.scenario.vessels, dense.scenario.vessels):
        assert dense_vessel.x == pytest.approx(0.75 * regular_vessel.x)
        assert dense_vessel.y == pytest.approx(0.75 * regular_vessel.y)


def test_collision_terminates_episode():
    env = MultiShipEnv(n_ships=2, max_steps=8, safety_radius=2.0)
    env.reset(seed=4)
    env._states["agent_0"] = env._states["agent_0"].__class__(0.0, 0.0, 0.0, 0.0, 0.0)
    env._states["agent_1"] = env._states["agent_1"].__class__(1.0, 0.0, 0.0, 0.0, 0.0)
    _, rewards, terms, _, _ = env.step({agent: 2 for agent in env.agents})
    assert all(terms.values())
    assert all(value < 0.0 for value in rewards.values())


def test_agents_that_reached_goal_are_reward_absorbing_and_async_success_terminates():
    env = MultiShipEnv(n_ships=2, max_steps=8)
    env.reset(seed=4)
    state_type = env._states["agent_0"].__class__
    goal_0 = env._goals["agent_0"]
    env._states["agent_0"] = state_type(*goal_0, 0.0, 0.0, 0.0)
    env.step({agent: 2 for agent in env.agents})
    assert "agent_0" in env._goal_paid

    env._states["agent_0"] = state_type(goal_0[0] + 30.0, goal_0[1] + 30.0, 0.0, 0.0, 0.0)
    goal_1 = env._goals["agent_1"]
    env._states["agent_1"] = state_type(*goal_1, 0.0, 0.0, 0.0)
    _, rewards, terms, _, infos = env.step({agent: 2 for agent in env.agents})
    assert rewards["agent_0"] == 0.0
    assert all(terms.values())
    assert all(info["success"] for info in infos.values())
