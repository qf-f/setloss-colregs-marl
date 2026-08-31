import numpy as np
import pytest
import torch
from torch import nn

from egmappo.algo.mappo import MAPPO, RolloutBatch
from scripts.rootcause_audit import (
    gradient_scale_sample,
    intervention_durations,
    local_expert_step_metrics,
    rs_perturbation_from_arrays,
    summarize_scalar,
)


def _batch_with_labels() -> RolloutBatch:
    torch.manual_seed(123)
    observations = torch.randn((6, 1, 3))
    algo = MAPPO(obs_dim=3, n_agents=1, epochs=1, minibatches=1)
    with torch.no_grad():
        logits = algo.actor(observations[:, 0])
        actions = torch.tensor([[3], [3], [0], [1], [3], [4]], dtype=torch.long)
        old_log_probs = torch.log_softmax(logits, dim=-1).gather(1, actions)
        values = algo.critic(observations.reshape(6, 3))
    return RolloutBatch(
        observations=observations,
        global_states=observations.reshape(6, 3),
        actions=actions,
        old_log_probs=old_log_probs,
        returns=values + 0.25,
        advantages=torch.tensor([[1.0], [0.5], [-0.25], [0.75], [-1.0], [0.25]]),
        expert_actions=torch.full((6, 1), 3, dtype=torch.long),
        expert_masks=torch.tensor([[1.0], [1.0], [0.0], [0.0], [1.0], [0.0]]),
    )


def test_gradient_scale_sample_uses_autograd_without_touching_parameter_grads():
    torch.manual_seed(321)
    algo = MAPPO(obs_dim=3, n_agents=1, epochs=1, minibatches=1)
    batch = _batch_with_labels()

    metrics = gradient_scale_sample(algo, batch, beta_t=0.5, time_indices=torch.arange(6))

    assert metrics["active_samples"] == 3
    assert metrics["policy_norm"] > 0.0
    assert metrics["aux_norm"] > 0.0
    assert -1.0 <= metrics["cosine"] <= 1.0
    assert metrics["ratio"] == pytest.approx(metrics["aux_norm"] / metrics["policy_norm"])
    assert all(parameter.grad is None for parameter in algo.actor.parameters())
    assert all(parameter.grad is None for parameter in algo.critic.parameters())


def test_mappo_clips_actor_and_critic_gradients_independently(monkeypatch):
    batch = _batch_with_labels()
    algo = MAPPO(obs_dim=3, n_agents=1, epochs=1, minibatches=1)
    calls = []
    original = nn.utils.clip_grad_norm_

    def record(parameters, max_norm, *args, **kwargs):
        parameters = list(parameters)
        calls.append({id(parameter) for parameter in parameters})
        return original(parameters, max_norm, *args, **kwargs)

    monkeypatch.setattr(nn.utils, "clip_grad_norm_", record)
    algo.update(batch)

    actor_ids = {id(parameter) for parameter in algo.actor.parameters()}
    critic_ids = {id(parameter) for parameter in algo.critic.parameters()}
    assert calls == [actor_ids, critic_ids]


def test_gradient_scale_sample_skips_minibatches_without_active_expert_labels():
    algo = MAPPO(obs_dim=3, n_agents=1, epochs=1, minibatches=1)
    batch = _batch_with_labels()

    assert gradient_scale_sample(algo, batch, beta_t=0.5, time_indices=torch.tensor([2, 3, 5])) is None


def test_gradient_scale_sample_uses_none_cosine_when_one_gradient_is_zero():
    algo = MAPPO(obs_dim=3, n_agents=1, epochs=1, minibatches=1)
    batch = _batch_with_labels()

    metrics = gradient_scale_sample(algo, batch, beta_t=0.0, time_indices=torch.arange(6))

    assert metrics["aux_norm"] == pytest.approx(0.0)
    assert metrics["cosine"] is None


def test_rs_perturbation_recomputes_gae_from_shaped_rewards():
    rewards = np.array([[0.0], [0.0]], dtype=np.float32)
    dones = np.zeros_like(rewards)
    values = np.zeros((3, 1), dtype=np.float32)
    actions = np.array([[3], [2]])
    expert_actions = np.array([[3], [3]])
    masks = np.array([[1.0], [1.0]], dtype=np.float32)

    audit = rs_perturbation_from_arrays(
        rewards,
        dones,
        values,
        actions,
        expert_actions,
        masks,
        lam=0.5,
        gamma=1.0,
        gae_lambda=1.0,
    )

    np.testing.assert_allclose(audit["advantages_base"], np.array([[0.0], [0.0]]))
    np.testing.assert_allclose(audit["advantages_rs"], np.array([[0.5], [0.0]]))
    assert audit["advantage_rms_ratio"] > 0.0


def test_intervention_durations_are_counted_per_agent_column():
    masks = np.array(
        [
            [1, 0],
            [1, 1],
            [0, 1],
            [1, 1],
            [0, 0],
        ],
        dtype=np.float32,
    )

    assert intervention_durations(masks) == [2, 1, 3]


def test_local_expert_step_metrics_measure_goal_heading_and_risk_changes():
    before = {
        "goal_distance": 10.0,
        "goal_heading_error": 0.4,
        "cpa": 3.0,
        "tcpa": 5.0,
    }
    after = {
        "goal_distance": 9.25,
        "goal_heading_error": 0.2,
        "cpa": 5.5,
        "tcpa": 4.0,
    }

    metrics = local_expert_step_metrics(before, after)

    assert metrics["delta_goal_distance"] == pytest.approx(0.75)
    assert metrics["delta_goal_heading_error"] == pytest.approx(0.2)
    assert metrics["delta_cpa"] == pytest.approx(2.5)
    assert metrics["risk_reduced"] is True


def test_summarize_scalar_reports_median_and_p90():
    assert summarize_scalar([1.0, 4.0, 2.0, 10.0]) == {
        "count": 4,
        "median": pytest.approx(3.0),
        "p90": pytest.approx(8.2),
    }
