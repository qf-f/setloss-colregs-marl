from copy import deepcopy

import numpy as np
import pytest
import torch
from torch.distributions import Categorical

from egmappo.algo.eg_loss import eg_auxiliary_loss, set_auxiliary_loss
from egmappo.algo.egv3_guidance import (
    capped_guidance,
    delayed_constant_kappa,
    flatten_gradients,
    project_conflicting_gradient,
)
from egmappo.algo.mappo import (
    MAPPO,
    RolloutBatch,
    outcome_confirmed_set_masks,
    collect_rollout,
    compute_gae,
)
from egmappo.env.multiship_env import MultiShipEnv
from egmappo.expert.rule_expert import RuleExpert


def test_critic_dimensions_are_independent_for_two_and_three_ships():
    two = MAPPO(obs_dim=15, n_agents=2, learning_rate=1e-2)
    three = MAPPO(obs_dim=24, n_agents=3, learning_rate=1e-2)
    assert two.critic.input_dim == 30
    assert three.critic.input_dim == 72
    assert two.critic is not three.critic


def test_delayed_constant_kappa_preserves_budget_after_warmup():
    assert delayed_constant_kappa(0, total=100, warmup_frac=0.2, kappa=0.0125) == 0.0
    assert delayed_constant_kappa(19, total=100, warmup_frac=0.2, kappa=0.0125) == 0.0
    assert delayed_constant_kappa(20, total=100, warmup_frac=0.2, kappa=0.0125) == pytest.approx(0.0125)
    assert delayed_constant_kappa(99, total=100, warmup_frac=0.2, kappa=0.0125) == pytest.approx(0.0125)


def test_outcome_confirmed_masks_require_successful_shield_intervention():
    shield = np.asarray([[1, 1, 1, 0]], dtype=np.float32)
    allowed = np.asarray(
        [[
            [0, 0, 0, 1, 1],
            [0, 0, 0, 1, 1],
            [0, 0, 0, 1, 1],
            [1, 1, 1, 1, 1],
        ]],
        dtype=np.bool_,
    )
    raw_greedy = np.asarray([[0, 0, 3, 0]], dtype=np.int64)
    successful = np.asarray([[1, 0, 1, 1]], dtype=np.float32)

    confirmed, intervention = outcome_confirmed_set_masks(
        shield, allowed, raw_greedy, successful
    )

    assert intervention.tolist() == [[1.0, 1.0, 0.0, 0.0]]
    assert confirmed.tolist() == [[1.0, 0.0, 0.0, 0.0]]
    failed, _ = outcome_confirmed_set_masks(
        shield, allowed, raw_greedy, np.zeros_like(successful)
    )
    assert failed.sum() == 0.0


def test_graded_expert_weight_is_carried_only_for_ce_rollouts():
    env = MultiShipEnv(n_ships=2, max_steps=150, goal_radius=8.0)
    algo = MAPPO(obs_dim=env.observation_space("agent_0").shape[0], n_agents=2, epochs=1)
    expert = RuleExpert(n_neighbors=1, magnitude_mode="encounter", risk_gate="graded_cpa")

    batch, summary = collect_rollout(
        env,
        algo,
        rollout_steps=32,
        seed_start=7,
        expert=expert,
        use_eg=True,
    )

    assert batch.expert_weights is not None
    assert batch.expert_weights.shape == batch.expert_masks.shape
    assert float(batch.expert_weights.min()) >= 0.0
    assert float(batch.expert_weights.max()) <= 1.0
    assert summary["guidance_weight_mean"] <= 1.0


def test_gae_is_computed_independently_per_agent():
    rewards = np.array([[1.0, 10.0], [1.0, 10.0]], dtype=np.float32)
    dones = np.zeros_like(rewards)
    values = np.zeros((3, 2), dtype=np.float32)
    advantages, returns = compute_gae(rewards, dones, values, gamma=1.0, gae_lambda=1.0)
    assert advantages[:, 0].tolist() == pytest.approx([2.0, 1.0])
    assert advantages[:, 1].tolist() == pytest.approx([20.0, 10.0])
    assert np.array_equal(advantages, returns)


def test_ppo_update_increases_probability_of_advantaged_action():
    torch.manual_seed(4)
    algo = MAPPO(obs_dim=3, n_agents=1, learning_rate=0.03, epochs=8, entropy_coef=0.0)
    observations = torch.zeros((16, 1, 3))
    global_states = observations.reshape(16, 3)
    with torch.no_grad():
        logits = algo.actor(observations[:, 0])
        actions = torch.tensor([4] * 8 + [0] * 8)
        old_log_probs = torch.log_softmax(logits, dim=-1).gather(1, actions[:, None]).squeeze(1)
        before = torch.softmax(logits, dim=-1)[0, 4].item()
        values = algo.critic(global_states)
    batch = RolloutBatch(
        observations=observations,
        global_states=global_states,
        actions=actions[:, None],
        old_log_probs=old_log_probs[:, None],
        returns=values + 1.0,
        advantages=torch.tensor([[1.0]] * 8 + [[-1.0]] * 8),
    )
    algo.update(batch)
    with torch.no_grad():
        after = torch.softmax(algo.actor(torch.zeros((1, 3))), dim=-1)[0, 4].item()
    assert after > before


def test_real_environment_rollout_preserves_agent_time_axes():
    env = MultiShipEnv(n_ships=2, max_steps=5)
    algo = MAPPO(obs_dim=15, n_agents=2, epochs=1)
    batch, summary = collect_rollout(env, algo, rollout_steps=12, seed_start=300)
    assert batch.observations.shape == (12, 2, 15)
    assert batch.global_states.shape == (12, 30)
    assert batch.actions.shape == (12, 2)
    assert batch.returns.shape == (12, 2)
    assert summary["env_steps"] == 24
    assert summary["episodes"] >= 2


def test_update_uses_frozen_number_of_minibatches_per_epoch():
    torch.manual_seed(9)
    algo = MAPPO(obs_dim=3, n_agents=1, epochs=2, minibatches=4)
    observations = torch.zeros((8, 1, 3))
    with torch.no_grad():
        logits = algo.actor(observations[:, 0])
        actions = torch.zeros((8, 1), dtype=torch.long)
        old_log_probs = torch.log_softmax(logits, dim=-1)[:, 0, None]
        global_states = observations.reshape(8, 3)
        values = algo.critic(global_states)
    metrics = algo.update(
        RolloutBatch(
            observations=observations,
            global_states=global_states,
            actions=actions,
            old_log_probs=old_log_probs,
            returns=values + 1.0,
            advantages=torch.arange(8, dtype=torch.float32)[:, None],
        )
    )
    assert metrics["optimizer_steps"] == 8


def test_update_adds_eg_loss_only_from_stored_matched_labels():
    torch.manual_seed(12)
    algo = MAPPO(obs_dim=3, n_agents=1, epochs=2, minibatches=1)
    observations = torch.zeros((8, 1, 3))
    with torch.no_grad():
        logits = algo.actor(observations[:, 0])
        actions = torch.zeros((8, 1), dtype=torch.long)
        old_log_probs = torch.log_softmax(logits, dim=-1)[:, 0, None]
        global_states = observations.reshape(8, 3)
        values = algo.critic(global_states)
    metrics = algo.update(
        RolloutBatch(
            observations=observations,
            global_states=global_states,
            actions=actions,
            old_log_probs=old_log_probs,
            returns=values,
            advantages=torch.arange(8, dtype=torch.float32)[:, None],
            expert_actions=torch.full((8, 1), 3, dtype=torch.long),
            expert_masks=torch.ones((8, 1)),
        ),
        use_eg=True,
        beta_t=0.5,
    )
    assert metrics["expert_loss"] > 0.0
    assert metrics["beta"] == 0.5


def test_update_can_emit_gradient_audit_without_touching_parameter_grads():
    torch.manual_seed(21)
    algo = MAPPO(obs_dim=3, n_agents=1, epochs=1, minibatches=1)
    observations = torch.zeros((4, 1, 3))
    with torch.no_grad():
        logits = algo.actor(observations[:, 0])
        actions = torch.tensor([[4], [4], [4], [4]], dtype=torch.long)
        old_log_probs = torch.log_softmax(logits, dim=-1).gather(1, actions)
        global_states = observations.reshape(4, 3)
        values = algo.critic(global_states)

    batch = RolloutBatch(
        observations=observations,
        global_states=global_states,
        actions=actions,
        old_log_probs=old_log_probs,
        returns=values,
        advantages=torch.tensor([[1.0], [0.5], [-0.5], [-1.0]]),
        expert_actions=torch.full((4, 1), 3, dtype=torch.long),
        expert_masks=torch.ones((4, 1)),
    )

    metrics = algo.update(batch, use_eg=True, beta_t=0.5, audit_gradient_scale=True)

    audit = metrics["gradient_audit"]
    assert audit["minibatches_with_active_labels"] == 1
    assert audit["beta_t"] == 0.5
    sample = audit["samples"][0]
    assert sample["active_samples"] == 4
    assert sample["policy_norm"] > 0.0
    assert sample["aux_norm"] > 0.0
    assert sample["ratio"] == pytest.approx(sample["aux_norm"] / sample["policy_norm"])
    assert all(parameter.grad is None for parameter in algo.actor.parameters())
    assert all(parameter.grad is None for parameter in algo.critic.parameters())


def _eg_cap_batch(algo: MAPPO, *, active: bool = True) -> RolloutBatch:
    observations = torch.arange(4 * algo.obs_dim, dtype=torch.float32).reshape(
        4, 1, algo.obs_dim
    ) / 10.0
    with torch.no_grad():
        logits = algo.actor(observations[:, 0])
        actions = torch.tensor([[4], [4], [4], [4]], dtype=torch.long)
        old_log_probs = torch.log_softmax(logits, dim=-1).gather(1, actions)
        global_states = observations.reshape(4, algo.obs_dim)
        values = algo.critic(global_states)
    return RolloutBatch(
        observations=observations,
        global_states=global_states,
        actions=actions,
        old_log_probs=old_log_probs,
        returns=values,
        advantages=torch.tensor([[1.0], [0.5], [-0.5], [-1.0]]),
        expert_actions=torch.full((4, 1), 3, dtype=torch.long),
        expert_masks=torch.full((4, 1), 1.0 if active else 0.0),
    )


def test_eg_gradient_cap_limits_auxiliary_actor_gradient_and_uses_detached_scale():
    torch.manual_seed(31)
    kappa = 0.05
    algo = MAPPO(
        obs_dim=3,
        n_agents=1,
        learning_rate=0.0,
        epochs=1,
        minibatches=1,
        entropy_coef=0.0,
    )

    metrics = algo.update(
        _eg_cap_batch(algo),
        use_eg=True,
        beta_t=0.5,
        eg_gradient_cap_kappa=kappa,
    )

    cap = metrics["gradient_cap"]
    assert cap["kappa"] == kappa
    assert cap["minibatches_with_active_labels"] == 1
    sample = cap["samples"][0]
    assert isinstance(sample["scale"], float)
    assert sample["raw_ratio"] > kappa
    assert sample["post_ratio"] <= kappa + 1e-7
    assert sample["post_aux_norm"] == pytest.approx(sample["scale"] * sample["aux_norm"])
    assert all(parameter.grad is None for parameter in algo.actor.parameters())
    assert all(parameter.grad is None for parameter in algo.critic.parameters())


def test_eg_gradient_cap_is_inactive_when_kappa_exceeds_raw_ratio():
    torch.manual_seed(32)
    algo = MAPPO(
        obs_dim=3,
        n_agents=1,
        learning_rate=1e-3,
        epochs=1,
        minibatches=1,
    )

    uncapped = deepcopy(algo)
    batch = _eg_cap_batch(algo)
    metrics = algo.update(
        batch,
        use_eg=True,
        beta_t=0.5,
        eg_gradient_cap_kappa=1e6,
    )
    uncapped_metrics = uncapped.update(batch, use_eg=True, beta_t=0.5)

    sample = metrics["gradient_cap"]["samples"][0]
    assert sample["scale"] == 1.0
    assert sample["post_ratio"] == pytest.approx(sample["raw_ratio"])
    assert metrics["loss"] == pytest.approx(uncapped_metrics["loss"])
    for capped_parameter, uncapped_parameter in zip(
        algo.actor.parameters(), uncapped.actor.parameters()
    ):
        assert torch.allclose(
            capped_parameter,
            uncapped_parameter,
            atol=1e-8,
            rtol=1e-7,
        )


def test_eg_weight_is_not_erased_by_gradient_cap():
    torch.manual_seed(34)
    algo_full = MAPPO(
        obs_dim=3,
        n_agents=1,
        learning_rate=0.0,
        epochs=1,
        minibatches=1,
        entropy_coef=0.0,
    )
    algo_half = deepcopy(algo_full)
    batch_full = _eg_cap_batch(algo_full)
    batch_half = deepcopy(batch_full)
    batch_full.expert_weights = torch.ones_like(batch_full.expert_masks)
    batch_half.expert_weights = torch.full_like(batch_half.expert_masks, 0.5)

    full = algo_full.update(
        batch_full,
        use_eg=True,
        beta_t=0.5,
        eg_gradient_cap_kappa=0.05,
    )
    half = algo_half.update(
        batch_half,
        use_eg=True,
        beta_t=0.5,
        eg_gradient_cap_kappa=0.05,
    )

    assert half["gradient_cap"]["effective_ratio"]["median"] == pytest.approx(
        full["gradient_cap"]["effective_ratio"]["median"] * 0.5,
        rel=1e-5,
    )


def test_eg_gradient_cap_skips_minibatch_without_active_expert_labels():
    torch.manual_seed(33)
    algo = MAPPO(obs_dim=3, n_agents=1, epochs=1, minibatches=1)

    metrics = algo.update(
        _eg_cap_batch(algo, active=False),
        use_eg=True,
        beta_t=0.5,
        eg_gradient_cap_kappa=0.15,
    )

    cap = metrics["gradient_cap"]
    assert cap["minibatches_with_active_labels"] == 0
    assert cap["scale"] == {"count": 0, "median": None, "p90": None}
    assert metrics["expert_loss"] == pytest.approx(0.0)
    assert np.isfinite(metrics["loss"])


class _CaptureSGD(torch.optim.SGD):
    def step(self, closure=None):
        self.captured_grads = [
            None if parameter.grad is None else parameter.grad.detach().clone()
            for group in self.param_groups
            for parameter in group["params"]
        ]
        return super().step(closure)


def test_eg_gradient_cap_controls_gradient_sent_to_optimizer():
    torch.manual_seed(35)
    kappa = 0.05
    algo = MAPPO(
        obs_dim=3,
        n_agents=1,
        learning_rate=0.0,
        epochs=1,
        minibatches=1,
        entropy_coef=0.0,
        max_grad_norm=1e6,
    )
    all_parameters = list(algo.actor.parameters()) + list(algo.critic.parameters())
    algo.optimizer = _CaptureSGD(all_parameters, lr=0.0)
    batch = _eg_cap_batch(algo)

    observations = batch.observations.reshape(-1, algo.obs_dim)
    advantages = batch.advantages.reshape(-1)
    advantages = (advantages - advantages.mean()) / (
        advantages.std(unbiased=False) + 1e-8
    )
    logits = algo.actor(observations)
    distribution = Categorical(logits=logits)
    log_ratio = distribution.log_prob(batch.actions.reshape(-1)) - batch.old_log_probs.reshape(-1)
    policy_ratio = log_ratio.exp()
    policy_loss = torch.maximum(
        -advantages * policy_ratio,
        -advantages
        * torch.clamp(
            policy_ratio,
            1.0 - algo.clip_epsilon,
            1.0 + algo.clip_epsilon,
        ),
    ).mean()
    # C3: the cap is applied to the UNSCALED expert gradient; beta multiplies
    # the already-capped guidance. Expected optimiser input is therefore
    #   g_R + beta * min(1, kappa*||g_R||/||g_E||) * g_E
    beta = 0.5
    auxiliary_loss = eg_auxiliary_loss(
        logits,
        batch.expert_actions.reshape(-1),
        batch.expert_masks.reshape(-1),
        beta_t=1.0,
    )
    actor_parameters = list(algo.actor.parameters())
    policy_grads = torch.autograd.grad(policy_loss, actor_parameters, retain_graph=True)
    auxiliary_grads = torch.autograd.grad(auxiliary_loss, actor_parameters)
    policy_norm = torch.linalg.vector_norm(torch.cat([grad.reshape(-1) for grad in policy_grads]))
    auxiliary_norm = torch.linalg.vector_norm(
        torch.cat([grad.reshape(-1) for grad in auxiliary_grads])
    )
    expected_scale = float(
        min(1.0, kappa * float(policy_norm) / (float(auxiliary_norm) + 1e-12))
    )
    expected_grads = [
        policy_grad + beta * expected_scale * auxiliary_grad
        for policy_grad, auxiliary_grad in zip(policy_grads, auxiliary_grads)
    ]

    algo.update(
        batch,
        use_eg=True,
        beta_t=0.5,
        eg_gradient_cap_kappa=kappa,
    )

    captured_actor_grads = algo.optimizer.captured_grads[: len(actor_parameters)]
    for captured, expected in zip(captured_actor_grads, expected_grads):
        assert captured is not None
        assert torch.allclose(captured, expected, atol=1e-6, rtol=1e-5)


def test_eg_gradient_cap_is_recomputed_for_each_nondegenerate_minibatch():
    torch.manual_seed(36)
    algo = MAPPO(
        obs_dim=3,
        n_agents=1,
        learning_rate=0.0,
        epochs=1,
        minibatches=2,
    )
    torch.manual_seed(37)

    metrics = algo.update(
        _eg_cap_batch(algo),
        use_eg=True,
        beta_t=0.5,
        eg_gradient_cap_kappa=0.15,
    )

    samples = metrics["gradient_cap"]["samples"]
    assert len(samples) == 2
    assert all(sample["policy_norm"] > 1e-8 for sample in samples)
    assert all(sample["aux_norm"] > 1e-8 for sample in samples)
    assert samples[0]["scale"] != pytest.approx(samples[1]["scale"])
    assert all(sample["post_ratio"] <= 0.15 + 1e-7 for sample in samples)


def test_egv3_rejects_simultaneous_egv2_guidance():
    algo = MAPPO(obs_dim=3, n_agents=1, epochs=1, minibatches=1)
    with pytest.raises(ValueError, match="mutually exclusive"):
        algo.update(
            _eg_cap_batch(algo),
            use_eg=True,
            use_egv3=True,
            beta_t=0.5,
            eg_gradient_cap_kappa=0.025,
            egv3_kappa_t=0.025,
        )


def test_egv3_optimizer_receives_projected_actor_guidance_and_unchanged_critic_gradient():
    torch.manual_seed(41)
    kappa_t = 0.05
    algo = MAPPO(
        obs_dim=3,
        n_agents=1,
        learning_rate=0.0,
        epochs=1,
        minibatches=1,
        entropy_coef=0.03,
        max_grad_norm=1e6,
    )
    all_parameters = list(algo.actor.parameters()) + list(algo.critic.parameters())
    algo.optimizer = _CaptureSGD(all_parameters, lr=0.0)
    batch = _eg_cap_batch(algo)
    with torch.no_grad():
        batch.returns = algo.critic(batch.global_states) + 1.0

    observations = batch.observations.reshape(-1, algo.obs_dim)
    advantages = batch.advantages.reshape(-1)
    advantages = (advantages - advantages.mean()) / (
        advantages.std(unbiased=False) + 1e-8
    )
    logits = algo.actor(observations)
    distribution = Categorical(logits=logits)
    log_ratio = distribution.log_prob(batch.actions.reshape(-1)) - batch.old_log_probs.reshape(-1)
    policy_ratio = log_ratio.exp()
    policy_loss = torch.maximum(
        -advantages * policy_ratio,
        -advantages
        * torch.clamp(
            policy_ratio,
            1.0 - algo.clip_epsilon,
            1.0 + algo.clip_epsilon,
        ),
    ).mean()
    entropy = distribution.entropy().mean()
    actor_objective = policy_loss - algo.entropy_coef * entropy
    values = algo.critic(batch.global_states)
    value_loss = torch.nn.functional.mse_loss(values, batch.returns)
    expert_loss = eg_auxiliary_loss(
        logits,
        batch.expert_actions.reshape(-1),
        batch.expert_masks.reshape(-1),
        beta_t=1.0,
    )
    actor_parameters = list(algo.actor.parameters())
    critic_parameters = list(algo.critic.parameters())
    actor_gradients = torch.autograd.grad(
        actor_objective, actor_parameters, retain_graph=True, allow_unused=True
    )
    expert_gradients = torch.autograd.grad(
        expert_loss, actor_parameters, retain_graph=True, allow_unused=True
    )
    critic_gradients = torch.autograd.grad(
        algo.value_coef * value_loss,
        critic_parameters,
        allow_unused=True,
    )
    base_vector = flatten_gradients(actor_gradients, actor_parameters)
    expert_vector = flatten_gradients(expert_gradients, actor_parameters)
    projected, _ = project_conflicting_gradient(expert_vector, base_vector)
    guidance = capped_guidance(projected, base_vector, kappa_t=kappa_t)
    expected_actor = base_vector + guidance
    expected_critic = flatten_gradients(critic_gradients, critic_parameters)

    metrics = algo.update(
        batch,
        use_egv3=True,
        egv3_kappa_t=kappa_t,
    )

    captured = algo.optimizer.captured_grads
    captured_actor = flatten_gradients(
        captured[: len(actor_parameters)], actor_parameters
    )
    captured_critic = flatten_gradients(
        captured[len(actor_parameters) :], critic_parameters
    )
    assert torch.allclose(captured_actor, expected_actor, atol=1e-6, rtol=1e-5)
    assert torch.allclose(captured_critic, expected_critic, atol=1e-6, rtol=1e-5)
    sample = metrics["egv3_guidance"]["samples"][0]
    assert sample["base_norm"] == pytest.approx(float(torch.linalg.vector_norm(base_vector)))
    assert sample["raw_ratio"] == pytest.approx(
        float(torch.linalg.vector_norm(expert_vector) / torch.linalg.vector_norm(base_vector))
    )
    assert sample["projected_ratio"] == pytest.approx(
        float(torch.linalg.vector_norm(projected) / torch.linalg.vector_norm(base_vector))
    )
    assert sample["post_dot"] >= -1e-7
    assert sample["post_ratio"] <= kappa_t + 1e-7
    assert metrics["egv3_guidance"]["actor_grad_norm_pre_clip"]["count"] == 1
    assert metrics["egv3_guidance"]["actor_grad_norm_post_clip"]["count"] == 1


def test_egv3_weight_survives_guidance_cap():
    torch.manual_seed(43)
    algo_full = MAPPO(
        obs_dim=3,
        n_agents=1,
        learning_rate=0.0,
        epochs=1,
        minibatches=1,
        entropy_coef=0.0,
        max_grad_norm=1e6,
    )
    algo_half = deepcopy(algo_full)
    batch_full = _eg_cap_batch(algo_full)
    batch_half = deepcopy(batch_full)
    batch_full.expert_weights = torch.ones_like(batch_full.expert_masks)
    batch_half.expert_weights = torch.full_like(batch_half.expert_masks, 0.5)

    full = algo_full.update(batch_full, use_egv3=True, egv3_kappa_t=0.05)
    half = algo_half.update(batch_half, use_egv3=True, egv3_kappa_t=0.05)

    full_ratio = full["egv3_guidance"]["post_ratio"]["median"]
    half_ratio = half["egv3_guidance"]["post_ratio"]["median"]
    assert full_ratio > 0.0
    assert half_ratio == pytest.approx(full_ratio * 0.5, rel=1e-5)


def test_egv3_skips_guidance_without_active_labels():
    torch.manual_seed(42)
    algo = MAPPO(obs_dim=3, n_agents=1, epochs=1, minibatches=1)

    metrics = algo.update(
        _eg_cap_batch(algo, active=False),
        use_egv3=True,
        egv3_kappa_t=0.05,
    )

    guidance = metrics["egv3_guidance"]
    assert guidance["minibatches_with_active_labels"] == 0
    assert guidance["samples"] == []
    assert metrics["expert_loss"] == pytest.approx(0.0)


def test_setloss_rollout_carries_allowed_sets_and_abstention_diagnostics():
    env = MultiShipEnv(n_ships=2, max_steps=1)
    algo = MAPPO(obs_dim=15, n_agents=2, epochs=1)
    expert = RuleExpert(n_neighbors=1, magnitude_mode="encounter")

    batch, summary = collect_rollout(
        env,
        algo,
        rollout_steps=6,
        seed_start=0,
        expert=expert,
        use_set_loss=True,
    )

    assert batch.expert_actions is None
    assert batch.expert_masks is None
    assert batch.expert_allowed_actions.shape == (6, 2, 5)
    assert batch.expert_set_masks.shape == (6, 2)
    active_sets = batch.expert_allowed_actions[batch.expert_set_masks > 0.5]
    assert active_sets.shape[0] > 0
    assert torch.all(active_sets[:, 3])
    assert torch.all(active_sets[:, 4])
    assert torch.all(active_sets.sum(dim=-1) == 2)
    assert summary["set_coverage_by_encounter"]["head_on"] > 0.0
    assert summary["set_coverage_by_encounter"]["crossing"] > 0.0
    assert summary["set_coverage_by_encounter"]["overtaking"] == 0.0
    assert 0.0 <= summary["set_allowed_mass"] <= 1.0
    assert summary["set_outside_mass"] == pytest.approx(
        1.0 - summary["set_allowed_mass"]
    )
    assert summary["agreement"] == pytest.approx(summary["set_allowed_mass"])


def test_setloss_metadata_does_not_mask_or_change_rollout_actions():
    env_control = MultiShipEnv(n_ships=2, max_steps=3)
    env_setloss = MultiShipEnv(n_ships=2, max_steps=3)
    control = MAPPO(obs_dim=15, n_agents=2, epochs=1)
    setloss = deepcopy(control)
    expert = RuleExpert(n_neighbors=1, magnitude_mode="encounter")

    torch.manual_seed(20260818)
    control_batch, _ = collect_rollout(
        env_control,
        control,
        rollout_steps=12,
        seed_start=0,
        expert=expert,
        log_expert_only=True,
    )
    torch.manual_seed(20260818)
    setloss_batch, _ = collect_rollout(
        env_setloss,
        setloss,
        rollout_steps=12,
        seed_start=0,
        expert=expert,
        use_set_loss=True,
    )

    assert torch.equal(setloss_batch.actions, control_batch.actions)


def test_setloss_update_uses_separate_labels_and_existing_gradient_cap():
    torch.manual_seed(51)
    algo = MAPPO(
        obs_dim=3,
        n_agents=1,
        learning_rate=0.0,
        epochs=1,
        minibatches=1,
        entropy_coef=0.0,
    )
    batch = _eg_cap_batch(algo)
    batch.expert_actions = None
    batch.expert_masks = None
    batch.expert_weights = None
    batch.expert_allowed_actions = torch.tensor(
        [[[0, 0, 0, 1, 1]]] * 4,
        dtype=torch.bool,
    )
    batch.expert_set_masks = torch.ones((4, 1))

    metrics = algo.update(
        batch,
        use_set_loss=True,
        beta_t=0.5,
        eg_gradient_cap_kappa=0.025,
    )

    assert metrics["expert_loss"] > 0.0
    assert metrics["beta"] == 0.5
    assert metrics["gradient_cap"]["kappa"] == 0.025
    assert metrics["gradient_cap"]["post_ratio"]["p90"] <= 0.025 + 1e-7


def test_shield_distill_update_uses_unmasked_logits_with_existing_gradient_cap():
    torch.manual_seed(52)
    algo = MAPPO(
        obs_dim=3,
        n_agents=1,
        learning_rate=0.0,
        epochs=1,
        minibatches=1,
        entropy_coef=0.0,
    )
    batch = _eg_cap_batch(algo)
    batch.expert_actions = None
    batch.expert_masks = None
    batch.expert_weights = None
    allowed = torch.tensor([[[0, 0, 0, 1, 1]]] * 4, dtype=torch.bool)
    batch.expert_allowed_actions = allowed
    batch.expert_set_masks = torch.ones((4, 1))
    batch.admissible_masks = allowed.clone()
    with torch.no_grad():
        raw_logits = algo.actor(batch.observations[:, 0])
        expected_loss = set_auxiliary_loss(
            raw_logits,
            allowed[:, 0],
            torch.ones(4),
            beta_t=1.0,
        ).item()
        masked_logits = raw_logits.masked_fill(~allowed[:, 0], -1e9)
        batch.old_log_probs = torch.log_softmax(masked_logits, dim=-1).gather(1, batch.actions)

    metrics = algo.update(
        batch,
        use_set_loss=True,
        beta_t=0.5,
        eg_gradient_cap_kappa=0.025,
    )

    # A loss built from the already-masked logits would be exactly zero because
    # the allowed action mass is one. Shield distillation must train raw logits.
    assert metrics["expert_loss"] == pytest.approx(expected_loss)
    assert metrics["gradient_cap"]["post_ratio"]["p90"] <= 0.025 + 1e-7


def test_projected_shield_distill_removes_conflicts_and_caps_guidance():
    torch.manual_seed(53)
    algo = MAPPO(
        obs_dim=3,
        n_agents=1,
        learning_rate=0.0,
        epochs=1,
        minibatches=1,
        entropy_coef=0.0,
    )
    batch = _eg_cap_batch(algo)
    batch.expert_actions = None
    batch.expert_masks = None
    batch.expert_weights = None
    allowed = torch.tensor([[[0, 0, 0, 1, 1]]] * 4, dtype=torch.bool)
    batch.expert_allowed_actions = allowed
    batch.expert_set_masks = torch.ones((4, 1))
    batch.admissible_masks = allowed.clone()
    with torch.no_grad():
        logits = algo.actor(batch.observations[:, 0]).masked_fill(~allowed[:, 0], -1e9)
        batch.old_log_probs = torch.log_softmax(logits, dim=-1).gather(1, batch.actions)

    metrics = algo.update(
        batch,
        use_set_loss=True,
        project_set_loss=True,
        projected_set_kappa_t=0.0125,
    )

    guidance = metrics["shield_distill_guidance"]
    assert guidance["post_ratio"]["p90"] <= 0.0125 + 1e-7
    assert all(sample["post_dot"] >= -1e-7 for sample in guidance["samples"])
    assert metrics["effective_expert_loss"] == pytest.approx(0.0)
    assert metrics["beta"] == pytest.approx(0.0)


def test_shield_distill_rollout_uses_runtime_masks_as_set_labels():
    env = MultiShipEnv(n_ships=2, max_steps=3)
    algo = MAPPO(obs_dim=15, n_agents=2, epochs=1)
    expert = RuleExpert(n_neighbors=1, magnitude_mode="encounter")

    batch, summary = collect_rollout(
        env,
        algo,
        rollout_steps=24,
        seed_start=0,
        expert=expert,
        use_set_loss=True,
        use_shield=True,
    )

    expected_active = ~batch.admissible_masks.all(dim=-1)
    assert torch.equal(batch.expert_allowed_actions, batch.admissible_masks)
    assert torch.equal(batch.expert_set_masks.bool(), expected_active)
    assert bool(expected_active.any())
    assert summary["set_abstain_rate"] == pytest.approx(
        1.0 - float(expected_active.float().mean())
    )


@pytest.mark.parametrize(
    "other_flags",
    [
        {"use_eg": True},
        {"use_egv3": True},
    ],
)
def test_setloss_rejects_simultaneous_expert_guidance_channels(other_flags):
    algo = MAPPO(obs_dim=3, n_agents=1, epochs=1, minibatches=1)
    batch = _eg_cap_batch(algo)
    batch.expert_allowed_actions = torch.ones((4, 1, 5), dtype=torch.bool)
    batch.expert_set_masks = torch.ones((4, 1))

    with pytest.raises(ValueError, match="mutually exclusive"):
        algo.update(batch, use_set_loss=True, **other_flags)


def test_projected_set_loss_requires_set_loss_channel():
    algo = MAPPO(obs_dim=3, n_agents=1, epochs=1, minibatches=1)

    with pytest.raises(ValueError, match="requires use_set_loss"):
        algo.update(
            _eg_cap_batch(algo),
            project_set_loss=True,
            projected_set_kappa_t=0.0125,
        )
