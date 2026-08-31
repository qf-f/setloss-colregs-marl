"""Compact parameter-sharing MAPPO with a centralized value function."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
import torch.nn.functional as F

from .eg_loss import eg_auxiliary_loss, set_auxiliary_loss
from .egv3_guidance import (
    add_vector_to_parameter_grads,
    capped_guidance,
    project_conflicting_gradient,
)
from .rs_reward import rs_shaped_reward


def _layer_init(layer: nn.Linear, std: float = np.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class SharedActor(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.network = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden_dim, 5), std=0.01),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.network(observations)


class CentralCritic(nn.Module):
    def __init__(self, input_dim: int, n_agents: int, hidden_dim: int = 64):
        super().__init__()
        self.input_dim = input_dim
        self.network = nn.Sequential(
            _layer_init(nn.Linear(input_dim, hidden_dim)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden_dim, n_agents), std=1.0),
        )

    def forward(self, global_states: torch.Tensor) -> torch.Tensor:
        return self.network(global_states)


@dataclass
class RolloutBatch:
    observations: torch.Tensor
    global_states: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor
    expert_actions: torch.Tensor | None = None
    expert_masks: torch.Tensor | None = None
    expert_weights: torch.Tensor | None = None
    expert_allowed_actions: torch.Tensor | None = None
    expert_set_masks: torch.Tensor | None = None
    admissible_masks: torch.Tensor | None = None


def compute_gae(
    rewards: np.ndarray,
    dones: np.ndarray,
    values: np.ndarray,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute time-reversed GAE independently in each agent column."""
    if rewards.shape != dones.shape or values.shape != (rewards.shape[0] + 1, rewards.shape[1]):
        raise ValueError("expected rewards/dones [T,N] and values [T+1,N]")
    advantages = np.zeros_like(rewards, dtype=np.float32)
    next_advantage = np.zeros(rewards.shape[1], dtype=np.float32)
    for step in reversed(range(rewards.shape[0])):
        nonterminal = 1.0 - dones[step]
        delta = rewards[step] + gamma * values[step + 1] * nonterminal - values[step]
        next_advantage = delta + gamma * gae_lambda * nonterminal * next_advantage
        advantages[step] = next_advantage
    return advantages, advantages + values[:-1]


def outcome_confirmed_set_masks(
    shield_masks: np.ndarray,
    allowed_actions: np.ndarray,
    raw_greedy_actions: np.ndarray,
    successful_episode_steps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep actual shield interventions from completed successful episodes."""
    shield = np.asarray(shield_masks, dtype=np.float32)
    allowed = np.asarray(allowed_actions, dtype=np.bool_)
    greedy = np.asarray(raw_greedy_actions, dtype=np.int64)
    successful = np.asarray(successful_episode_steps, dtype=np.float32)
    if (
        shield.shape != greedy.shape
        or shield.shape != successful.shape
    ):
        raise ValueError(
            "shield masks, greedy actions, and outcomes must share [T, N]"
        )
    if allowed.shape[:-1] != shield.shape:
        raise ValueError("allowed actions must have shape [T, N, A]")
    if allowed.shape[-1] <= 0:
        raise ValueError("allowed actions must include at least one action")
    if bool((greedy < 0).any()) or bool((greedy >= allowed.shape[-1]).any()):
        raise ValueError("raw greedy action is outside the action space")
    greedy_allowed = np.take_along_axis(allowed, greedy[..., None], axis=-1).squeeze(-1)
    intervention = np.logical_and(shield > 0.5, ~greedy_allowed)
    confirmed = np.logical_and(intervention, successful > 0.5)
    return (
        confirmed.astype(np.float32),
        intervention.astype(np.float32),
    )


def _summarize_scalar(values: list[float]) -> dict[str, int | float | None]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"count": 0, "median": None, "p90": None}
    return {
        "count": int(array.size),
        "median": float(np.median(array)),
        "p90": float(np.percentile(array, 90)),
    }


def _gradient_vector(
    loss: torch.Tensor, parameters: list[torch.nn.Parameter], *, retain_graph: bool
) -> torch.Tensor:
    grads = torch.autograd.grad(loss, parameters, retain_graph=retain_graph, allow_unused=True)
    flattened = [
        torch.zeros_like(parameter).reshape(-1) if grad is None else grad.reshape(-1)
        for parameter, grad in zip(parameters, grads)
    ]
    return torch.cat(flattened) if flattened else torch.empty(0, device=loss.device)


class MAPPO:
    def __init__(
        self,
        obs_dim: int,
        n_agents: int,
        *,
        learning_rate: float = 3e-4,
        clip_epsilon: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        epochs: int = 10,
        minibatches: int = 4,
        max_grad_norm: float = 0.5,
        device: str | torch.device = "cpu",
    ) -> None:
        self.obs_dim = obs_dim
        self.n_agents = n_agents
        self.device = torch.device(device)
        self.actor = SharedActor(obs_dim).to(self.device)
        self.critic = CentralCritic(obs_dim * n_agents, n_agents).to(self.device)
        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()), lr=learning_rate, eps=1e-5
        )
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.epochs = epochs
        if minibatches <= 0:
            raise ValueError("minibatches must be positive")
        self.minibatches = minibatches
        self.max_grad_norm = max_grad_norm

    @torch.no_grad()
    def act(
        self,
        observations: np.ndarray,
        admissible_masks: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        obs = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        logits = self.actor(obs)
        if admissible_masks is not None:
            masks = torch.as_tensor(admissible_masks, dtype=torch.bool, device=self.device)
            if masks.shape != logits.shape or not bool(masks.any(dim=-1).all()):
                raise ValueError("admissible_masks must match logits and leave one action per row")
            logits = logits.masked_fill(~masks, -1e9)
        distribution = Categorical(logits=logits)
        actions = distribution.sample()
        log_probs = distribution.log_prob(actions)
        global_state = obs.reshape(1, -1)
        values = self.critic(global_state).squeeze(0)
        return actions.cpu().numpy(), log_probs.cpu().numpy(), values.cpu().numpy()

    @torch.no_grad()
    def values(self, observations: np.ndarray) -> np.ndarray:
        obs = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        return self.critic(obs.reshape(1, -1)).squeeze(0).cpu().numpy()

    def update(
        self,
        batch: RolloutBatch,
        *,
        use_eg: bool = False,
        use_egv3: bool = False,
        use_set_loss: bool = False,
        project_set_loss: bool = False,
        beta_t: float = 0.0,
        audit_gradient_scale: bool = False,
        eg_gradient_cap_kappa: float | None = None,
        egv3_kappa_t: float = 0.0,
        projected_set_kappa_t: float = 0.0,
        capture_gradient_vectors: int = 0,
    ) -> dict[str, object]:
        observations = batch.observations.to(self.device)
        timesteps, n_agents, obs_dim = observations.shape
        if n_agents != self.n_agents or obs_dim != self.obs_dim:
            raise ValueError("batch dimensions do not match this independent N-agent model")
        actions = batch.actions.to(self.device)
        old_log_probs = batch.old_log_probs.to(self.device)
        advantages = batch.advantages.to(self.device)
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        returns = batch.returns.to(self.device)
        global_states = batch.global_states.to(self.device)
        if sum((bool(use_eg), bool(use_egv3), bool(use_set_loss))) > 1:
            raise ValueError("expert guidance channels are mutually exclusive")
        if (use_eg or use_egv3) and (
            batch.expert_actions is None or batch.expert_masks is None
        ):
            raise ValueError("expert guidance requires matched expert actions and masks")
        if use_set_loss and (
            batch.expert_allowed_actions is None or batch.expert_set_masks is None
        ):
            raise ValueError("set loss requires allowed actions and set masks")
        if project_set_loss and not use_set_loss:
            raise ValueError("project_set_loss requires use_set_loss")
        if project_set_loss and eg_gradient_cap_kappa is not None:
            raise ValueError("projected set loss uses projected_set_kappa_t, not gradient cap")
        if eg_gradient_cap_kappa is not None and eg_gradient_cap_kappa <= 0.0:
            raise ValueError("eg_gradient_cap_kappa must be positive")
        if egv3_kappa_t < 0.0:
            raise ValueError("egv3_kappa_t must be non-negative")
        if projected_set_kappa_t < 0.0:
            raise ValueError("projected_set_kappa_t must be non-negative")
        expert_actions = (
            batch.expert_actions.to(self.device) if batch.expert_actions is not None else None
        )
        expert_masks = (
            batch.expert_masks.to(self.device) if batch.expert_masks is not None else None
        )
        expert_weights = (
            batch.expert_weights.to(self.device)
            if batch.expert_weights is not None
            else (
                torch.ones_like(expert_masks)
                if expert_masks is not None
                else None
            )
        )
        if expert_weights is not None:
            if expert_masks is None or expert_weights.shape != expert_masks.shape:
                raise ValueError("expert_weights must match expert_masks shape")
        expert_allowed_actions = (
            batch.expert_allowed_actions.to(self.device)
            if batch.expert_allowed_actions is not None
            else None
        )
        expert_set_masks = (
            batch.expert_set_masks.to(self.device)
            if batch.expert_set_masks is not None
            else None
        )
        admissible_masks = (
            batch.admissible_masks.to(self.device)
            if batch.admissible_masks is not None
            else None
        )
        if admissible_masks is not None and admissible_masks.shape != (timesteps, n_agents, 5):
            raise ValueError("admissible_masks must have shape [T, N, 5]")
        recorded = {
            key: []
            for key in (
                "loss",
                "policy_loss",
                "value_loss",
                "expert_loss",
                "effective_expert_loss",
                "entropy",
                "approx_kl",
                "clip_fraction",
            )
        }
        gradient_samples: list[dict[str, float | int | None]] = []
        captured_vectors: list[dict[str, object]] = []
        projected_samples: list[dict[str, float | int | bool | None]] = []
        projected_actor_grad_pre_clip: list[float] = []
        projected_actor_grad_post_clip: list[float] = []
        optimizer_steps = 0
        for _ in range(self.epochs):
            permutation = torch.randperm(timesteps, device=self.device)
            for time_indices in torch.tensor_split(permutation, self.minibatches):
                if time_indices.numel() == 0:
                    continue
                minibatch_obs = observations[time_indices].reshape(-1, obs_dim)
                minibatch_actions = actions[time_indices].reshape(-1)
                minibatch_old_log_probs = old_log_probs[time_indices].reshape(-1)
                minibatch_advantages = advantages[time_indices].reshape(-1)
                raw_logits = self.actor(minibatch_obs)
                policy_logits = raw_logits
                if admissible_masks is not None:
                    minibatch_masks = admissible_masks[time_indices].reshape(-1, 5)
                    if not bool(minibatch_masks.any(dim=-1).all()):
                        raise ValueError("admissible mask has an empty action set")
                    policy_logits = raw_logits.masked_fill(~minibatch_masks, -1e9)
                distribution = Categorical(logits=policy_logits)
                new_log_probs = distribution.log_prob(minibatch_actions)
                log_ratio = new_log_probs - minibatch_old_log_probs
                ratio = log_ratio.exp()
                unclipped = -minibatch_advantages * ratio
                clipped = -minibatch_advantages * torch.clamp(
                    ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon
                )
                policy_loss = torch.maximum(unclipped, clipped).mean()
                values = self.critic(global_states[time_indices])
                value_loss = F.mse_loss(values, returns[time_indices])
                entropy = distribution.entropy().mean()
                if use_eg or use_egv3:
                    # C3 FIX: the auxiliary loss is built WITHOUT beta so that the
                    # kappa cap constrains ||g_E|| itself. beta is applied outside
                    # the cap (see effective_auxiliary_loss below). Previously the
                    # cap was computed on beta*g_E, which made beta cancel exactly
                    # whenever the cap was active -- and it was active in 6000/6000
                    # logged minibatches.
                    auxiliary_loss = eg_auxiliary_loss(
                        raw_logits,
                        expert_actions[time_indices].reshape(-1),
                        expert_masks[time_indices].reshape(-1),
                        1.0,
                        sample_weight=expert_weights[time_indices].reshape(-1),
                    )
                elif use_set_loss:
                    auxiliary_loss = set_auxiliary_loss(
                        raw_logits,
                        expert_allowed_actions[time_indices].reshape(-1, 5),
                        expert_set_masks[time_indices].reshape(-1),
                        1.0,
                    )
                else:
                    auxiliary_loss = raw_logits.sum() * 0.0
                gradient_scale = 1.0
                if use_eg or use_egv3:
                    active_mask = expert_masks[time_indices].reshape(-1) > 0.5
                    active_weights = expert_weights[time_indices].reshape(-1)[active_mask]
                    guidance_weight_mean = (
                        float(active_weights.mean().detach().cpu())
                        if active_weights.numel()
                        else 0.0
                    )
                    cap_reference_loss = (
                        auxiliary_loss / guidance_weight_mean
                        if guidance_weight_mean > 1e-12
                        else raw_logits.sum() * 0.0
                    )
                elif use_set_loss:
                    active_mask = expert_set_masks[time_indices].reshape(-1) > 0.5
                    guidance_weight_mean = 1.0 if bool(active_mask.any()) else 0.0
                    cap_reference_loss = auxiliary_loss
                else:
                    active_mask = torch.zeros_like(minibatch_actions, dtype=torch.bool)
                    guidance_weight_mean = 0.0
                    cap_reference_loss = raw_logits.sum() * 0.0
                if (
                    audit_gradient_scale or eg_gradient_cap_kappa is not None
                ) and (use_eg or (use_set_loss and not project_set_loss)):
                    active_samples = int(active_mask.sum().item())
                    if active_samples > 0:
                        actor_params = list(self.actor.parameters())
                        policy_grad = _gradient_vector(
                            policy_loss, actor_params, retain_graph=True
                        )
                        aux_grad = _gradient_vector(
                            auxiliary_loss, actor_params, retain_graph=True
                        )
                        cap_reference_grad = _gradient_vector(
                            cap_reference_loss, actor_params, retain_graph=True
                        )
                        policy_norm = float(torch.linalg.vector_norm(policy_grad).detach().cpu())
                        aux_norm = float(torch.linalg.vector_norm(aux_grad).detach().cpu())
                        cap_reference_norm = float(
                            torch.linalg.vector_norm(cap_reference_grad).detach().cpu()
                        )
                        raw_gradient_ratio = aux_norm / max(policy_norm, 1e-12)
                        if eg_gradient_cap_kappa is not None:
                            gradient_scale = float(
                                min(
                                    1.0,
                                    eg_gradient_cap_kappa
                                    * policy_norm
                                    / (cap_reference_norm + 1e-12),
                                )
                            )
                        post_aux_norm = gradient_scale * aux_norm
                        post_gradient_ratio = post_aux_norm / max(policy_norm, 1e-12)
                        effective_aux_norm = float(beta_t) * post_aux_norm
                        effective_gradient_ratio = effective_aux_norm / max(policy_norm, 1e-12)
                        if policy_norm <= 1e-12 or aux_norm <= 1e-12:
                            cosine = None
                        else:
                            cosine = float(
                                torch.dot(policy_grad, aux_grad).detach().cpu()
                                / (policy_norm * aux_norm)
                            )
                        gradient_samples.append(
                            {
                                "active_samples": active_samples,
                                "policy_loss": float(policy_loss.detach().cpu()),
                                "auxiliary_loss": float(auxiliary_loss.detach().cpu()),
                                "policy_norm": policy_norm,
                                "aux_norm": aux_norm,
                                "cap_reference_norm": cap_reference_norm,
                                "guidance_weight_mean": guidance_weight_mean,
                                "ratio": raw_gradient_ratio,
                                "raw_ratio": raw_gradient_ratio,
                                "scale": gradient_scale,
                                "post_aux_norm": post_aux_norm,
                                "post_ratio": post_gradient_ratio,
                                "effective_ratio": effective_gradient_ratio,
                                "cap_active": bool(gradient_scale < 1.0),
                                "beta_t": float(beta_t),
                                "cosine": cosine,
                            }
                        )
                        if len(captured_vectors) < capture_gradient_vectors:
                            # G2: keep the raw vectors so a true-vs-shuffled
                            # pairing null can be built offline. Detached copies
                            # only; nothing here feeds back into the update.
                            captured_vectors.append({
                                "g_expert": aux_grad.detach().cpu().numpy().copy(),
                                "g_rl": policy_grad.detach().cpu().numpy().copy(),
                            })
                projected_guidance = None
                if use_egv3 or project_set_loss:
                    active_samples = int(active_mask.sum().item())
                    if active_samples > 0 and guidance_weight_mean > 1e-12:
                        actor_params = list(self.actor.parameters())
                        actor_objective = policy_loss - self.entropy_coef * entropy
                        base_gradient = _gradient_vector(
                            actor_objective, actor_params, retain_graph=True
                        )
                        expert_gradient = _gradient_vector(
                            auxiliary_loss, actor_params, retain_graph=True
                        )
                        reference_expert_gradient = (
                            expert_gradient / guidance_weight_mean
                            if use_egv3
                            else expert_gradient
                        )
                        projected_gradient, projection_active = project_conflicting_gradient(
                            reference_expert_gradient, base_gradient
                        )
                        guidance_kappa_t = (
                            egv3_kappa_t if use_egv3 else projected_set_kappa_t
                        )
                        projected_guidance = capped_guidance(
                            projected_gradient,
                            base_gradient,
                            kappa_t=guidance_kappa_t,
                        )
                        if use_egv3:
                            projected_guidance = projected_guidance * guidance_weight_mean
                        base_norm = float(torch.linalg.vector_norm(base_gradient).detach().cpu())
                        expert_norm = float(
                            torch.linalg.vector_norm(expert_gradient).detach().cpu()
                        )
                        projected_norm = float(
                            torch.linalg.vector_norm(projected_gradient).detach().cpu()
                        )
                        guidance_norm = float(
                            torch.linalg.vector_norm(projected_guidance).detach().cpu()
                        )
                        pre_dot = float(
                            torch.dot(expert_gradient, base_gradient).detach().cpu()
                        )
                        post_dot = float(
                            torch.dot(projected_gradient, base_gradient).detach().cpu()
                        )
                        cosine = (
                            pre_dot / (base_norm * expert_norm)
                            if base_norm > 1e-12 and expert_norm > 1e-12
                            else None
                        )
                        post_ratio = guidance_norm / max(base_norm, 1e-12)
                        projected_samples.append(
                            {
                                "active_samples": active_samples,
                                "base_norm": base_norm,
                                "expert_norm": expert_norm,
                                "reference_expert_norm": float(
                                    torch.linalg.vector_norm(reference_expert_gradient).detach().cpu()
                                ),
                                "guidance_weight_mean": guidance_weight_mean,
                                "projected_norm": projected_norm,
                                "guidance_norm": guidance_norm,
                                "raw_ratio": expert_norm / max(base_norm, 1e-12),
                                "projected_ratio": projected_norm / max(base_norm, 1e-12),
                                "pre_dot": pre_dot,
                                "post_dot": post_dot,
                                "cosine": cosine,
                                "post_ratio": post_ratio,
                                "projection_active": projection_active,
                            }
                        )
                effective_auxiliary_loss = (
                    float(beta_t) * gradient_scale * auxiliary_loss
                    if use_eg or (use_set_loss and not project_set_loss)
                    else raw_logits.sum() * 0.0
                )
                loss = (
                    policy_loss
                    + self.value_coef * value_loss
                    - self.entropy_coef * entropy
                    + effective_auxiliary_loss
                )
                self.optimizer.zero_grad()
                loss.backward()
                if projected_guidance is not None:
                    add_vector_to_parameter_grads(self.actor.parameters(), projected_guidance)
                if use_egv3 or project_set_loss:
                    actor_gradient = torch.cat(
                        [
                            parameter.grad.detach().reshape(-1)
                            for parameter in self.actor.parameters()
                            if parameter.grad is not None
                        ]
                    )
                    projected_actor_grad_pre_clip.append(
                        float(torch.linalg.vector_norm(actor_gradient).cpu())
                    )
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                if use_egv3 or project_set_loss:
                    clipped_actor_gradient = torch.cat(
                        [
                            parameter.grad.detach().reshape(-1)
                            for parameter in self.actor.parameters()
                            if parameter.grad is not None
                        ]
                    )
                    projected_actor_grad_post_clip.append(
                        float(torch.linalg.vector_norm(clipped_actor_gradient).cpu())
                    )
                self.optimizer.step()
                optimizer_steps += 1
                with torch.no_grad():
                    policy_ratio = log_ratio.exp()
                    approx_kl = ((policy_ratio - 1.0) - log_ratio).mean()
                    clip_fraction = ((policy_ratio - 1.0).abs() > self.clip_epsilon).float().mean()
                for key, value in {
                    "loss": loss,
                    "policy_loss": policy_loss,
                    "value_loss": value_loss,
                    "expert_loss": auxiliary_loss,
                    "effective_expert_loss": effective_auxiliary_loss,
                    "entropy": entropy,
                    "approx_kl": approx_kl,
                    "clip_fraction": clip_fraction,
                }.items():
                    recorded[key].append(float(value.detach()))
        metrics = {key: float(np.mean(values)) for key, values in recorded.items()}
        metrics["optimizer_steps"] = optimizer_steps
        metrics["beta"] = float(
            beta_t if use_eg or (use_set_loss and not project_set_loss) else 0.0
        )
        if audit_gradient_scale and (use_eg or (use_set_loss and not project_set_loss)):
            metrics["gradient_audit"] = {
                "beta_t": float(beta_t),
                "minibatches_with_active_labels": len(gradient_samples),
                "ratio": _summarize_scalar([sample["ratio"] for sample in gradient_samples]),
                "cosine": _summarize_scalar(
                    [sample["cosine"] for sample in gradient_samples if sample["cosine"] is not None]
                ),
                "samples": gradient_samples,
            }
        if eg_gradient_cap_kappa is not None and (
            use_eg or (use_set_loss and not project_set_loss)
        ):
            metrics["gradient_cap"] = {
                "kappa": float(eg_gradient_cap_kappa),
                "beta_t": float(beta_t),
                "minibatches_with_active_labels": len(gradient_samples),
                "raw_ratio": _summarize_scalar(
                    [sample["raw_ratio"] for sample in gradient_samples]
                ),
                "post_ratio": _summarize_scalar(
                    [sample["post_ratio"] for sample in gradient_samples]
                ),
                "effective_ratio": _summarize_scalar(
                    [sample["effective_ratio"] for sample in gradient_samples]
                ),
                "cap_active_fraction": (
                    sum(bool(sample["cap_active"]) for sample in gradient_samples)
                    / len(gradient_samples)
                    if gradient_samples
                    else 0.0
                ),
                "scale": _summarize_scalar([sample["scale"] for sample in gradient_samples]),
                "cosine": _summarize_scalar(
                    [sample["cosine"] for sample in gradient_samples if sample["cosine"] is not None]
                ),
                "samples": gradient_samples,
            }
        if use_egv3 or project_set_loss:
            guidance_key = "egv3_guidance" if use_egv3 else "shield_distill_guidance"
            guidance_kappa_t = egv3_kappa_t if use_egv3 else projected_set_kappa_t
            metrics[guidance_key] = {
                "kappa_t": float(guidance_kappa_t),
                "minibatches_with_active_labels": len(projected_samples),
                "base_norm": _summarize_scalar(
                    [float(sample["base_norm"]) for sample in projected_samples]
                ),
                "expert_norm": _summarize_scalar(
                    [float(sample["expert_norm"]) for sample in projected_samples]
                ),
                "projected_norm": _summarize_scalar(
                    [float(sample["projected_norm"]) for sample in projected_samples]
                ),
                "guidance_norm": _summarize_scalar(
                    [float(sample["guidance_norm"]) for sample in projected_samples]
                ),
                "post_ratio": _summarize_scalar(
                    [float(sample["post_ratio"]) for sample in projected_samples]
                ),
                "raw_ratio": _summarize_scalar(
                    [float(sample["raw_ratio"]) for sample in projected_samples]
                ),
                "projected_ratio": _summarize_scalar(
                    [float(sample["projected_ratio"]) for sample in projected_samples]
                ),
                "actor_grad_norm_pre_clip": _summarize_scalar(projected_actor_grad_pre_clip),
                "actor_grad_norm_post_clip": _summarize_scalar(projected_actor_grad_post_clip),
                "pre_dot": _summarize_scalar(
                    [float(sample["pre_dot"]) for sample in projected_samples]
                ),
                "post_dot": _summarize_scalar(
                    [float(sample["post_dot"]) for sample in projected_samples]
                ),
                "cosine": _summarize_scalar(
                    [
                        float(sample["cosine"])
                        for sample in projected_samples
                        if sample["cosine"] is not None
                    ]
                ),
                "projection_fraction": (
                    sum(bool(sample["projection_active"]) for sample in projected_samples)
                    / len(projected_samples)
                    if projected_samples
                    else 0.0
                ),
                "samples": projected_samples,
            }
        if capture_gradient_vectors:
            metrics["captured_gradient_vectors"] = captured_vectors
        self.optimizer.zero_grad(set_to_none=True)
        return metrics


def collect_rollout(
    env,
    algo: MAPPO,
    *,
    rollout_steps: int,
    seed_start: int,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    expert=None,
    use_rs: bool = False,
    use_eg: bool = False,
    use_set_loss: bool = False,
    use_shield: bool = False,
    outcome_gate_set_loss: bool = False,
    rs_lambda: float = 0.0,
    log_expert_only: bool = False,
) -> tuple[RolloutBatch, dict[str, float]]:
    """Collect aligned [time, agent] samples from one parallel environment."""
    if outcome_gate_set_loss and not (use_set_loss and use_shield):
        raise ValueError("outcome-gated set loss requires shield distillation")
    observations_dict, _ = env.reset(seed=seed_start)
    if use_shield and expert is not None and hasattr(expert, "reset_shield"):
        expert.reset_shield()
    agent_order = list(env.possible_agents)
    observations_buffer = []
    global_buffer = []
    actions_buffer = []
    log_probs_buffer = []
    rewards_buffer = []
    dones_buffer = []
    values_buffer = []
    expert_actions_buffer = []
    expert_masks_buffer = []
    expert_weights_buffer = []
    expert_allowed_actions_buffer = []
    expert_set_masks_buffer = []
    set_actor_probabilities_buffer = []
    set_raw_greedy_actions_buffer = []
    set_encounters_buffer = []
    successful_episode_steps_buffer = []
    current_episode_step_indices = []
    admissible_masks_buffer = []
    agreement_matches = 0
    agreement_active = 0
    set_allowed_mass_sum = 0.0
    set_allowed_mass_count = 0
    set_encounter_active = {"head_on": 0, "crossing": 0, "overtaking": 0}
    set_encounter_total = {"head_on": 0, "crossing": 0, "overtaking": 0}
    coverage_active = 0
    coverage_total = 0
    episode_count = 0
    collision_count = 0
    success_count = 0
    next_seed = seed_start + 1
    for _ in range(rollout_steps):
        observations = np.stack([observations_dict[agent] for agent in agent_order])
        if use_shield:
            if expert is None:
                raise ValueError("shielded rollout requires one shared expert instance")
            admissible_masks = np.stack(
                [expert.shield_admissible(observations_dict[agent], agent) for agent in agent_order]
            )
        else:
            admissible_masks = None
        actions, log_probs, values = algo.act(observations, admissible_masks)
        if use_rs or use_eg or use_set_loss or log_expert_only or use_shield:
            if expert is None:
                raise ValueError("expert-guided rollout requires one shared expert instance")
            outputs = [expert.act(observations_dict[agent]) for agent in agent_order]
            expert_actions = np.asarray([output.action for output in outputs], dtype=np.int64)
            expert_masks = np.asarray([output.mask for output in outputs], dtype=np.float32)
            expert_weights = np.asarray(
                [output.guidance_weight for output in outputs], dtype=np.float32
            )
            with torch.no_grad():
                actor_input = torch.as_tensor(
                    observations, dtype=torch.float32, device=algo.device
                )
                actor_probabilities = algo.actor(actor_input).softmax(dim=-1).cpu().numpy()
                greedy_actions = actor_probabilities.argmax(axis=-1)
            active = expert_masks > 0.5
            coverage_active += int(active.sum())
            coverage_total += int(active.size)
            agreement_matches += int(np.logical_and(greedy_actions == expert_actions, active).sum())
            agreement_active += int(active.sum())
            if use_rs or use_eg:
                # C6: in log_expert_only mode nothing enters the batch, so the
                # optimiser sees exactly the same tensors as an expert-free run.
                expert_actions_buffer.append(expert_actions)
                expert_masks_buffer.append(expert_masks)
            if use_eg:
                expert_weights_buffer.append(expert_weights)
            if use_set_loss:
                if use_shield:
                    allowed_actions = admissible_masks.copy()
                    set_masks = (~allowed_actions.all(axis=-1)).astype(np.float32)
                else:
                    allowed_actions = np.zeros((len(outputs), 5), dtype=np.bool_)
                    set_masks = np.zeros(len(outputs), dtype=np.float32)
                    for agent_index, output in enumerate(outputs):
                        for action in output.allowed_actions:
                            allowed_actions[agent_index, int(action)] = True
                        set_masks[agent_index] = float(
                            output.mask > 0 and bool(output.allowed_actions)
                        )
                for agent_index, output in enumerate(outputs):
                    set_active = bool(set_masks[agent_index] > 0.5)
                    if output.encounter is not None:
                        encounter = output.encounter.value
                        if encounter in set_encounter_total:
                            set_encounter_total[encounter] += 1
                            set_encounter_active[encounter] += int(set_active)
                set_active = set_masks > 0.5
                if bool(set_active.any()):
                    allowed_mass = (
                        actor_probabilities * allowed_actions.astype(np.float32)
                    ).sum(axis=-1)
                    set_allowed_mass_sum += float(allowed_mass[set_active].sum())
                    set_allowed_mass_count += int(set_active.sum())
                expert_allowed_actions_buffer.append(allowed_actions)
                expert_set_masks_buffer.append(set_masks)
                set_actor_probabilities_buffer.append(actor_probabilities)
                set_raw_greedy_actions_buffer.append(greedy_actions)
                set_encounters_buffer.append(
                    [
                        output.encounter.value if output.encounter is not None else None
                        for output in outputs
                    ]
                )
        else:
            expert_actions = None
            expert_masks = None
            expert_weights = None
        next_observations, rewards, terminations, truncations, infos = env.step(
            {agent: int(action) for agent, action in zip(agent_order, actions)}
        )
        if use_rs:
            shaped = rs_shaped_reward(
                np.asarray([rewards[agent] for agent in agent_order]),
                actions,
                expert_actions,
                expert_masks,
                rs_lambda,
            )
            rewards = {agent: float(value) for agent, value in zip(agent_order, shaped)}
        dones = np.asarray(
            [terminations[agent] or truncations[agent] for agent in agent_order], dtype=np.float32
        )
        observations_buffer.append(observations)
        global_buffer.append(observations.reshape(-1))
        actions_buffer.append(actions)
        log_probs_buffer.append(log_probs)
        rewards_buffer.append([rewards[agent] for agent in agent_order])
        dones_buffer.append(dones)
        values_buffer.append(values)
        if outcome_gate_set_loss:
            successful_episode_steps_buffer.append(
                np.zeros(len(agent_order), dtype=np.float32)
            )
            current_episode_step_indices.append(
                len(successful_episode_steps_buffer) - 1
            )
        if bool(dones.all()):
            episode_count += 1
            collision_count += int(any(info["collision"] for info in infos.values()))
            success_count += int(any(info["success"] for info in infos.values()))
            successful_episode = (
                any(info["success"] for info in infos.values())
                and not any(info["collision"] for info in infos.values())
            )
            if outcome_gate_set_loss and successful_episode:
                for step_index in current_episode_step_indices:
                    successful_episode_steps_buffer[step_index].fill(1.0)
            if outcome_gate_set_loss:
                current_episode_step_indices = []
            observations_dict, _ = env.reset(seed=next_seed)
            if use_shield and expert is not None and hasattr(expert, "reset_shield"):
                expert.reset_shield()
            next_seed += 1
        else:
            observations_dict = next_observations
        if admissible_masks is not None:
            admissible_masks_buffer.append(admissible_masks)
    final_observations = np.stack([observations_dict[agent] for agent in agent_order])
    final_values = algo.values(final_observations)
    rewards_array = np.asarray(rewards_buffer, dtype=np.float32)
    dones_array = np.asarray(dones_buffer, dtype=np.float32)
    values_array = np.concatenate(
        [np.asarray(values_buffer, dtype=np.float32), final_values[None, :]], axis=0
    )
    advantages, returns = compute_gae(
        rewards_array, dones_array, values_array, gamma=gamma, gae_lambda=gae_lambda
    )
    raw_set_masks = (
        np.asarray(expert_set_masks_buffer, dtype=np.float32)
        if expert_set_masks_buffer
        else None
    )
    effective_set_masks = raw_set_masks
    intervention_masks = None
    if outcome_gate_set_loss and raw_set_masks is not None:
        (
            effective_set_masks,
            intervention_masks,
        ) = outcome_confirmed_set_masks(
            raw_set_masks,
            np.asarray(expert_allowed_actions_buffer, dtype=np.bool_),
            np.asarray(set_raw_greedy_actions_buffer, dtype=np.int64),
            np.asarray(successful_episode_steps_buffer, dtype=np.float32),
        )
    batch = RolloutBatch(
        observations=torch.as_tensor(np.asarray(observations_buffer), dtype=torch.float32),
        global_states=torch.as_tensor(np.asarray(global_buffer), dtype=torch.float32),
        actions=torch.as_tensor(np.asarray(actions_buffer), dtype=torch.long),
        old_log_probs=torch.as_tensor(np.asarray(log_probs_buffer), dtype=torch.float32),
        returns=torch.as_tensor(returns, dtype=torch.float32),
        advantages=torch.as_tensor(advantages, dtype=torch.float32),
        expert_actions=(
            torch.as_tensor(np.asarray(expert_actions_buffer), dtype=torch.long)
            if expert_actions_buffer
            else None
        ),
        expert_masks=(
            torch.as_tensor(np.asarray(expert_masks_buffer), dtype=torch.float32)
            if expert_masks_buffer
            else None
        ),
        expert_weights=(
            torch.as_tensor(np.asarray(expert_weights_buffer), dtype=torch.float32)
            if expert_weights_buffer
            else None
        ),
        expert_allowed_actions=(
            torch.as_tensor(np.asarray(expert_allowed_actions_buffer), dtype=torch.bool)
            if expert_allowed_actions_buffer
            else None
        ),
        expert_set_masks=(
            torch.as_tensor(effective_set_masks, dtype=torch.float32)
            if effective_set_masks is not None
            else None
        ),
        admissible_masks=(
            torch.as_tensor(np.asarray(admissible_masks_buffer), dtype=torch.bool)
            if admissible_masks_buffer
            else None
        ),
    )
    if outcome_gate_set_loss and effective_set_masks is not None:
        allowed_mass = (
            np.asarray(set_actor_probabilities_buffer, dtype=np.float32)
            * np.asarray(expert_allowed_actions_buffer, dtype=np.float32)
        ).sum(axis=-1)
        effective_active = effective_set_masks > 0.5
        set_allowed_mass = (
            float(allowed_mass[effective_active].mean())
            if bool(effective_active.any())
            else 0.0
        )
    else:
        set_allowed_mass = (
            set_allowed_mass_sum / set_allowed_mass_count if set_allowed_mass_count else 0.0
        )
    set_coverage = (
        float(effective_set_masks.mean())
        if effective_set_masks is not None
        else 0.0
    )
    shield_set_coverage = float(raw_set_masks.mean()) if raw_set_masks is not None else 0.0
    intervention_count = int(intervention_masks.sum()) if intervention_masks is not None else 0
    confirmed_count = int(effective_set_masks.sum()) if effective_set_masks is not None else 0
    raw_active_count = int(raw_set_masks.sum()) if raw_set_masks is not None else 0

    effective_encounter_active = {"head_on": 0, "crossing": 0, "overtaking": 0}
    if effective_set_masks is not None and set_encounters_buffer:
        for encounters, masks in zip(set_encounters_buffer, effective_set_masks):
            for encounter, active in zip(encounters, masks):
                if encounter in effective_encounter_active:
                    effective_encounter_active[encounter] += int(active > 0.5)
    summary = {
        "env_steps": rollout_steps * len(agent_order),
        "episodes": episode_count,
        "collision_rate": collision_count / episode_count if episode_count else 0.0,
        "success_rate": success_count / episode_count if episode_count else 0.0,
        "mean_reward": float(rewards_array.mean()),
        "coverage": (
            float(np.asarray(expert_masks_buffer).mean())
            if expert_masks_buffer
            else float(coverage_active / coverage_total) if coverage_total else 0.0
        ),
        "agreement": agreement_matches / agreement_active if agreement_active else 0.0,
        "guidance_weight_mean": (
            float(np.asarray(expert_weights_buffer).mean())
            if expert_weights_buffer
            else 0.0
        ),
        "set_allowed_mass": set_allowed_mass,
        "set_outside_mass": 1.0 - set_allowed_mass if set_allowed_mass_count else 0.0,
        "set_abstain_rate": 1.0 - set_coverage if expert_set_masks_buffer else 0.0,
        "set_coverage_by_encounter": {
            encounter: (
                effective_encounter_active[encounter] / set_encounter_total[encounter]
                if set_encounter_total[encounter]
                else 0.0
            )
            for encounter in set_encounter_total
        },
        "shield_set_coverage": shield_set_coverage,
        "shield_intervention_rate": (
            intervention_count / raw_active_count if raw_active_count else 0.0
        ),
        "successful_intervention_rate": (
            confirmed_count / intervention_count
            if intervention_count
            else 0.0
        ),
        "distill_set_coverage": set_coverage,
    }
    if use_set_loss:
        summary["coverage"] = set_coverage
        summary["agreement"] = set_allowed_mass
    return batch, summary
