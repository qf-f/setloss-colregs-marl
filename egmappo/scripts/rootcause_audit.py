"""Phase 0 root-cause audits for frozen EG-MAPPO pilots.

These helpers are deliberately read-only: they load checkpoints or collect new
rollouts, compute diagnostics, and never call optimizer.step().
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.distributions import Categorical
import yaml

from egmappo.algo.eg_loss import beta_schedule, eg_auxiliary_loss
from egmappo.algo.mappo import MAPPO, RolloutBatch, compute_gae
from egmappo.algo.rs_reward import rs_shaped_reward
from egmappo.env.kinematics import wrap_to_pi
from egmappo.env.multiship_env import MultiShipEnv
from egmappo.expert.rule_expert import RuleExpert
from egmappo.train.runner import build_rule_expert, evaluation_environment_kwargs


EPS = 1e-12


@dataclass
class AuditRollout:
    batch: RolloutBatch
    rewards_base: np.ndarray
    dones: np.ndarray
    values: np.ndarray
    actions: np.ndarray
    expert_actions: np.ndarray
    expert_masks: np.ndarray
    summary: dict[str, float]


def summarize_scalar(values: Iterable[float]) -> dict:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {"count": 0, "median": None, "p90": None}
    return {
        "count": int(array.size),
        "median": float(np.median(array)),
        "p90": float(np.percentile(array, 90)),
    }


def _environment(config: dict) -> MultiShipEnv:
    env = config["environment"]
    reward = env["reward"]
    return MultiShipEnv(
        n_ships=env["n_ships"],
        max_steps=env["max_steps"],
        dt=env["dt"],
        r_max=env["r_max"],
        yaw_time_constant=env["yaw_time_constant"],
        safety_radius=env["safety_radius"],
        goal_radius=env["goal_radius"],
        goal_reward=reward["goal"],
        progress_coef=reward["progress"],
        collision_penalty=reward["collision"],
        time_cost=reward["time"],
        control_cost=reward["control"],
        initial_distance_scale=env.get("initial_distance_scale", 1.0),
    )


def _load_algo(config: dict, checkpoint: Path, device: str) -> MAPPO:
    env = _environment(config)
    algorithm = config["algorithm"]
    algo = MAPPO(
        obs_dim=env.observation_space(env.possible_agents[0]).shape[0],
        n_agents=env.n_ships,
        learning_rate=algorithm["learning_rate"],
        clip_epsilon=algorithm["clip_epsilon"],
        entropy_coef=algorithm["entropy_coef"],
        value_coef=algorithm["value_coef"],
        epochs=algorithm["epochs"],
        minibatches=algorithm["minibatches"],
        device=device,
    )
    state = torch.load(checkpoint, map_location=algo.device)
    algo.actor.load_state_dict(state["actor"])
    algo.critic.load_state_dict(state["critic"])
    return algo


def _gradient_vector(loss: torch.Tensor, parameters: Iterable[torch.nn.Parameter], *, retain_graph: bool) -> torch.Tensor:
    params = list(parameters)
    grads = torch.autograd.grad(loss, params, retain_graph=retain_graph, allow_unused=True)
    flattened = [
        torch.zeros_like(param).reshape(-1) if grad is None else grad.reshape(-1)
        for param, grad in zip(params, grads)
    ]
    return torch.cat(flattened) if flattened else torch.empty(0, device=loss.device)


def _policy_loss_from_logits(
    logits: torch.Tensor,
    actions: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    clip_epsilon: float,
) -> torch.Tensor:
    distribution = Categorical(logits=logits)
    new_log_probs = distribution.log_prob(actions)
    log_ratio = new_log_probs - old_log_probs
    ratio = log_ratio.exp()
    unclipped = -advantages * ratio
    clipped = -advantages * torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon)
    return torch.maximum(unclipped, clipped).mean()


def _normalized_advantages(batch: RolloutBatch, device: torch.device) -> torch.Tensor:
    advantages = batch.advantages.to(device)
    return (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)


def _time_indices(indices: torch.Tensor | Iterable[int], device: torch.device) -> torch.Tensor:
    return torch.as_tensor(indices, dtype=torch.long, device=device)


def gradient_scale_sample(
    algo: MAPPO,
    batch: RolloutBatch,
    *,
    beta_t: float,
    time_indices: torch.Tensor | Iterable[int],
) -> dict | None:
    """Compare policy and beta*CE actor gradients on one active minibatch."""
    if batch.expert_actions is None or batch.expert_masks is None:
        raise ValueError("gradient audit requires expert labels in the rollout batch")
    device = algo.device
    indices = _time_indices(time_indices, device)
    observations = batch.observations.to(device)
    timesteps, n_agents, obs_dim = observations.shape
    if n_agents != algo.n_agents or obs_dim != algo.obs_dim:
        raise ValueError("batch dimensions do not match this algorithm")
    masks = batch.expert_masks.to(device)[indices].reshape(-1)
    active_samples = int((masks > 0.5).sum().item())
    if active_samples == 0:
        return None

    minibatch_obs = observations[indices].reshape(-1, obs_dim)
    minibatch_actions = batch.actions.to(device)[indices].reshape(-1)
    minibatch_old_log_probs = batch.old_log_probs.to(device)[indices].reshape(-1)
    minibatch_advantages = _normalized_advantages(batch, device)[indices].reshape(-1)
    logits = algo.actor(minibatch_obs)
    policy_loss = _policy_loss_from_logits(
        logits,
        minibatch_actions,
        minibatch_old_log_probs,
        minibatch_advantages,
        algo.clip_epsilon,
    )
    auxiliary_loss = eg_auxiliary_loss(
        logits,
        batch.expert_actions.to(device)[indices].reshape(-1),
        masks,
        beta_t,
    )
    actor_params = list(algo.actor.parameters())
    policy_grad = _gradient_vector(policy_loss, actor_params, retain_graph=True)
    aux_grad = _gradient_vector(auxiliary_loss, actor_params, retain_graph=False)
    policy_norm = float(torch.linalg.vector_norm(policy_grad).detach().cpu())
    aux_norm = float(torch.linalg.vector_norm(aux_grad).detach().cpu())
    denominator = max(policy_norm, EPS)
    if policy_norm <= EPS or aux_norm <= EPS:
        cosine = None
    else:
        cosine = float(torch.dot(policy_grad, aux_grad).detach().cpu() / (policy_norm * aux_norm))
    return {
        "active_samples": active_samples,
        "policy_loss": float(policy_loss.detach().cpu()),
        "auxiliary_loss": float(auxiliary_loss.detach().cpu()),
        "policy_norm": policy_norm,
        "aux_norm": aux_norm,
        "ratio": aux_norm / denominator,
        "cosine": cosine,
    }


def gradient_scale_audit(
    algo: MAPPO,
    batch: RolloutBatch,
    *,
    beta_t: float,
    minibatches: int,
) -> dict:
    indices = torch.arange(batch.observations.shape[0], device=algo.device)
    samples = [
        sample
        for split in torch.tensor_split(indices, minibatches)
        if split.numel()
        for sample in [gradient_scale_sample(algo, batch, beta_t=beta_t, time_indices=split)]
        if sample is not None
    ]
    return {
        "beta_t": float(beta_t),
        "minibatches_with_active_labels": len(samples),
        "ratio": summarize_scalar(item["ratio"] for item in samples),
        "cosine": summarize_scalar(item["cosine"] for item in samples if item["cosine"] is not None),
        "samples": samples,
    }


def rs_perturbation_from_arrays(
    rewards_base: np.ndarray,
    dones: np.ndarray,
    values: np.ndarray,
    actions: np.ndarray,
    expert_actions: np.ndarray,
    expert_masks: np.ndarray,
    *,
    lam: float,
    gamma: float,
    gae_lambda: float,
) -> dict:
    shaped = rs_shaped_reward(rewards_base, actions, expert_actions, expert_masks, lam)
    advantages_base, returns_base = compute_gae(
        np.asarray(rewards_base, dtype=np.float32),
        np.asarray(dones, dtype=np.float32),
        np.asarray(values, dtype=np.float32),
        gamma=gamma,
        gae_lambda=gae_lambda,
    )
    advantages_rs, returns_rs = compute_gae(
        np.asarray(shaped, dtype=np.float32),
        np.asarray(dones, dtype=np.float32),
        np.asarray(values, dtype=np.float32),
        gamma=gamma,
        gae_lambda=gae_lambda,
    )
    base_rms = float(np.sqrt(np.mean(np.square(advantages_base))))
    delta_rms = float(np.sqrt(np.mean(np.square(advantages_rs - advantages_base))))
    return {
        "advantages_base": advantages_base,
        "returns_base": returns_base,
        "advantages_rs": advantages_rs,
        "returns_rs": returns_rs,
        "advantage_rms_base": base_rms,
        "advantage_delta_rms": delta_rms,
        "advantage_rms_ratio": delta_rms / max(base_rms, EPS),
    }


def _policy_gradient_vector_for_advantages(
    algo: MAPPO,
    batch: RolloutBatch,
    advantages: torch.Tensor,
    *,
    time_indices: torch.Tensor,
) -> torch.Tensor:
    device = algo.device
    observations = batch.observations.to(device)
    _, _, obs_dim = observations.shape
    indices = _time_indices(time_indices, device)
    normalized = advantages.to(device)
    normalized = (normalized - normalized.mean()) / (normalized.std(unbiased=False) + 1e-8)
    logits = algo.actor(observations[indices].reshape(-1, obs_dim))
    loss = _policy_loss_from_logits(
        logits,
        batch.actions.to(device)[indices].reshape(-1),
        batch.old_log_probs.to(device)[indices].reshape(-1),
        normalized[indices].reshape(-1),
        algo.clip_epsilon,
    )
    return _gradient_vector(loss, algo.actor.parameters(), retain_graph=False)


def rs_gradient_perturbation(
    algo: MAPPO,
    batch: RolloutBatch,
    advantages_rs: np.ndarray,
) -> dict:
    indices = torch.arange(batch.observations.shape[0], device=algo.device)
    base_grad = _policy_gradient_vector_for_advantages(
        algo, batch, batch.advantages, time_indices=indices
    )
    rs_grad = _policy_gradient_vector_for_advantages(
        algo,
        batch,
        torch.as_tensor(advantages_rs, dtype=torch.float32),
        time_indices=indices,
    )
    base_norm = float(torch.linalg.vector_norm(base_grad).detach().cpu())
    delta_norm = float(torch.linalg.vector_norm(rs_grad - base_grad).detach().cpu())
    rs_norm = float(torch.linalg.vector_norm(rs_grad).detach().cpu())
    return {
        "policy_grad_norm_base": base_norm,
        "policy_grad_norm_rs": rs_norm,
        "policy_grad_delta_norm": delta_norm,
        "policy_grad_delta_ratio": delta_norm / max(base_norm, EPS),
    }


def local_expert_step_metrics(before: dict[str, float], after: dict[str, float]) -> dict:
    delta_goal_distance = before["goal_distance"] - after["goal_distance"]
    delta_heading = before["goal_heading_error"] - after["goal_heading_error"]
    delta_cpa = after["cpa"] - before["cpa"]
    delta_tcpa = before["tcpa"] - after["tcpa"]
    return {
        "delta_goal_distance": float(delta_goal_distance),
        "delta_goal_heading_error": float(delta_heading),
        "delta_cpa": float(delta_cpa),
        "delta_tcpa": float(delta_tcpa),
        "risk_reduced": bool(delta_cpa > 0.0 or (delta_cpa >= 0.0 and delta_tcpa > 0.0)),
    }


def intervention_durations(masks: np.ndarray) -> list[int]:
    mask_array = np.asarray(masks, dtype=np.float32)
    if mask_array.ndim == 1:
        mask_array = mask_array[:, None]
    durations: list[int] = []
    for agent_index in range(mask_array.shape[1]):
        current = 0
        for value in mask_array[:, agent_index]:
            if value > 0.5:
                current += 1
            elif current:
                durations.append(current)
                current = 0
        if current:
            durations.append(current)
    return durations


def _goal_distance(env: MultiShipEnv, agent: str) -> float:
    return float(env._goal_distance(agent))


def _goal_heading_error(env: MultiShipEnv, agent: str) -> float:
    state = env._states[agent]
    goal_x, goal_y = env._goals[agent]
    desired = math.atan2(goal_y - state.y, goal_x - state.x)
    return float(abs(wrap_to_pi(desired - state.heading)))


def _nearest_cpa_tcpa(env: MultiShipEnv, agent: str) -> tuple[float, float]:
    pairs = [
        env._cpa_tcpa(agent, other)
        for other in env.possible_agents
        if other != agent
    ]
    if not pairs:
        return env.obs_distance_scale, env.obs_time_scale
    return min(pairs, key=lambda item: item[0])


def _state_metrics(env: MultiShipEnv, agent: str) -> dict[str, float]:
    cpa, tcpa = _nearest_cpa_tcpa(env, agent)
    return {
        "goal_distance": _goal_distance(env, agent),
        "goal_heading_error": _goal_heading_error(env, agent),
        "cpa": float(cpa),
        "tcpa": float(tcpa),
    }


def _greedy_actions(algo: MAPPO, observations: dict[str, np.ndarray], agents: list[str]) -> dict[str, int]:
    matrix = np.stack([observations[agent] for agent in agents])
    with torch.no_grad():
        logits = algo.actor(torch.as_tensor(matrix, dtype=torch.float32, device=algo.device))
    return {
        agent: int(action)
        for agent, action in zip(agents, logits.argmax(dim=-1).cpu().numpy())
    }


def _branch_rollout(
    env: MultiShipEnv,
    algo: MAPPO,
    observations: dict[str, np.ndarray],
    *,
    agent: str,
    first_action: int,
    horizon: int,
) -> dict[str, float]:
    branch = deepcopy(env)
    branch_obs = {key: value.copy() for key, value in observations.items()}
    start_distance = _goal_distance(branch, agent)
    total_return = 0.0
    first = True
    steps = 0
    while branch.agents and steps < horizon:
        actions = _greedy_actions(algo, branch_obs, branch.agents)
        if first:
            actions[agent] = int(first_action)
            first = False
        branch_obs, rewards, _, _, _ = branch.step(actions)
        total_return += float(rewards[agent])
        steps += 1
    return {
        "return": total_return,
        "goal_progress": start_distance - _goal_distance(branch, agent),
        "steps": steps,
    }


def _one_step_counterfactual(
    env: MultiShipEnv,
    observations: dict[str, np.ndarray],
    algo: MAPPO,
    *,
    agent: str,
    action: int,
) -> dict:
    branch = deepcopy(env)
    before = _state_metrics(branch, agent)
    actions = _greedy_actions(algo, observations, branch.agents)
    actions[agent] = int(action)
    branch.step(actions)
    after = _state_metrics(branch, agent)
    return local_expert_step_metrics(before, after)


def collect_audit_rollout(
    env: MultiShipEnv,
    algo: MAPPO,
    expert: RuleExpert,
    *,
    rollout_steps: int,
    seed_start: int,
    gamma: float,
    gae_lambda: float,
) -> AuditRollout:
    observations_dict, _ = env.reset(seed=seed_start)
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
    episode_count = 0
    next_seed = seed_start + 1
    for _ in range(rollout_steps):
        observations = np.stack([observations_dict[agent] for agent in agent_order])
        actions, log_probs, values = algo.act(observations)
        outputs = [expert.act(observations_dict[agent]) for agent in agent_order]
        expert_actions = np.asarray([output.action for output in outputs], dtype=np.int64)
        expert_masks = np.asarray([output.mask for output in outputs], dtype=np.float32)
        next_observations, rewards, terminations, truncations, _ = env.step(
            {agent: int(action) for agent, action in zip(agent_order, actions)}
        )
        dones = np.asarray(
            [terminations[agent] or truncations[agent] for agent in agent_order],
            dtype=np.float32,
        )
        observations_buffer.append(observations)
        global_buffer.append(observations.reshape(-1))
        actions_buffer.append(actions)
        log_probs_buffer.append(log_probs)
        rewards_buffer.append([rewards[agent] for agent in agent_order])
        dones_buffer.append(dones)
        values_buffer.append(values)
        expert_actions_buffer.append(expert_actions)
        expert_masks_buffer.append(expert_masks)
        if bool(dones.all()):
            episode_count += 1
            observations_dict, _ = env.reset(seed=next_seed)
            next_seed += 1
        else:
            observations_dict = next_observations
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
    batch = RolloutBatch(
        observations=torch.as_tensor(np.asarray(observations_buffer), dtype=torch.float32),
        global_states=torch.as_tensor(np.asarray(global_buffer), dtype=torch.float32),
        actions=torch.as_tensor(np.asarray(actions_buffer), dtype=torch.long),
        old_log_probs=torch.as_tensor(np.asarray(log_probs_buffer), dtype=torch.float32),
        returns=torch.as_tensor(returns, dtype=torch.float32),
        advantages=torch.as_tensor(advantages, dtype=torch.float32),
        expert_actions=torch.as_tensor(np.asarray(expert_actions_buffer), dtype=torch.long),
        expert_masks=torch.as_tensor(np.asarray(expert_masks_buffer), dtype=torch.float32),
    )
    return AuditRollout(
        batch=batch,
        rewards_base=rewards_array,
        dones=dones_array,
        values=values_array,
        actions=np.asarray(actions_buffer, dtype=np.int64),
        expert_actions=np.asarray(expert_actions_buffer, dtype=np.int64),
        expert_masks=np.asarray(expert_masks_buffer, dtype=np.float32),
        summary={
            "env_steps": float(rollout_steps * len(agent_order)),
            "episodes": float(episode_count),
            "coverage": float(np.asarray(expert_masks_buffer, dtype=np.float32).mean()),
        },
    )


def local_expert_validity_audit(
    env: MultiShipEnv,
    algo: MAPPO,
    expert: RuleExpert,
    *,
    rollout_steps: int,
    seed_start: int,
    horizons: tuple[int, ...] = (5, 10, 20),
    max_samples: int = 128,
) -> dict:
    observations, _ = env.reset(seed=seed_start)
    next_seed = seed_start + 1
    records = []
    mask_rows = []
    for _ in range(rollout_steps):
        if len(records) >= max_samples:
            break
        agents = list(env.agents)
        labels = {agent: expert.act(observations[agent]) for agent in agents}
        greedy = _greedy_actions(algo, observations, agents)
        mask_rows.append([labels[agent].mask for agent in env.possible_agents])
        for agent in agents:
            label = labels[agent]
            if label.mask <= 0:
                continue
            record = {
                "agent": agent,
                "expert_action": int(label.action),
                "policy_action": int(greedy[agent]),
                "one_step_expert": _one_step_counterfactual(
                    env, observations, algo, agent=agent, action=label.action
                ),
                "one_step_policy": _one_step_counterfactual(
                    env, observations, algo, agent=agent, action=greedy[agent]
                ),
                "horizons": {},
            }
            for horizon in horizons:
                record["horizons"][str(horizon)] = {
                    "expert": _branch_rollout(
                        env,
                        algo,
                        observations,
                        agent=agent,
                        first_action=label.action,
                        horizon=horizon,
                    ),
                    "policy": _branch_rollout(
                        env,
                        algo,
                        observations,
                        agent=agent,
                        first_action=greedy[agent],
                        horizon=horizon,
                    ),
                }
            records.append(record)
            if len(records) >= max_samples:
                break
        sampled_actions, _, _ = algo.act(np.stack([observations[agent] for agent in agents]))
        observations, _, terminations, truncations, _ = env.step(
            {agent: int(action) for agent, action in zip(agents, sampled_actions)}
        )
        if all(terminations[agent] or truncations[agent] for agent in agents):
            observations, _ = env.reset(seed=next_seed)
            next_seed += 1

    def _record_values(path: tuple[str, ...]) -> list[float]:
        result = []
        for record in records:
            node = record
            for part in path:
                node = node[part]
            result.append(float(node))
        return result

    summary = {
        "samples": len(records),
        "expert_delta_goal_distance": summarize_scalar(
            _record_values(("one_step_expert", "delta_goal_distance"))
        ),
        "expert_delta_goal_heading_error": summarize_scalar(
            _record_values(("one_step_expert", "delta_goal_heading_error"))
        ),
        "expert_delta_cpa": summarize_scalar(_record_values(("one_step_expert", "delta_cpa"))),
        "expert_risk_reduced_rate": (
            sum(bool(record["one_step_expert"]["risk_reduced"]) for record in records) / len(records)
            if records
            else None
        ),
        "policy_delta_goal_distance": summarize_scalar(
            _record_values(("one_step_policy", "delta_goal_distance"))
        ),
        "policy_delta_goal_heading_error": summarize_scalar(
            _record_values(("one_step_policy", "delta_goal_heading_error"))
        ),
        "intervention_duration": summarize_scalar(intervention_durations(np.asarray(mask_rows))),
    }
    for horizon in horizons:
        key = str(horizon)
        summary[f"horizon_{horizon}_expert_return"] = summarize_scalar(
            record["horizons"][key]["expert"]["return"] for record in records
        )
        summary[f"horizon_{horizon}_policy_return"] = summarize_scalar(
            record["horizons"][key]["policy"]["return"] for record in records
        )
        summary[f"horizon_{horizon}_expert_goal_progress"] = summarize_scalar(
            record["horizons"][key]["expert"]["goal_progress"] for record in records
        )
        summary[f"horizon_{horizon}_policy_goal_progress"] = summarize_scalar(
            record["horizons"][key]["policy"]["goal_progress"] for record in records
        )
    return {"summary": summary, "records": records[:20]}


def run_phase0_audit(
    *,
    config_path: Path,
    checkpoint_dir: Path,
    output: Path,
    seeds: list[int],
    rollout_steps: int,
    local_samples: int,
    device: str,
) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    algorithm = config["algorithm"]
    env_for_expert = _environment(config)
    expert = build_rule_expert(config, n_neighbors=env_for_expert.n_ships - 1)
    report = {
        "phase": "0_rootcause_audit",
        "config": str(config_path),
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_stage": "final_only",
        "note": (
            "Existing artifacts only contain final checkpoints; early/mid gradient-scale "
            "audits require future checkpoint dumps and are not inferred here."
        ),
        "seeds": seeds,
        "rollout_steps": rollout_steps,
        "audits": {"A_gradient_scale": [], "B_rs_perturbation": [], "C_local_expert": []},
    }
    for seed in seeds:
        eg_checkpoint = checkpoint_dir / f"eg_seed{seed}.pt"
        mappo_checkpoint = checkpoint_dir / f"mappo_seed{seed}.pt"
        if eg_checkpoint.exists():
            eg_algo = _load_algo(config, eg_checkpoint, device)
            eg_rollout = collect_audit_rollout(
                _environment(config),
                eg_algo,
                expert,
                rollout_steps=rollout_steps,
                seed_start=10_000 + seed * 100,
                gamma=algorithm["gamma"],
                gae_lambda=algorithm["gae_lambda"],
            )
            beta_final = beta_schedule(
                config["pilot"]["iterations"] * algorithm["rollout_steps"],
                total=config["pilot"]["iterations"] * algorithm["rollout_steps"],
                cover_frac=config["expert"]["cover_frac"],
                beta0=config["expert"]["beta0"],
            )
            beta_initial = float(config["expert"]["beta0"])
            report["audits"]["A_gradient_scale"].append(
                {
                    "seed": seed,
                    "checkpoint": str(eg_checkpoint),
                    "rollout": eg_rollout.summary,
                    "initial_beta_counterfactual": gradient_scale_audit(
                        eg_algo,
                        eg_rollout.batch,
                        beta_t=beta_initial,
                        minibatches=algorithm["minibatches"],
                    ),
                    "final_beta": beta_final,
                    "final_beta_audit": gradient_scale_audit(
                        eg_algo,
                        eg_rollout.batch,
                        beta_t=beta_final,
                        minibatches=algorithm["minibatches"],
                    ),
                }
            )
        if mappo_checkpoint.exists():
            mappo_algo = _load_algo(config, mappo_checkpoint, device)
            audit_rollout = collect_audit_rollout(
                _environment(config),
                mappo_algo,
                expert,
                rollout_steps=rollout_steps,
                seed_start=20_000 + seed * 100,
                gamma=algorithm["gamma"],
                gae_lambda=algorithm["gae_lambda"],
            )
            rs = rs_perturbation_from_arrays(
                audit_rollout.rewards_base,
                audit_rollout.dones,
                audit_rollout.values,
                audit_rollout.actions,
                audit_rollout.expert_actions,
                audit_rollout.expert_masks,
                lam=config["expert"]["lambda"],
                gamma=algorithm["gamma"],
                gae_lambda=algorithm["gae_lambda"],
            )
            grad = rs_gradient_perturbation(mappo_algo, audit_rollout.batch, rs["advantages_rs"])
            report["audits"]["B_rs_perturbation"].append(
                {
                    "seed": seed,
                    "checkpoint": str(mappo_checkpoint),
                    "rollout": audit_rollout.summary,
                    "advantage_rms_ratio": rs["advantage_rms_ratio"],
                    **grad,
                }
            )
            local = local_expert_validity_audit(
                _environment(config),
                mappo_algo,
                expert,
                rollout_steps=rollout_steps,
                seed_start=30_000 + seed * 100,
                max_samples=local_samples,
            )
            report["audits"]["C_local_expert"].append(
                {"seed": seed, "checkpoint": str(mappo_checkpoint), **local}
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/egmappo.yaml"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("results/pilot"))
    parser.add_argument("--output", type=Path, default=Path("results/rootcause_phase0_audit.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13])
    parser.add_argument("--rollout-steps", type=int, default=512)
    parser.add_argument("--local-samples", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    report = run_phase0_audit(
        config_path=args.config,
        checkpoint_dir=args.checkpoint_dir,
        output=args.output,
        seeds=args.seeds,
        rollout_steps=args.rollout_steps,
        local_samples=args.local_samples,
        device=args.device,
    )
    print(json.dumps(report["audits"], indent=2))


if __name__ == "__main__":
    main()
