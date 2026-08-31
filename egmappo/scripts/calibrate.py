"""Pre-training calibration A/B; Gate A is implemented first."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from egmappo.algo.mappo import MAPPO, collect_rollout
from egmappo.env.colregs import EncounterType, Obligation, classify_encounter
from egmappo.env.multiship_env import MultiShipEnv
from egmappo.eval.metrics import EncounterGeometry, compliance_geometric
from egmappo.eval.evaluator import evaluate_policy
from egmappo.expert.rule_expert import RuleExpert


def expert_only_episode(
    seed: int,
    n_ships: int = 2,
    max_steps: int = 100,
    goal_radius: float = 5.0,
    initial_distance_scale: float = 1.0,
) -> dict:
    env = MultiShipEnv(
        n_ships=n_ships,
        max_steps=max_steps,
        goal_radius=goal_radius,
        initial_distance_scale=initial_distance_scale,
    )
    observations, _ = env.reset(seed=seed)
    expert = RuleExpert(n_neighbors=n_ships - 1)
    collision = False
    success = False
    while env.agents:
        actions = {agent: expert.act(observations[agent]).action for agent in env.agents}
        observations, _, terminations, _, infos = env.step(actions)
        collision = collision or any(info["collision"] for info in infos.values())
        success = success or any(info["success"] for info in infos.values())
    geometry = []
    for i, own in enumerate(env.possible_agents):
        for target in env.possible_agents[i + 1 :]:
            first = env.scenario.vessels[i]
            second = env.scenario.vessels[env.possible_agents.index(target)]
            result = classify_encounter(first, second)
            geometry.append(EncounterGeometry(own, target, result.encounter, result.obligation))
    return {
        "seed": seed,
        "collision": bool(collision),
        "success": bool(success),
        "compliance": compliance_geometric(env.episode_trajectory, geometry, d_safe=2 * env.safety_radius),
        "steps": len(env.episode_trajectory[env.possible_agents[0]]) - 1,
    }


def calibrate_expert(
    seeds: list[int],
    n_ships: int = 2,
    *,
    max_steps: int = 100,
    goal_radius: float = 5.0,
    initial_distance_scale: float = 1.0,
) -> dict:
    episodes = [
        expert_only_episode(
            seed,
            n_ships=n_ships,
            max_steps=max_steps,
            goal_radius=goal_radius,
            initial_distance_scale=initial_distance_scale,
        )
        for seed in seeds
    ]
    return {
        "calibration": "A_expert_only",
        "n_ships": n_ships,
        "seeds": seeds,
        "max_steps": max_steps,
        "goal_radius": goal_radius,
        "initial_distance_scale": initial_distance_scale,
        "episodes": episodes,
        "collision_rate": sum(item["collision"] for item in episodes) / len(episodes),
        "success_rate": sum(item["success"] for item in episodes) / len(episodes),
        "compliance_mean": sum(item["compliance"] for item in episodes) / len(episodes),
    }


def calibrate_vanilla(
    *,
    train_seed: int,
    eval_seeds: list[int],
    n_ships: int = 2,
    iterations: int = 20,
    rollout_steps: int = 256,
    device: str = "cpu",
    progress_coef: float = 0.1,
    entropy_coef: float = 0.01,
    goal_radius: float = 5.0,
    max_steps: int = 100,
) -> dict:
    if train_seed in set(eval_seeds):
        raise ValueError("training and evaluation seeds must not overlap")
    np.random.seed(train_seed)
    torch.manual_seed(train_seed)
    env = MultiShipEnv(
        n_ships=n_ships,
        progress_coef=progress_coef,
        goal_radius=goal_radius,
        max_steps=max_steps,
    )
    obs_dim = env.observation_space(env.possible_agents[0]).shape[0]
    algo = MAPPO(
        obs_dim=obs_dim,
        n_agents=n_ships,
        device=device,
        entropy_coef=entropy_coef,
    )
    curve = []
    cumulative_steps = 0
    for iteration in range(iterations):
        batch, rollout = collect_rollout(
            env,
            algo,
            rollout_steps=rollout_steps,
            seed_start=train_seed + iteration * 1000,
        )
        update = algo.update(batch)
        cumulative_steps += int(rollout["env_steps"])
        curve.append({"iteration": iteration, **rollout, "env_steps": cumulative_steps, **update})
    return {
        "calibration": "B_vanilla_mappo",
        "n_ships": n_ships,
        "train_seed": train_seed,
        "eval_seeds": eval_seeds,
        "iterations": iterations,
        "rollout_steps": rollout_steps,
        "progress_coef": progress_coef,
        "entropy_coef": entropy_coef,
        "goal_radius": goal_radius,
        "max_steps": max_steps,
        "curve": curve,
        "evaluation": evaluate_policy(
            algo,
            eval_seeds,
            n_ships,
            goal_radius=goal_radius,
            max_steps=max_steps,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("expert", "vanilla"), default="expert")
    parser.add_argument("--n-ships", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--progress-coef", type=float, default=0.1)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--goal-radius", type=float, default=5.0)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--initial-distance-scale", type=float, default=1.0)
    args = parser.parse_args()
    if args.mode == "expert":
        result = calibrate_expert(
            args.seeds,
            n_ships=args.n_ships,
            max_steps=args.max_steps,
            goal_radius=args.goal_radius,
            initial_distance_scale=args.initial_distance_scale,
        )
    else:
        result = calibrate_vanilla(
            train_seed=args.seeds[0],
            eval_seeds=args.seeds[1:],
            n_ships=args.n_ships,
            iterations=args.iterations,
            rollout_steps=args.rollout_steps,
            device=args.device,
            progress_coef=args.progress_coef,
            entropy_coef=args.entropy_coef,
            goal_radius=args.goal_radius,
            max_steps=args.max_steps,
        )
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
