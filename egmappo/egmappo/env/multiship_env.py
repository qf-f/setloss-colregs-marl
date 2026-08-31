"""Small deterministic PettingZoo parallel environment for EG-MAPPO."""

from __future__ import annotations

import math
from typing import Any

import gymnasium
import numpy as np
from pettingzoo import ParallelEnv

from .kinematics import VesselState, step_kinematics, wrap_to_pi
from .scenarios import Scenario, generate_scenario


class MultiShipEnv(ParallelEnv):
    metadata = {"name": "egmappo_multiship_v0", "render_modes": []}

    def __init__(
        self,
        n_ships: int = 2,
        *,
        max_steps: int = 100,
        dt: float = 1.0,
        r_max: float = 0.10,
        yaw_time_constant: float = 5.0,
        safety_radius: float = 2.0,
        goal_radius: float = 5.0,
        goal_reward: float = 10.0,
        progress_coef: float = 0.1,
        collision_penalty: float = 10.0,
        time_cost: float = 0.01,
        control_cost: float = 0.002,
        risk_penalty_lambda: float = 0.0,
        initial_distance_scale: float = 1.0,
        obs_distance_scale: float = 100.0,
        obs_time_scale: float = 100.0,
    ) -> None:
        if n_ships not in (2, 3):
            raise ValueError("n_ships must be 2 or 3")
        self.n_ships = n_ships
        self.possible_agents = [f"agent_{i}" for i in range(n_ships)]
        self.agents = list(self.possible_agents)
        self.max_steps = max_steps
        self.dt = dt
        self.r_max = r_max
        self.yaw_time_constant = yaw_time_constant
        self.safety_radius = safety_radius
        self.goal_radius = goal_radius
        self.goal_reward = goal_reward
        self.progress_coef = progress_coef
        self.collision_penalty = collision_penalty
        self.time_cost = time_cost
        self.control_cost = control_cost
        if risk_penalty_lambda < 0.0:
            raise ValueError("risk_penalty_lambda must be non-negative")
        self.risk_penalty_lambda = float(risk_penalty_lambda)
        self.initial_distance_scale = initial_distance_scale
        self.obs_distance_scale = obs_distance_scale
        self.obs_time_scale = obs_time_scale
        self._observation_dim = 6 + 9 * (n_ships - 1)
        self._action_spaces = {agent: gymnasium.spaces.Discrete(5) for agent in self.possible_agents}
        self._observation_spaces = {
            agent: gymnasium.spaces.Box(-np.inf, np.inf, (self._observation_dim,), dtype=np.float32)
            for agent in self.possible_agents
        }
        self._rng = np.random.default_rng()
        self._step_count = 0
        self._scenario: Scenario | None = None
        self._states: dict[str, VesselState] = {}
        self._goals: dict[str, tuple[float, float]] = {}
        self._previous_goal_dist: dict[str, float] = {}
        self._goal_paid: set[str] = set()
        self._history: list[dict[str, VesselState]] = []

    def observation_space(self, agent):
        return self._observation_spaces[agent]

    def action_space(self, agent):
        return self._action_spaces[agent]

    @property
    def scenario(self) -> Scenario:
        if self._scenario is None:
            raise RuntimeError("reset must be called before accessing scenario")
        return self._scenario

    @property
    def episode_states(self) -> dict[str, list[VesselState]]:
        """Full per-agent state history (needed for process-based COLREGs metrics)."""
        return {
            agent: [states[agent] for states in self._history]
            for agent in self.possible_agents
        }

    @property
    def episode_trajectory(self) -> dict[str, list[tuple[float, float]]]:
        return {
            agent: [(states[agent].x, states[agent].y) for states in self._history]
            for agent in self.possible_agents
        }

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        injected = (options or {}).get("scenario")
        if injected is not None:
            # Held-out evaluation families supply their own geometry. Nothing
            # else about the environment changes.
            self._scenario = injected
        else:
            kinds = ("head_on", "crossing", "overtaking")
            kind = kinds[(0 if seed is None else int(seed)) % len(kinds)]
            self._scenario = generate_scenario(
                kind,
                self.n_ships,
                self._rng,
                initial_distance_scale=self.initial_distance_scale,
            )
        self.agents = list(self.possible_agents)
        self._states = {
            agent: VesselState(v.x, v.y, v.heading, v.speed, 0.0)
            for agent, v in zip(self.agents, self._scenario.vessels)
        }
        self._goals = {
            agent: (v.goal_x, v.goal_y)
            for agent, v in zip(self.agents, self._scenario.vessels)
        }
        self._previous_goal_dist = {agent: self._goal_distance(agent) for agent in self.agents}
        self._goal_paid = set()
        self._step_count = 0
        self._history = [dict(self._states)]
        return self._observations(), self._infos(collision=False)

    def step(self, actions: dict[str, int]):
        if not self.agents:
            raise RuntimeError("step called after all agents terminated; call reset")
        if set(actions) != set(self.agents):
            raise ValueError("actions must contain exactly the live agents")
        for agent in self.agents:
            self._states[agent] = step_kinematics(
                self._states[agent],
                int(actions[agent]),
                dt=self.dt,
                r_max=self.r_max,
                yaw_time_constant=self.yaw_time_constant,
            )
        self._step_count += 1
        self._history.append(dict(self._states))
        collision = self._collision()
        distances = {agent: self._goal_distance(agent) for agent in self.agents}
        reached = {agent for agent, distance in distances.items() if distance <= self.goal_radius}
        previously_reached = set(self._goal_paid)
        rewards = {}
        for agent in self.agents:
            if agent in previously_reached:
                rewards[agent] = float(-self.collision_penalty if collision else 0.0)
                continue
            previous = self._previous_goal_dist[agent]
            reward = self.progress_coef * (previous - distances[agent]) - self.time_cost
            reward -= self.control_cost * abs(int(actions[agent]) - 2)
            if agent in reached and agent not in self._goal_paid:
                reward += self.goal_reward
                self._goal_paid.add(agent)
            if collision:
                reward -= self.collision_penalty
            if self.risk_penalty_lambda > 0.0 and not collision:
                nearest = min(
                    self._distance(agent, other)
                    for other in self.possible_agents
                    if other != agent
                )
                collision_distance = 2.0 * self.safety_radius
                compliance_distance = 6.0
                if collision_distance <= nearest < compliance_distance:
                    reward -= self.risk_penalty_lambda * (
                        (compliance_distance - nearest)
                        / (compliance_distance - collision_distance)
                    )
            rewards[agent] = float(reward)
        self._previous_goal_dist = distances
        terminated = collision or len(self._goal_paid) == len(self.agents)
        truncated = self._step_count >= self.max_steps and not terminated
        terminations = {agent: bool(terminated) for agent in self.agents}
        truncations = {agent: bool(truncated) for agent in self.agents}
        infos = self._infos(collision=collision)
        observations = self._observations()
        if terminated or truncated:
            self.agents = []
        return observations, rewards, terminations, truncations, infos

    def _goal_distance(self, agent: str) -> float:
        x, y = self._states[agent].x, self._states[agent].y
        gx, gy = self._goals[agent]
        return math.hypot(gx - x, gy - y)

    def _observations(self) -> dict[str, np.ndarray]:
        result = {}
        for agent in self.possible_agents:
            state = self._states[agent]
            gx, gy = self._goals[agent]
            goal_angle = math.atan2(gy - state.y, gx - state.x) - state.heading
            goal_angle = wrap_to_pi(goal_angle)
            values = [
                state.speed / 10.0,
                math.sin(state.heading),
                math.cos(state.heading),
                min(self._goal_distance(agent) / self.obs_distance_scale, 10.0),
                math.sin(goal_angle),
                math.cos(goal_angle),
            ]
            neighbours = sorted(
                (other for other in self.possible_agents if other != agent),
                key=lambda other: (self._distance(agent, other), other),
            )
            for other in neighbours:
                own = self._states[agent]
                target = self._states[other]
                rel_x, rel_y = target.x - own.x, target.y - own.y
                rel_vx = target.speed * math.cos(target.heading) - own.speed * math.cos(own.heading)
                rel_vy = target.speed * math.sin(target.heading) - own.speed * math.sin(own.heading)
                distance = math.hypot(rel_x, rel_y)
                cpa, tcpa = self._cpa_tcpa(agent, other)
                bearing = wrap_to_pi(math.atan2(rel_y, rel_x) - own.heading)
                values.extend([
                    rel_x / self.obs_distance_scale,
                    rel_y / self.obs_distance_scale,
                    rel_vx / 10.0,
                    rel_vy / 10.0,
                    min(distance / self.obs_distance_scale, 10.0),
                    min(cpa / self.obs_distance_scale, 10.0),
                    min(tcpa / self.obs_time_scale, 10.0),
                    math.sin(bearing),
                    math.cos(bearing),
                ])
            result[agent] = np.asarray(values, dtype=np.float32)
        return result

    def _cpa_tcpa(self, own_agent: str, other_agent: str) -> tuple[float, float]:
        own, other = self._states[own_agent], self._states[other_agent]
        px, py = other.x - own.x, other.y - own.y
        vx = other.speed * math.cos(other.heading) - own.speed * math.cos(own.heading)
        vy = other.speed * math.sin(other.heading) - own.speed * math.sin(own.heading)
        speed_sq = vx * vx + vy * vy
        if speed_sq <= 1e-8:
            return self.obs_distance_scale, self.obs_time_scale
        tcpa = max(0.0, -(px * vx + py * vy) / speed_sq)
        cpa = math.hypot(px + vx * tcpa, py + vy * tcpa)
        return cpa, tcpa

    def _distance(self, first: str, second: str) -> float:
        a, b = self._states[first], self._states[second]
        return math.hypot(a.x - b.x, a.y - b.y)

    def _collision(self) -> bool:
        return any(
            self._distance(first, second) < 2.0 * self.safety_radius
            for index, first in enumerate(self.possible_agents)
            for second in self.possible_agents[index + 1 :]
        )

    def _infos(self, collision: bool) -> dict[str, dict[str, Any]]:
        return {
            agent: {
                "position": (float(self._states[agent].x), float(self._states[agent].y)),
                "heading": float(self._states[agent].heading),
                "speed": float(self._states[agent].speed),
                "collision": bool(collision),
                "goal_reached": agent in self._goal_paid,
                "success": len(self._goal_paid) == self.n_ships and not collision,
                "step": self._step_count,
            }
            for agent in self.possible_agents
        }

    def close(self):
        return None
