"""Held-out deterministic policy evaluation."""

from __future__ import annotations

import numpy as np
import torch

from egmappo.env.colregs import classify_encounter
from egmappo.env.multiship_env import MultiShipEnv
from egmappo.eval.metrics import EncounterGeometry, compliance_geometric
from egmappo.eval.colregs_compliance import (
    EpisodeRecord, RuleAdherenceSpec, assess_episode, compliant_success,
)


def evaluate_policy(
    algo,
    seeds: list[int],
    n_ships: int,
    *,
    goal_radius: float = 5.0,
    max_steps: int = 100,
    initial_distance_scale: float = 1.0,
    adherence_spec: RuleAdherenceSpec | None = None,
    step_audit_seeds: tuple[int, ...] = (),
    expert=None,
    use_shield: bool = False,
) -> dict:
    if use_shield and expert is None:
        raise ValueError("shielded evaluation requires an expert")
    spec = adherence_spec or RuleAdherenceSpec()
    episodes = []
    step_audit = {}
    action_counts = [0] * 5
    shield_active_steps = 0
    shield_steps = 0
    for seed in seeds:
        env = MultiShipEnv(
            n_ships=n_ships,
            goal_radius=goal_radius,
            max_steps=max_steps,
            initial_distance_scale=initial_distance_scale,
        )
        observations, _ = env.reset(seed=seed)
        if use_shield and hasattr(expert, "reset_shield"):
            expert.reset_shield()
        collision = False
        success = False
        chosen_actions = []
        minimum_goal_distance = {agent: float("inf") for agent in env.possible_agents}
        while env.agents:
            matrix = np.stack([observations[agent] for agent in env.possible_agents])
            admissible_masks = None
            if use_shield:
                admissible_masks = np.stack(
                    [expert.shield_admissible(observations[agent], agent) for agent in env.possible_agents]
                )
                shield_active_steps += int((~admissible_masks.all(axis=-1)).sum())
                shield_steps += int(admissible_masks.shape[0])
            with torch.no_grad():
                logits = algo.actor(torch.as_tensor(matrix, dtype=torch.float32, device=algo.device))
                if admissible_masks is not None:
                    logits = logits.masked_fill(
                        ~torch.as_tensor(admissible_masks, dtype=torch.bool, device=algo.device), -1e9
                    )
                selected = logits.argmax(dim=-1).cpu().numpy()
            for action in selected:
                action_counts[int(action)] += 1
            chosen_actions.append([int(a) for a in selected])
            observations, _, _, _, infos = env.step(
                {agent: int(action) for agent, action in zip(env.possible_agents, selected)}
            )
            collision = collision or any(info["collision"] for info in infos.values())
            success = success or any(info["success"] for info in infos.values())
            for agent in env.possible_agents:
                minimum_goal_distance[agent] = min(
                    minimum_goal_distance[agent], env._goal_distance(agent)
                )
        first, second = env.scenario.vessels[:2]
        encounter = classify_encounter(first, second)
        geometry = [
            EncounterGeometry("agent_0", "agent_1", encounter.encounter, encounter.obligation)
        ]
        record = EpisodeRecord(
            encounter=env.scenario.kind,
            states=env.episode_states,
            goals={a: env._goals[a] for a in env.possible_agents},
            goal_radius=env.goal_radius,
            collided=collision,
        )
        adherence = assess_episode(record, spec)
        cs = compliant_success(success, not collision, adherence.rule_adherent)
        if seed in step_audit_seeds:
            step_audit[str(seed)] = _step_audit(env, chosen_actions, adherence)
        episodes.append(
            {
                "seed": seed,
                "encounter_type": env.scenario.kind,
                "rule_adherent": bool(adherence.rule_adherent),
                "compliant_success": bool(cs),
                "adherence": {
                    "risk_window": adherence.risk_window,
                    "min_separation": adherence.min_separation,
                    "manoeuvre_correct": adherence.manoeuvre_correct,
                    "separation_ok": adherence.separation_ok,
                    "passing_side_correct": adherence.passing_side_correct,
                    "resumed_to_goal": adherence.resumed_to_goal,
                    "net_alteration_deg": adherence.net_alteration_deg,
                    "reasons": adherence.reasons,
                },
                "scenario_signature": {
                    "kind": env.scenario.kind,
                    "vessels": [
                        [
                            float(vessel.x),
                            float(vessel.y),
                            float(vessel.heading),
                            float(vessel.speed),
                            float(vessel.goal_x),
                            float(vessel.goal_y),
                        ]
                        for vessel in env.scenario.vessels
                    ],
                },
                "collision": collision,
                "success": success,
                "compliance": compliance_geometric(
                    env.episode_trajectory,
                    geometry,
                    # Keep geometric compliance stricter than collision.
                    d_safe=max(6.0, 2 * env.safety_radius + 1e-6),
                ),
                "minimum_goal_distance": minimum_goal_distance,
            }
        )
    by_encounter = {}
    for encounter_type in sorted({item["encounter_type"] for item in episodes}):
        subgroup = [item for item in episodes if item["encounter_type"] == encounter_type]
        by_encounter[encounter_type] = {
            "count": len(subgroup),
            "success_rate": sum(item["success"] for item in subgroup) / len(subgroup),
            "collision_rate": sum(item["collision"] for item in subgroup) / len(subgroup),
            "compliance_mean": sum(item["compliance"] for item in subgroup) / len(subgroup),
            "rule_adherence_rate": sum(item["rule_adherent"] for item in subgroup) / len(subgroup),
            "compliant_success_rate": sum(item["compliant_success"] for item in subgroup) / len(subgroup),
        }
    return {
        "episodes": episodes,
        "by_encounter": by_encounter,
        "collision_rate": sum(item["collision"] for item in episodes) / len(episodes),
        "success_rate": sum(item["success"] for item in episodes) / len(episodes),
        "compliance_mean": sum(item["compliance"] for item in episodes) / len(episodes),
        "rule_adherence_rate": sum(item["rule_adherent"] for item in episodes) / len(episodes),
        "compliant_success_rate": sum(item["compliant_success"] for item in episodes) / len(episodes),
        "adherence_failure_reasons": _reason_counts(episodes),
        "step_audit": step_audit,
        "action_counts": action_counts,
        "shield_active_fraction": shield_active_steps / shield_steps if shield_steps else 0.0,
    }


def _reason_counts(episodes) -> dict[str, int]:
    counts: dict[str, int] = {}
    for e in episodes:
        for r in e["adherence"]["reasons"]:
            key = r.split("_tcpa_")[0].split("_below_")[0]
            key = "min_separation" if key.startswith("min_separation") else key
            counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def _step_audit(env, actions, adherence) -> list[dict]:
    """C5: per-step trace so a failure can be replayed, not just scored."""
    import math as _m
    st = env.episode_states
    own, tgt = st["agent_0"], st["agent_1"]
    rows = []
    for k in range(len(own)):
        a, b = own[k], tgt[k]
        px, py = b.x - a.x, b.y - a.y
        vx = b.speed * _m.cos(b.heading) - a.speed * _m.cos(a.heading)
        vy = b.speed * _m.sin(b.heading) - a.speed * _m.sin(a.heading)
        s2 = vx * vx + vy * vy
        tcpa = 0.0 if s2 <= 1e-9 else -(px * vx + py * vy) / s2
        cpa = _m.hypot(px, py) if s2 <= 1e-9 or tcpa < 0 else _m.hypot(px + vx * tcpa, py + vy * tcpa)
        w = adherence.risk_window
        rows.append({
            "t": k,
            "own": [round(a.x, 3), round(a.y, 3), round(a.heading, 4), round(a.yaw_rate, 4)],
            "target": [round(b.x, 3), round(b.y, 3), round(b.heading, 4)],
            "distance": round(_m.hypot(px, py), 3),
            "cpa": round(cpa, 3),
            "tcpa": round(tcpa, 3),
            "action": actions[k - 1] if 0 < k <= len(actions) else None,
            "in_risk_window": bool(w and w[0] <= k <= w[1]),
        })
    return rows
