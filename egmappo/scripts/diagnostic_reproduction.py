"""Matched one-seed C7 diagnostic with replayable trajectories and branches.

This is an evidence-generation tool. It does not change the training method or
the frozen hard-scenario generator. Both arms are trained through the existing
runner with the same seed/configuration, then evaluated on the same hard suite.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egmappo.algo.mappo import MAPPO
from egmappo.env.hard_scenarios import generate_hard_scenario, hard_suite, realised_geometry
from egmappo.env.kinematics import STRAIGHT, VesselState, wrap_to_pi
from egmappo.env.multiship_env import MultiShipEnv
from egmappo.eval.colregs_compliance import EpisodeRecord, RuleAdherenceSpec, assess_episode
from egmappo.expert.rule_expert import RuleExpert
from egmappo.train.runner import _environment, run_experiment


ACTION_NAMES = {
    0: "HARD_PORT",
    1: "PORT",
    2: "STRAIGHT",
    3: "SOFT_STBD",
    4: "HARD_STBD",
}
PHYSICAL_ACTIONS = tuple(ACTION_NAMES)
SPEC = RuleAdherenceSpec()


def checkpoint_filename(arm: str, seed: int) -> str:
    if arm == "mappo":
        return f"mappo_seed{seed}.pt"
    if arm == "c7":
        return f"egv3_seed{seed}.pt"
    raise ValueError(f"unknown diagnostic arm: {arm}")


def serialize_state(state: VesselState) -> dict[str, float]:
    return {
        "x": float(state.x),
        "y": float(state.y),
        "heading": float(state.heading),
        "speed": float(state.speed),
        "yaw_rate": float(state.yaw_rate),
    }


def deserialize_state(data: dict[str, float]) -> VesselState:
    return VesselState(
        x=float(data["x"]),
        y=float(data["y"]),
        heading=float(data["heading"]),
        speed=float(data["speed"]),
        yaw_rate=float(data.get("yaw_rate", 0.0)),
    )


def serialize_scenario(scen: Any) -> dict[str, Any]:
    return {
        "kind": str(scen.kind),
        "vessels": [
            {
                "x": float(v.x),
                "y": float(v.y),
                "heading": float(v.heading),
                "speed": float(v.speed),
                "goal_x": float(v.goal_x),
                "goal_y": float(v.goal_y),
            }
            for v in scen.vessels
        ],
    }


def geometry_record(own: VesselState, target: VesselState) -> dict[str, float]:
    px, py = target.x - own.x, target.y - own.y
    wx = target.speed * math.cos(target.heading) - own.speed * math.cos(own.heading)
    wy = target.speed * math.sin(target.heading) - own.speed * math.sin(own.heading)
    w2 = wx * wx + wy * wy
    separation = math.hypot(px, py)
    if w2 <= 1e-9:
        return {
            "cpa": separation,
            "tcpa": math.inf,
            "separation": separation,
            "relative_speed": 0.0,
            "relative_bearing": wrap_to_pi(math.atan2(py, px) - own.heading),
        }
    tcpa = -(px * wx + py * wy) / w2
    if tcpa < 0.0:
        cpa = separation
    else:
        cpa = math.hypot(px + wx * tcpa, py + wy * tcpa)
    return {
        "cpa": float(cpa),
        "tcpa": float(tcpa),
        "separation": float(separation),
        "relative_speed": float(math.sqrt(w2)),
        "relative_bearing": float(wrap_to_pi(math.atan2(py, px) - own.heading)),
    }


def segment_min_distance(states: dict[str, list[VesselState]]) -> float:
    own, target = states["agent_0"], states["agent_1"]
    best = math.inf
    for k in range(min(len(own), len(target)) - 1):
        p0 = (own[k].x - target[k].x, own[k].y - target[k].y)
        p1 = (own[k + 1].x - target[k + 1].x, own[k + 1].y - target[k + 1].y)
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        den = dx * dx + dy * dy
        u = 0.0 if den < 1e-12 else max(0.0, min(1.0, -(p0[0] * dx + p0[1] * dy) / den))
        best = min(best, math.hypot(p0[0] + u * dx, p0[1] + u * dy))
    if len(own) == 1:
        return math.hypot(own[0].x - target[0].x, own[0].y - target[0].y)
    return float(best)


def path_efficiency(states: dict[str, list[VesselState]], goals: dict[str, tuple[float, float]]) -> float:
    own = states["agent_0"]
    path = sum(math.hypot(own[k + 1].x - own[k].x, own[k + 1].y - own[k].y)
               for k in range(len(own) - 1))
    direct = math.hypot(goals["agent_0"][0] - own[0].x, goals["agent_0"][1] - own[0].y)
    return float(direct / path) if path > 1e-9 else 0.0


def make_env(cfg: dict[str, Any]) -> MultiShipEnv:
    return _environment(cfg)


def reset_from_states(env: MultiShipEnv, scen: Any, states: dict[str, dict[str, float]]) -> None:
    env.reset(seed=0, options={"scenario": scen})
    env._states = {agent: deserialize_state(state) for agent, state in states.items()}
    env._history = [dict(env._states)]
    env._previous_goal_dist = {agent: env._goal_distance(agent) for agent in env.agents}
    env._goal_paid = set()
    env._step_count = 0


def steer_to_goal(state: VesselState, goal: tuple[float, float]) -> int:
    error = wrap_to_pi(math.atan2(goal[1] - state.y, goal[0] - state.x) - state.heading)
    return 0 if error > 0.25 else (1 if error > 0.05 else (2 if error > -0.05 else (3 if error > -0.25 else 4)))


def episode_metrics(env: MultiShipEnv, scen: Any, collided: bool, states: dict[str, list[VesselState]]) -> dict[str, Any]:
    goals = {agent: tuple(env._goals[agent]) for agent in env.possible_agents}
    record = EpisodeRecord(
        encounter=scen.kind,
        states=states,
        goals=goals,
        goal_radius=env.goal_radius,
        collided=collided,
    )
    adherence = assess_episode(record, SPEC)
    success = bool(len(env._goal_paid) == env.n_ships and not collided)
    own = states["agent_0"]
    initial_goal_distance = math.hypot(goals["agent_0"][0] - own[0].x, goals["agent_0"][1] - own[0].y)
    final_goal_distance = math.hypot(goals["agent_0"][0] - own[-1].x, goals["agent_0"][1] - own[-1].y)
    return {
        "success": success,
        "collision": bool(collided),
        "timeout": bool(env._step_count >= env.max_steps and not success and not collided),
        "min_separation": float(segment_min_distance(states)),
        "rule_adherent": bool(adherence.rule_adherent),
        "overtaking_completion": bool(adherence.passing_side_correct) if scen.kind == "overtaking" else None,
        "resumed_to_goal": bool(adherence.resumed_to_goal),
        "goal_progress": float(initial_goal_distance - final_goal_distance),
        "path_efficiency": path_efficiency(states, goals),
        "failure_reasons": list(adherence.reasons),
        "risk_window": list(adherence.risk_window) if adherence.risk_window is not None else None,
        "net_alteration_deg": float(adherence.net_alteration_deg),
        "steps": int(env._step_count),
    }


def run_policy_episode(env: MultiShipEnv, scen: Any, algo: MAPPO, expert: RuleExpert,
                       *, scenario_id: int, kind: str, difficulty: float, orient: str) -> dict[str, Any]:
    env.reset(seed=0, options={"scenario": scen})
    replay: list[dict[str, Any]] = []
    collided = False
    while env.agents:
        obs = env._observations()
        obs_matrix = np.stack([obs[agent] for agent in env.possible_agents])
        with torch.no_grad():
            logits = algo.actor(torch.as_tensor(obs_matrix, dtype=torch.float32))
            probs = torch.softmax(logits, dim=-1)
        actions = logits.argmax(dim=-1).cpu().numpy()
        expert_outputs = {agent: expert.act(obs[agent]) for agent in env.possible_agents}
        states_now = {agent: serialize_state(env._states[agent]) for agent in env.possible_agents}
        geom = geometry_record(env._states["agent_0"], env._states["agent_1"])
        replay.append({
            "timestep": int(env._step_count),
            "scenario_id": int(scenario_id),
            "encounter": kind,
            "difficulty": float(difficulty),
            "orientation": orient,
            "ship_states": states_now,
            "goals": {agent: [float(x), float(y)] for agent, (x, y) in env._goals.items()},
            **geom,
            "expert": {
                agent: {"active": bool(out.mask), "mask": int(out.mask), "action": int(out.action),
                        "action_name": ACTION_NAMES[int(out.action)]}
                for agent, out in expert_outputs.items()
            },
            "policy_logits": logits.cpu().numpy().tolist(),
            "policy_probs": probs.cpu().numpy().tolist(),
            "policy_action": [int(action) for action in actions],
            "policy_action_name": [ACTION_NAMES[int(action)] for action in actions],
        })
        _, _, _, _, infos = env.step({agent: int(action) for agent, action in zip(env.possible_agents, actions)})
        collided = collided or any(bool(info["collision"]) for info in infos.values())
    states = env.episode_states
    metrics = episode_metrics(env, scen, collided, states)
    for row in replay:
        row["episode_metrics"] = metrics
    return {
        "scenario_id": int(scenario_id),
        "encounter": kind,
        "difficulty": float(difficulty),
        "orientation": orient,
        "scenario": serialize_scenario(scen),
        "replay": replay,
        "metrics": metrics,
    }


def straight_from_state(cfg: dict[str, Any], scen: Any, states: dict[str, dict[str, float]]) -> dict[str, Any]:
    env = make_env(cfg)
    reset_from_states(env, scen, states)
    collided = False
    while env.agents:
        _, _, _, _, infos = env.step({agent: STRAIGHT for agent in env.agents})
        collided = collided or any(bool(info["collision"]) for info in infos.values())
    metrics = episode_metrics(env, scen, collided, env.episode_states)
    return {
        "success": metrics["success"],
        "collision": metrics["collision"],
        "min_separation": metrics["min_separation"],
        "timeout": metrics["timeout"],
        "safe_from_here": bool(not metrics["collision"] and metrics["min_separation"] >= SPEC.d_safe),
    }


def counterfactual_branch(cfg: dict[str, Any], scen: Any, state_row: dict[str, Any], action: int,
                          hold: int = 12) -> dict[str, Any]:
    env = make_env(cfg)
    reset_from_states(env, scen, state_row["ship_states"])
    collided = False
    initial_goal_distance = env._goal_distance("agent_0")
    step = 0
    while env.agents:
        if step < hold:
            actions = {
                "agent_0": int(action),
                "agent_1": steer_to_goal(env._states["agent_1"], env._goals["agent_1"]),
            }
        else:
            actions = {agent: steer_to_goal(env._states[agent], env._goals[agent]) for agent in env.agents}
        _, _, _, _, infos = env.step(actions)
        collided = collided or any(bool(info["collision"]) for info in infos.values())
        step += 1
    metrics = episode_metrics(env, scen, collided, env.episode_states)
    metrics["goal_progress"] = float(initial_goal_distance - env._goal_distance("agent_0"))
    return {
        "scenario_id": int(state_row["scenario_id"]),
        "source_arm": state_row["source_arm"],
        "source_timestep": int(state_row["timestep"]),
        "encounter": state_row["encounter"],
        "difficulty": float(state_row["difficulty"]),
        "orientation": state_row["orientation"],
        "action": int(action),
        "action_name": ACTION_NAMES[int(action)],
        "hold_steps": int(hold),
        "metrics": metrics,
    }


def bootstrap_interval(values: list[float], seed: int = 731) -> list[float | None]:
    if not values:
        return [None, None]
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(array, size=(2000, array.size), replace=True).mean(axis=1)
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def summarize_counterfactuals(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_action: dict[str, list[dict[str, Any]]] = {name: [] for name in ACTION_NAMES.values()}
    for record in records:
        by_action[record["action_name"]].append(record)
    summary: dict[str, Any] = {}
    for name, rows in by_action.items():
        metrics: dict[str, Any] = {}
        for key in ("success", "collision", "timeout", "rule_adherent", "overtaking_completion",
                    "resumed_to_goal", "min_separation", "goal_progress", "path_efficiency"):
            values = [float(row["metrics"][key]) for row in rows if row["metrics"].get(key) is not None]
            metrics[key] = {
                "mean": float(np.mean(values)) if values else None,
                "bootstrap_95_ci": bootstrap_interval(values),
                "n": len(values),
            }
        summary[name] = {"n": len(rows), "metrics": metrics}
    state_ids = sorted({(r["scenario_id"], r["source_arm"], r["source_timestep"]) for r in records})
    per_state: dict[tuple[int, str, int], dict[str, dict[str, Any]]] = {}
    for record in records:
        key = (record["scenario_id"], record["source_arm"], record["source_timestep"])
        per_state.setdefault(key, {})[record["action_name"]] = record["metrics"]
    pareto_counts = {name: 0 for name in ACTION_NAMES.values()}
    composite_counts = {name: 0 for name in ACTION_NAMES.values()}
    for key in state_ids:
        values = per_state[key]
        complete = [name for name in ACTION_NAMES.values() if name in values]
        for name in complete:
            candidate = values[name]
            dominated = any(
                other != name
                and values[other]["success"] >= candidate["success"]
                and values[other]["min_separation"] >= candidate["min_separation"]
                and (values[other]["success"] > candidate["success"] or
                     values[other]["min_separation"] > candidate["min_separation"])
                for other in complete
            )
            if not dominated:
                pareto_counts[name] += 1
        best = max(
            complete,
            key=lambda name: (
                values[name]["success"],
                values[name]["rule_adherent"],
                values[name]["resumed_to_goal"],
                values[name]["min_separation"],
            ),
        )
        composite_counts[best] += 1
    total_states = max(len(state_ids), 1)
    summary["pareto_rate"] = {name: count / total_states for name, count in pareto_counts.items()}
    summary["composite_best_rate"] = {name: count / total_states for name, count in composite_counts.items()}
    summary["state_count"] = len(state_ids)
    return summary


def load_actor(checkpoint: Path, cfg: dict[str, Any]) -> MAPPO:
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    env = _environment(cfg)
    algo = MAPPO(obs_dim=env.observation_space("agent_0").shape[0], n_agents=env.n_ships, device="cpu")
    algo.actor.load_state_dict(blob["actor"])
    algo.actor.eval()
    return algo


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def aggregate_episode_metrics(episodes: list[dict[str, Any]]) -> dict[str, float]:
    if not episodes:
        return {key: float("nan") for key in ("success_rate", "collision_rate", "rule_adherence_rate")}
    return {
        "success_rate": float(np.mean([row["metrics"]["success"] for row in episodes])),
        "collision_rate": float(np.mean([row["metrics"]["collision"] for row in episodes])),
        "rule_adherence_rate": float(np.mean([row["metrics"]["rule_adherent"] for row in episodes])),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=51)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--per-cell", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "results/diagnostic_reproduction")
    args = parser.parse_args()
    cfg_path = ROOT / "configs/v3_formal_enc.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    output = args.output / f"seed{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    run_dirs = {"mappo": output / "mappo", "c7": output / "c7_egv3_lo_enc"}
    for run_dir in run_dirs.values():
        run_dir.mkdir(parents=True, exist_ok=True)

    run_metadata: dict[str, Any] = {}
    for name, method, run_dir in (("mappo", "MAPPO", run_dirs["mappo"]), ("c7", "EGV3", run_dirs["c7"])):
        result = run_experiment(
            method=method,
            seed=args.seed,
            config_path=cfg_path,
            output_dir=run_dir,
            device="cpu",
            iterations_override=args.iterations,
            egv3_kappa0_override=0.025 if method == "EGV3" else None,
        )
        run_metadata[name] = {
            "method": method,
            "run_dir": run_dir.as_posix(),
            "metrics": result["metrics"],
            "initial_actor_sha256": result["initial_actor_sha256"],
            "final_actor_sha256": result["final_actor_sha256"],
            "final_checkpoint_sha256": result["final_checkpoint_sha256"],
            "config_sha256": result["config_sha256"],
            "git_commit": result["git_commit"],
            "git_dirty": result["source"]["git_dirty"],
            "train_run_seed": result["train_run_seed"],
            "eval_scenario_seeds": result["eval_scenario_seeds"],
            "expert_magnitude_mode": result["expert_magnitude_mode"],
            "egv3_kappa0": result["egv3_kappa0"],
            "iterations": args.iterations,
        }

    initial_match = run_metadata["mappo"]["initial_actor_sha256"] == run_metadata["c7"]["initial_actor_sha256"]
    same_commit = run_metadata["mappo"]["git_commit"] == run_metadata["c7"]["git_commit"]
    if not initial_match or not same_commit:
        report = {"status": "STOP_DIAGNOSTIC_IDENTITY_MISMATCH", "run_metadata": run_metadata}
        (output / "diagnostic_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 2

    suite = hard_suite(
        [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        args.per_cell,
        orientations=("axis", "random"),
    )
    scenarios = [
        (kind, difficulty, orient, scenario_id, generate_hard_scenario(kind, difficulty, scenario_id, orientation=orient))
        for kind, difficulty, orient, scenario_id in suite
    ]
    cfg_metadata = {
        "config_path": cfg_path.as_posix(),
        "config_sha256": sha256_file(cfg_path),
        "seed": args.seed,
        "iterations": args.iterations,
        "per_cell": args.per_cell,
        "scenario_count": len(scenarios),
        "hard_suite_difficulties": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        "hard_suite_orientations": ["axis", "random"],
        "hard_suite_definition": "egmappo.env.hard_scenarios.hard_suite",
        "physical_actions": ACTION_NAMES,
        "abstain_definition": "no expert supervision; evaluated separately by straight-from-state baseline",
    }
    (output / "diagnostic_config.json").write_text(json.dumps(cfg_metadata, indent=2), encoding="utf-8")

    expert = RuleExpert(n_neighbors=1, magnitude_mode="encounter")
    episodes: dict[str, list[dict[str, Any]]] = {"mappo": [], "c7": []}
    for arm, run_dir in run_dirs.items():
        checkpoint = run_dir / checkpoint_filename(arm, args.seed)
        algo = load_actor(checkpoint, cfg)
        env = make_env(cfg)
        for kind, difficulty, orient, scenario_id, scen in scenarios:
            episodes[arm].append(run_policy_episode(
                env, scen, algo, expert,
                scenario_id=scenario_id, kind=kind, difficulty=difficulty, orient=orient,
            ))
        (output / f"{arm}_replay.json").write_text(json.dumps(episodes[arm], indent=2), encoding="utf-8")

    c7_metrics = {kind: aggregate_episode_metrics([row for row in episodes["c7"] if row["encounter"] == kind])
                  for kind in ("head_on", "crossing", "overtaking")}
    mappo_metrics = {kind: aggregate_episode_metrics([row for row in episodes["mappo"] if row["encounter"] == kind])
                     for kind in ("head_on", "crossing", "overtaking")}
    deltas = {
        kind: {key: c7_metrics[kind][key] - mappo_metrics[kind][key]
               for key in c7_metrics[kind]}
        for kind in c7_metrics
    }

    trigger_rows: list[dict[str, Any]] = []
    for episode in episodes["c7"]:
        if episode["encounter"] != "overtaking":
            continue
        scen = next(item[4] for item in scenarios if item[3] == episode["scenario_id"])
        for row in episode["replay"]:
            expert_row = row["expert"]["agent_0"]
            if not expert_row["active"]:
                continue
            abstain = straight_from_state(cfg, scen, row["ship_states"])
            trigger_rows.append({
                "scenario_id": row["scenario_id"],
                "timestep": row["timestep"],
                "difficulty": row["difficulty"],
                "orientation": row["orientation"],
                "cpa": row["cpa"],
                "tcpa": row["tcpa"],
                "separation": row["separation"],
                "expert_action": expert_row["action"],
                "expert_action_name": expert_row["action_name"],
                "abstain_baseline": abstain,
                "straight_safe_from_here": abstain["safe_from_here"],
                "source_arm": "c7",
                "ship_states": row["ship_states"],
                "goals": row["goals"],
            })
    (output / "overtaking_trigger_audit.json").write_text(json.dumps(trigger_rows, indent=2), encoding="utf-8")

    head_on_positive = (
        deltas["head_on"]["success_rate"] > 0.0
        or deltas["head_on"]["collision_rate"] < 0.0
        or deltas["head_on"]["rule_adherence_rate"] > 0.0
    )
    overtaking_negative = (
        deltas["overtaking"]["success_rate"] < 0.0
        or deltas["overtaking"]["collision_rate"] > 0.0
        or deltas["overtaking"]["rule_adherence_rate"] < 0.0
    )
    unnecessary = [row for row in trigger_rows if row["straight_safe_from_here"]]
    trigger_reproduced = bool(trigger_rows) and len(unnecessary) / len(trigger_rows) > 0.0
    structure = {
        "head_on_positive_trend": bool(head_on_positive),
        "overtaking_negative_trend": bool(overtaking_negative),
        "overtaking_low_risk_unnecessary_intervention": bool(trigger_reproduced),
        "head_on": {"mappo": mappo_metrics["head_on"], "c7": c7_metrics["head_on"], "delta_c7_minus_mappo": deltas["head_on"]},
        "overtaking": {"mappo": mappo_metrics["overtaking"], "c7": c7_metrics["overtaking"], "delta_c7_minus_mappo": deltas["overtaking"]},
        "overtaking_trigger": {
            "active_states": len(trigger_rows),
            "unnecessary_states": len(unnecessary),
            "unnecessary_fraction": len(unnecessary) / len(trigger_rows) if trigger_rows else None,
        },
    }
    if not (head_on_positive and overtaking_negative and trigger_reproduced):
        report = {"status": "STOP_DIAGNOSTIC_NOT_REPRODUCED", "run_metadata": run_metadata, "structure": structure}
        (output / "diagnostic_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 3

    decision_states = []
    for arm in ("c7", "mappo"):
        for episode in episodes[arm]:
            if episode["encounter"] != "overtaking":
                continue
            for row in episode["replay"]:
                if row["expert"]["agent_0"]["active"]:
                    decision_states.append({**row, "source_arm": arm})
    if len(decision_states) < 300:
        report = {"status": "STOP_INSUFFICIENT_OVERTAKING_DECISION_STATES", "run_metadata": run_metadata,
                  "structure": structure, "decision_state_count": len(decision_states)}
        (output / "diagnostic_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 4

    decision_states = decision_states[:]
    state_index = {(item["scenario_id"], item["source_arm"], item["timestep"]): item for item in decision_states}
    cf_records: list[dict[str, Any]] = []
    for index, state_row in enumerate(decision_states):
        scen = next(item[4] for item in scenarios if item[3] == state_row["scenario_id"])
        for action in PHYSICAL_ACTIONS:
            cf_records.append(counterfactual_branch(cfg, scen, {**state_row, "source_arm": state_row["source_arm"]}, action))
        if (index + 1) % 25 == 0:
            print(f"counterfactual states {index + 1}/{len(decision_states)}", flush=True)
    (output / "overtaking_counterfactual_records.json").write_text(json.dumps(cf_records, indent=2), encoding="utf-8")
    cf_summary = summarize_counterfactuals(cf_records)
    (output / "overtaking_counterfactual_summary.json").write_text(json.dumps(cf_summary, indent=2), encoding="utf-8")
    report = {
        "status": "DIAGNOSTIC_REPRODUCED",
        "run_metadata": run_metadata,
        "structure": structure,
        "decision_state_count": len(decision_states),
        "counterfactual_record_count": len(cf_records),
        "counterfactual_summary": cf_summary,
        "artifact_files": [
            "diagnostic_config.json", "diagnostic_summary.json", "mappo_replay.json", "c7_replay.json",
            "overtaking_trigger_audit.json", "overtaking_counterfactual_records.json",
            "overtaking_counterfactual_summary.json",
        ],
    }
    (output / "diagnostic_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
