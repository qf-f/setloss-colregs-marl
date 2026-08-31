"""Instrument hard-suite inference at expert-gated risk moments.

This reruns frozen actors only. It records actions while the rule expert is
active, and the first right/any alteration after that gate, including the
remaining TCPA. The scenario grid matches hard_eval_confirm5.py exactly.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import math
import statistics
import sys

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from egmappo.algo.mappo import MAPPO
from egmappo.env.hard_scenarios import generate_hard_scenario, hard_suite
from egmappo.train.runner import _environment, build_rule_expert
from scripts.hard_eval import make_env, run_episode

DIFFICULTIES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
ORIENTATIONS = ("axis", "random")
KINDS = ("head_on", "crossing", "overtaking")
METHODS = ("MAPPO", "EG", "SETLOSS", "SETLOSS_V1", "SETLOSS_V2")


def load_actor(checkpoint: Path, config: dict) -> MAPPO:
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    env = _environment(config)
    algo = MAPPO(
        obs_dim=env.observation_space("agent_0").shape[0],
        n_agents=env.n_ships,
        device="cpu",
    )
    algo.actor.load_state_dict(blob["actor"])
    algo.actor.eval()
    return algo


def checkpoint_path(root: Path, method: str, seed: int) -> Path:
    if method == "SETLOSS_V2":
        stem = f"setloss_seed{seed}"
        return root / "setloss_v2" / stem / f"{stem}.pt"
    base = root / ("setloss_confirm5" if seed <= 25 else "setloss_confirm10_extra")
    stem_method = "setloss" if method.startswith("SETLOSS") else method.lower()
    stem = f"{stem_method}_seed{seed}"
    return base / stem / f"{stem}.pt"


def train_config(method: str, seed: int) -> tuple[dict, Path]:
    config_path = ROOT / ("configs/setloss_confirm5.yaml" if seed <= 25 else "configs/setloss_confirm10_extra.yaml")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if method in ("SETLOSS", "SETLOSS_V2"):
        config_path = ROOT / "configs/setloss_v2_dev.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return config, config_path


def cpa_tcpa(env, own_agent: str, other_agent: str) -> tuple[float, float]:
    return env._cpa_tcpa(own_agent, other_agent)


def summarize_episode(rows: list[dict], *, kind: str, difficulty: float, orientation: str, scenario_seed: int, env, collided: bool, success: bool, rule_adherent: bool, min_sep: float) -> dict:
    gated = [row for row in rows if row["gate_active"]]
    right = [row for row in gated if row["action"] in (3, 4)]
    left = [row for row in gated if row["action"] in (0, 1)]
    straight = [row for row in gated if row["action"] == 2]
    first_right = next((row for row in gated if row["action"] in (3, 4)), None)
    first_turn = next((row for row in gated if row["action"] != 2), None)
    return {
        "kind": kind,
        "difficulty": float(difficulty),
        "orientation": orientation,
        "scenario_seed": int(scenario_seed),
        "collision": bool(collided),
        "success": bool(success),
        "rule_adherent": bool(rule_adherent),
        "min_sep": float(min_sep),
        "gate_events": len(gated),
        "gate_agent_count": len({row["agent"] for row in gated}),
        "gate_right_rate": len(right) / len(gated) if gated else math.nan,
        "gate_left_rate": len(left) / len(gated) if gated else math.nan,
        "gate_straight_rate": len(straight) / len(gated) if gated else math.nan,
        "first_right_step": first_right["step"] if first_right else math.nan,
        "first_right_tcpa": first_right["tcpa"] if first_right else math.nan,
        "first_right_cpa": first_right["cpa"] if first_right else math.nan,
        "first_turn_step": first_turn["step"] if first_turn else math.nan,
        "first_turn_tcpa": first_turn["tcpa"] if first_turn else math.nan,
        "first_turn_cpa": first_turn["cpa"] if first_turn else math.nan,
        "failure_reasons": [],
    }


def evaluate(spec: dict, config: dict, scenarios: list[tuple[str, float, str, int, object]]) -> list[dict]:
    env = make_env(config)
    algo = load_actor(spec["checkpoint"], config)
    expert = build_rule_expert(config, n_neighbors=env.n_ships - 1)
    agent_order = list(env.possible_agents)
    output: list[dict] = []
    for index, (kind, difficulty, orientation, scenario_seed, scenario) in enumerate(scenarios, start=1):
        env.reset(seed=0, options={"scenario": scenario})
        gated_rows: list[dict] = []
        collided = False
        while env.agents:
            observations = env._observations()
            matrix = np.stack([observations[agent] for agent in agent_order])
            with torch.no_grad():
                actions = algo.actor(torch.as_tensor(matrix, dtype=torch.float32)).argmax(-1).numpy()
            for agent, action in zip(agent_order, actions):
                label = expert.act(observations[agent])
                other = next(item for item in agent_order if item != agent)
                cpa, tcpa = cpa_tcpa(env, agent, other)
                if label.mask > 0:
                    gated_rows.append({
                        "agent": agent,
                        "step": int(env._step_count),
                        "action": int(action),
                        "encounter": label.encounter.value if label.encounter else kind,
                        "cpa": float(cpa),
                        "tcpa": float(tcpa),
                        "gate_active": True,
                    })
            _, _, _, _, infos = env.step({agent: int(action) for agent, action in zip(agent_order, actions)})
            collided = collided or any(info["collision"] for info in infos.values())
        paid = len(env._goal_paid) == env.n_ships
        from egmappo.eval.colregs_compliance import EpisodeRecord, RuleAdherenceSpec, assess_episode
        rec = EpisodeRecord(encounter=kind, states=env.episode_states, goals={agent: env._goals[agent] for agent in agent_order}, goal_radius=env.goal_radius, collided=collided)
        adherence = assess_episode(rec, RuleAdherenceSpec())
        min_sep = math.inf
        a_states, b_states = env.episode_states["agent_0"], env.episode_states["agent_1"]
        for a, b in zip(a_states, b_states):
            min_sep = min(min_sep, math.hypot(a.x - b.x, a.y - b.y))
        row = summarize_episode(gated_rows, kind=kind, difficulty=difficulty, orientation=orientation, scenario_seed=scenario_seed, env=env, collided=collided, success=bool(paid and not collided), rule_adherent=adherence.rule_adherent, min_sep=min_sep)
        row["failure_reasons"] = [reason.split("_tcpa_")[0].split("_below_")[0] for reason in adherence.reasons]
        output.append(row)
        if index % 120 == 0 or index == len(scenarios):
            print(f"  {spec['method']} seed={spec['seed']} {index}/{len(scenarios)}", flush=True)
    return output


def aggregate(rows: list[dict]) -> dict:
    def f(key: str) -> list[float]:
        return [float(row[key]) for row in rows if math.isfinite(float(row[key]))]
    return {
        "episodes": len(rows),
        "gate_episode_rate": sum(row["gate_events"] > 0 for row in rows) / len(rows),
        "gate_events": sum(row["gate_events"] for row in rows),
        "gate_right_rate": statistics.fmean(f("gate_right_rate")) if f("gate_right_rate") else math.nan,
        "gate_left_rate": statistics.fmean(f("gate_left_rate")) if f("gate_left_rate") else math.nan,
        "gate_straight_rate": statistics.fmean(f("gate_straight_rate")) if f("gate_straight_rate") else math.nan,
        "first_right_step_mean": statistics.fmean(f("first_right_step")) if f("first_right_step") else math.nan,
        "first_right_tcpa_mean": statistics.fmean(f("first_right_tcpa")) if f("first_right_tcpa") else math.nan,
        "first_turn_step_mean": statistics.fmean(f("first_turn_step")) if f("first_turn_step") else math.nan,
        "first_turn_tcpa_mean": statistics.fmean(f("first_turn_tcpa")) if f("first_turn_tcpa") else math.nan,
        "collision_rate": statistics.fmean(bool(row["collision"]) for row in rows),
        "success_rate": statistics.fmean(bool(row["success"]) for row in rows),
        "min_sep_mean": statistics.fmean(float(row["min_sep"]) for row in rows),
        "failure_reasons": {
            reason: sum(reason in row["failure_reasons"] for row in rows)
            for reason in sorted({reason for row in rows for reason in row["failure_reasons"]})
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-root", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "results/gate_diagnostic_v2")
    parser.add_argument("--per-cell", type=int, default=40)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["MAPPO", "EG", "SETLOSS_V1", "SETLOSS_V2"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(21, 31)))
    args = parser.parse_args()
    grid = hard_suite(DIFFICULTIES, args.per_cell, kinds=KINDS, orientations=ORIENTATIONS)
    scenarios = [(kind, difficulty, orientation, scenario_seed, generate_hard_scenario(kind, difficulty, scenario_seed, orientation=orientation)) for kind, difficulty, orientation, scenario_seed in grid]
    args.output.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for method in args.methods:
        for seed in args.seeds:
            config, config_path = train_config(method, seed)
            checkpoint = checkpoint_path(args.checkpoint_root, method, seed).resolve()
            config_path = config_path.resolve()
            if not checkpoint.exists():
                raise FileNotFoundError(checkpoint)
            spec = {"method": method, "seed": seed, "checkpoint": checkpoint}
            output = args.output / f"{method.lower()}_seed{seed}.json"
            if output.exists():
                print(f"SKIP existing {method} seed={seed}", flush=True)
                continue
            print(f"START {method} seed={seed}", flush=True)
            rows = evaluate(spec, config, scenarios)
            payload = {"method": method, "seed": seed, "config": str(config_path.relative_to(ROOT)), "checkpoint": str(checkpoint.relative_to(ROOT)), "aggregate": aggregate(rows), "episodes": rows}
            output.write_text(json.dumps(payload, indent=2, allow_nan=True) + "\n", encoding="utf-8")
            all_rows.extend([{**row, "method": method, "seed": seed} for row in rows])
            print(f"DONE {method} seed={seed}", flush=True)
    if all_rows:
        fields = list(all_rows[0])
        with (args.output / "gate_events.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(all_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
