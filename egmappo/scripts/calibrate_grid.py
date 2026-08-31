"""Pre-registered finite calibration-B grid.

This file and its exact candidate set must be committed before results are
observed. No candidate, knob, or pass criterion may be added after execution.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.calibrate import calibrate_expert, calibrate_vanilla


ENTROPY_VALUES = (0.01, 0.03, 0.05)
DIFFICULTY_PROFILES = (
    {"name": "current", "goal_radius": 5.0, "max_steps": 100},
    {"name": "recovery_room", "goal_radius": 8.0, "max_steps": 150},
)
FROZEN_CANDIDATES = tuple(
    {
        "id": f"entropy_{entropy:.2f}__{profile['name']}",
        "entropy_coef": entropy,
        "goal_radius": profile["goal_radius"],
        "max_steps": profile["max_steps"],
    }
    for entropy in ENTROPY_VALUES
    for profile in DIFFICULTY_PROFILES
)

SUCCESS_MIN = 0.60
SUCCESS_MAX = 0.85
MIN_STRAIGHT_FRACTION = 0.05
MAX_SINGLE_ACTION_FRACTION = 0.85
MIN_COLREGS_HEADROOM = 0.15
ITERATIONS = 50
ROLLOUT_STEPS = 2048


def failure_modes(episodes: list[dict]) -> dict[str, int]:
    counts = {"success": 0, "collision": 0, "noncompliant_no_collision": 0, "timeout_only": 0}
    for episode in episodes:
        if episode["success"]:
            counts["success"] += 1
        elif episode["collision"]:
            counts["collision"] += 1
        elif episode["compliance"] < 1.0:
            counts["noncompliant_no_collision"] += 1
        else:
            counts["timeout_only"] += 1
    return counts


def assess_candidate(result: dict) -> dict:
    evaluation = result["evaluation"]
    action_counts = evaluation["action_counts"]
    total_actions = sum(action_counts)
    action_fractions = [count / total_actions if total_actions else 0.0 for count in action_counts]
    headroom = max(
        float(evaluation["collision_rate"]),
        1.0 - float(evaluation["compliance_mean"]),
    )
    gates = {
        "success_band": SUCCESS_MIN <= evaluation["success_rate"] <= SUCCESS_MAX,
        "straight_used": action_fractions[2] >= MIN_STRAIGHT_FRACTION,
        "no_single_action_collapse": max(action_fractions, default=1.0)
        <= MAX_SINGLE_ACTION_FRACTION,
        "colregs_headroom": headroom >= MIN_COLREGS_HEADROOM,
    }
    return {
        "passed": all(gates.values()),
        "gates": gates,
        "action_fractions": action_fractions,
        "colregs_headroom": headroom,
        "failure_modes": failure_modes(evaluation.get("episodes", [])),
    }


def selection_key(candidate: dict) -> tuple[float, float, int, str]:
    return (
        candidate["config"]["entropy_coef"],
        candidate["config"]["goal_radius"],
        candidate["config"]["max_steps"],
        candidate["config"]["id"],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/calibration_b_grid.json"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    train_seed = 11000
    eval_seeds = list(range(2000, 2010))
    report = {
        "protocol": {
            "status": "PRE_REGISTERED",
            "candidates": list(FROZEN_CANDIDATES),
            "thresholds": {
                "success": [SUCCESS_MIN, SUCCESS_MAX],
                "min_straight_fraction": MIN_STRAIGHT_FRACTION,
                "max_single_action_fraction": MAX_SINGLE_ACTION_FRACTION,
                "min_colregs_headroom": MIN_COLREGS_HEADROOM,
            },
            "train_seed": train_seed,
            "eval_seeds": eval_seeds,
            "iterations": ITERATIONS,
            "rollout_steps": ROLLOUT_STEPS,
        },
        "candidates": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for config in FROZEN_CANDIDATES:
        result = calibrate_vanilla(
            train_seed=train_seed,
            eval_seeds=eval_seeds,
            n_ships=2,
            iterations=ITERATIONS,
            rollout_steps=ROLLOUT_STEPS,
            device=args.device,
            entropy_coef=config["entropy_coef"],
            goal_radius=config["goal_radius"],
            max_steps=config["max_steps"],
        )
        entry = {"config": config, "assessment": assess_candidate(result), "result": result}
        report["candidates"].append(entry)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"config": config, "assessment": entry["assessment"]}, indent=2))

    passing = sorted(
        (candidate for candidate in report["candidates"] if candidate["assessment"]["passed"]),
        key=selection_key,
    )
    report["decision"] = "PASS" if passing else "HARD_STOP"
    report["selected"] = passing[0]["config"] if passing else None
    if passing:
        selected = passing[0]["config"]
        report["expert_recheck"] = calibrate_expert(
            eval_seeds,
            n_ships=2,
            max_steps=selected["max_steps"],
            goal_radius=selected["goal_radius"],
        )
        report["expert_recheck_config"] = {
            "goal_radius": selected["goal_radius"],
            "max_steps": selected["max_steps"],
        }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": report["decision"], "selected": report["selected"]}, indent=2))


if __name__ == "__main__":
    main()
