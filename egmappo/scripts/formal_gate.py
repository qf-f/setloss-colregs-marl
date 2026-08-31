"""Frozen five-seed formal comparison for EG-v2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


FORMAL_SEEDS = (21, 22, 23, 24, 25)
METHODS = ("MAPPO", "RS", "EG")
EXPECTED_EVAL_EPISODES = 60
TOLERANCES = {
    "auc": 0.02,
    "success_rate": 0.05,
    "collision_rate": 0.05,
    "compliance_mean": 0.05,
}
METRIC_DIRECTIONS = {
    "auc": 1.0,
    "success_rate": 1.0,
    "collision_rate": -1.0,
    "compliance_mean": 1.0,
}


def _by_method_seed(
    records: list[dict],
    *,
    expected_config_sha256: str,
    expected_git_commit: str,
) -> dict[str, dict[int, dict[str, float]]]:
    if len(records) != len(METHODS) * len(FORMAL_SEEDS):
        raise ValueError("formal comparison requires exactly 15 unique runs")
    grouped: dict[str, dict[int, dict[str, float]]] = {}
    for record in records:
        method = str(record["method"])
        seed = int(record["seed"])
        if seed in grouped.get(method, {}):
            raise ValueError("formal comparison requires exactly 15 unique runs")
        if record.get("config_sha256") != expected_config_sha256:
            raise ValueError("formal result config hash does not match the frozen config")
        if record.get("git_commit") != expected_git_commit:
            raise ValueError("formal result git commit does not match the frozen commit")
        if len(record.get("curve", [])) != 50:
            raise ValueError("formal result must contain exactly 50 iterations")
        eval_seeds = record.get("eval_scenario_seeds", [])
        if len(eval_seeds) != EXPECTED_EVAL_EPISODES or len(set(eval_seeds)) != EXPECTED_EVAL_EPISODES:
            raise ValueError("formal result must contain exactly 60 unique evaluation seeds")
        episodes = record.get("final_evaluation", {}).get("episodes", [])
        signatures = {
            json.dumps(item.get("scenario_signature"), sort_keys=True)
            for item in episodes
        }
        if len(episodes) != EXPECTED_EVAL_EPISODES or len(signatures) != EXPECTED_EVAL_EPISODES:
            raise ValueError("formal result must contain 60 unique evaluated scenarios")
        expected_flags = {
            "use_rs": method == "RS",
            "use_eg": method == "EG",
        }
        if record.get("flags") != expected_flags:
            raise ValueError("formal result method flags do not match the method")
        expected_kappa = 0.025 if method == "EG" else None
        if record.get("eg_gradient_cap_kappa") != expected_kappa:
            raise ValueError("formal EG result must use kappa=0.025 and controls must not use it")
        metrics = record["metrics"]
        if set(metrics) != set(TOLERANCES):
            raise ValueError("formal records must contain exactly the four frozen metrics")
        grouped.setdefault(method, {})[seed] = metrics
    if set(grouped) != set(METHODS):
        raise ValueError(f"formal comparison requires exactly methods {list(METHODS)}")
    required_seeds = set(FORMAL_SEEDS)
    if any(set(grouped[method]) != required_seeds for method in METHODS):
        raise ValueError("formal comparison requires exact seeds 21, 22, 23, 24, 25")
    return grouped


def _compare(
    candidate: dict[int, dict[str, float]],
    baseline: dict[int, dict[str, float]],
    *,
    baseline_name: str,
) -> dict[str, dict]:
    comparison = {}
    for metric, tolerance in TOLERANCES.items():
        direction = METRIC_DIRECTIONS[metric]
        deltas = [
            direction * (float(candidate[seed][metric]) - float(baseline[seed][metric]))
            for seed in FORMAL_SEEDS
        ]
        positive = sum(value > tolerance for value in deltas)
        negative = sum(value < -tolerance for value in deltas)
        average = mean(deltas)
        if positive >= 3 and average > 0.0:
            status = "FAVORS_EG"
        elif negative >= 3 and average < 0.0:
            status = f"FAVORS_{baseline_name}"
        else:
            status = "MIXED_OR_TIED"
        comparison[metric] = {
            "oriented_deltas": deltas,
            "mean_oriented_delta": average,
            "positive_count": positive,
            "negative_count": negative,
            "tie_count": len(deltas) - positive - negative,
            "tolerance": tolerance,
            "status": status,
        }
    return comparison


def decide_formal(
    records: list[dict],
    *,
    expected_config_sha256: str,
    expected_git_commit: str,
) -> dict:
    grouped = _by_method_seed(
        records,
        expected_config_sha256=expected_config_sha256,
        expected_git_commit=expected_git_commit,
    )
    eg_vs_rs = _compare(grouped["EG"], grouped["RS"], baseline_name="RS")
    eg_vs_mappo = _compare(grouped["EG"], grouped["MAPPO"], baseline_name="MAPPO")
    final_metrics = ("success_rate", "collision_rate", "compliance_mean")
    rs_favored = any(eg_vs_rs[metric]["status"] == "FAVORS_RS" for metric in final_metrics)
    if eg_vs_rs["auc"]["status"] == "FAVORS_EG" and not rs_favored:
        verdict = "EG_POLICY_INJECTION_SUPPORTED"
    elif eg_vs_rs["auc"]["status"] == "FAVORS_RS" or rs_favored:
        verdict = "EG_POLICY_INJECTION_NOT_SUPPORTED"
    else:
        verdict = "INCONCLUSIVE"
    return {
        "verdict": verdict,
        "primary_comparison": "EG_vs_RS",
        "secondary_comparison": "EG_vs_MAPPO",
        "formal_seeds": list(FORMAL_SEEDS),
        "comparisons": {
            "eg_vs_rs": eg_vs_rs,
            "eg_vs_mappo": eg_vs_mappo,
        },
        "metrics": list(TOLERANCES),
        "no_recovery_or_retuning": True,
        "provenance": {
            "config_sha256": expected_config_sha256,
            "git_commit": expected_git_commit,
            "run_count": len(records),
            "iterations_per_run": 50,
            "evaluation_episodes": EXPECTED_EVAL_EPISODES,
            "eg_kappa": 0.025,
            "rs_lambda": 0.10,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/egv2_formal/gate.json"))
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--expected-commit", required=True)
    args = parser.parse_args()
    records = [json.loads(path.read_text(encoding="utf-8")) for path in args.results]
    decision = decide_formal(
        records,
        expected_config_sha256=args.expected_config_sha256,
        expected_git_commit=args.expected_commit,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
