"""Summarize paired, evaluation-only shield ablations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
SEEDS = tuple(range(21, 31))


def _existing_mappo(seed: int) -> Path:
    root = "setloss_confirm5" if seed <= 25 else "setloss_confirm10_extra"
    return ROOT / "results" / root / "hard_eval" / f"mappo_seed{seed}.json"


def _path(output: Path, arm: str, seed: int) -> Path:
    if arm == "mappo_none":
        return _existing_mappo(seed)
    if arm == "v31_full":
        return ROOT / "results/shieldrl_v31_fixed/hard_eval" / f"shield_seed{seed}.json"
    return output / f"{arm}_seed{seed}.json"


def _load(path: Path, arm: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    record = json.loads(path.read_text(encoding="utf-8"))
    if len(record.get("episodes", [])) != 1440:
        raise ValueError(f"{path} is not a complete 1440-episode result")
    record["arm"] = arm
    return record


def _metric(record: dict, name: str, kind: str | None = None) -> float:
    if kind is None:
        summary = record["summary"]
    else:
        summary = record["by_encounter"][kind]
    if name == "p4":
        return float(summary["min_separation"]["below_4m_rate"])
    if name == "p6":
        return float(summary["min_separation"]["below_6m_rate"])
    if name == "minsep":
        return float(summary["min_separation"]["mean"])
    return float(summary[name])


def _bootstrap(values: np.ndarray, *, seed: int = 20260826, reps: int = 100_000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(reps, len(values)))
    means = values[indices].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _row(records: dict[str, dict], arm: str) -> dict:
    values = {name: float(np.mean([_metric(records[(arm, seed)], name) for seed in SEEDS])) for name in ("success_rate", "collision_rate", "p4", "p6", "minsep", "process_adherence_rate")}
    values["arm"] = arm
    return values


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results/shield_ablation_v31")
    args = parser.parse_args()
    arms = ("mappo_none", "mappo_full", "v31_none", "v31_full", "v31_give_way_only", "v31_no_hard")
    records = {
        (arm, seed): _load(_path(args.output, arm, seed), arm)
        for arm in arms
        for seed in SEEDS
    }
    metrics = ("success_rate", "collision_rate", "p4", "p6", "minsep", "process_adherence_rate")
    summaries = [_row(records, arm) for arm in arms]
    comparisons = []
    for left, right in (
        ("mappo_full", "mappo_none"),
        ("v31_full", "v31_none"),
        ("v31_full", "mappo_none"),
        ("v31_full", "mappo_full"),
        ("v31_give_way_only", "v31_full"),
        ("v31_no_hard", "v31_full"),
    ):
        result = {"left": left, "right": right, "metrics": {}}
        for metric in metrics:
            differences = np.asarray(
                [_metric(records[(left, seed)], metric) - _metric(records[(right, seed)], metric) for seed in SEEDS],
                dtype=np.float64,
            )
            lo, hi = _bootstrap(differences)
            result["metrics"][metric] = {
                "left_mean": float(np.mean([_metric(records[(left, seed)], metric) for seed in SEEDS])),
                "right_mean": float(np.mean([_metric(records[(right, seed)], metric) for seed in SEEDS])),
                "delta_mean": float(np.mean(differences)),
                "ci95": [lo, hi],
                "positive_seeds": int(np.sum(differences > 0)),
                "negative_seeds": int(np.sum(differences < 0)),
            }
        comparisons.append(result)
    report = {"seeds": list(SEEDS), "arms": summaries, "comparisons": comparisons}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = ["# v3.1 shield ablation report", "", "All rows use the same 1,440-episode hard suite per seed.", "", "| Arm | Success | Collision | P(<4m) | P(<6m) | Mean min-sep | Process adherence |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in summaries:
        lines.append("| {arm} | {success_rate:.4f} | {collision_rate:.4f} | {p4:.4f} | {p6:.4f} | {minsep:.3f} | {process_adherence_rate:.4f} |".format(**row))
    lines.extend(["", "## Paired comparisons", "", "CI is a 100,000-replicate percentile bootstrap over the ten training seeds.", ""])
    for comparison in comparisons:
        lines.append(f"### {comparison['left']} minus {comparison['right']}")
        lines.append("")
        lines.append("| Metric | Delta | 95% CI | + / - seeds |")
        lines.append("|---|---:|---:|---:|")
        for metric, value in comparison["metrics"].items():
            lines.append(f"| {metric} | {value['delta_mean']:.6f} | [{value['ci95'][0]:.6f}, {value['ci95'][1]:.6f}] | {value['positive_seeds']} / {value['negative_seeds']} |")
        lines.append("")
    (args.output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(args.output / "report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
