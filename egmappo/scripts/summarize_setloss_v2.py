"""Summarize completed SetLoss-v2 runs without touching training outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics


def load_runs(root: Path, seeds: list[int]) -> list[dict]:
    runs = []
    for seed in seeds:
        path = root / f"setloss_seed{seed}" / f"setloss_seed{seed}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        final = data["final_evaluation"]
        last = data["curve"][-1]
        tail = data["curve"][-5:]
        encounter = final.get("by_encounter", {})
        row = {
            "seed": seed,
            "auc": float(data["metrics"]["auc"]),
            "success_rate": float(data["metrics"]["success_rate"]),
            "collision_rate": float(data["metrics"]["collision_rate"]),
            "compliance_mean": float(data["metrics"]["compliance_mean"]),
            "final_success_rate": float(final["success_rate"]),
            "final_collision_rate": float(final["collision_rate"]),
            "final_compliance_mean": float(final["compliance_mean"]),
            "last_train_success_rate": float(last["success_rate"]),
            "last_train_collision_rate": float(last["collision_rate"]),
            "last_train_coverage": float(last["coverage"]),
            "last_train_set_abstain_rate": float(last["set_abstain_rate"]),
            "last_train_set_allowed_mass": float(last["set_allowed_mass"]),
            "last_train_beta": float(last["beta"]),
            "last_train_kappa": float(last["gradient_cap"]["kappa"]),
            "tail_success_mean": statistics.mean(float(p["success_rate"]) for p in tail),
            "tail_collision_mean": statistics.mean(float(p["collision_rate"]) for p in tail),
        }
        for kind in ("head_on", "crossing", "overtaking"):
            row[f"last_train_{kind}_set_coverage"] = float(
                last["set_coverage_by_encounter"].get(kind, float("nan"))
            )
        for kind in ("head_on", "crossing", "overtaking"):
            stats = encounter.get(kind, {})
            row[f"{kind}_success_rate"] = float(stats.get("success_rate", float("nan")))
            row[f"{kind}_collision_rate"] = float(stats.get("collision_rate", float("nan")))
            row[f"{kind}_compliance_mean"] = float(stats.get("compliance_mean", float("nan")))
            row[f"{kind}_rule_adherence_rate"] = float(stats.get("rule_adherence_rate", float("nan")))
        runs.append(row)
    return runs


def summary(rows: list[dict]) -> dict:
    numeric = [key for key, value in rows[0].items() if key != "seed" and isinstance(value, (int, float))]
    result = {"n_completed": len(rows), "seeds": [row["seed"] for row in rows], "metrics": {}}
    for key in numeric:
        values = [row[key] for row in rows]
        result["metrics"][key] = {
            "mean": statistics.mean(values),
            "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "median": statistics.median(values),
            "min": min(values),
            "max": max(values),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("results/setloss_v2"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[21, 22, 23, 24, 25])
    args = parser.parse_args()
    rows = load_runs(args.root, args.seeds)
    if not rows:
        raise SystemExit("No completed run JSON files found")
    out_root = args.root
    out_root.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with (out_root / "summary_seed21_25.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    aggregate = summary(rows)
    (out_root / "summary_seed21_25.json").write_text(
        json.dumps({"rows": rows, "aggregate": aggregate}, indent=2), encoding="utf-8"
    )
    lines = [
        "# SetLoss-v2 seed 21-25 summary",
        "",
        f"Completed runs: {aggregate['n_completed']} / {len(args.seeds)}",
        f"Seeds: {', '.join(map(str, aggregate['seeds']))}",
        "",
        "| Seed | AUC | Success | Collision | Compliance | Overtaking success | Overtaking collision | Overtaking compliance | Last set coverage H/C/O | Last beta | Last kappa |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {seed} | {auc:.4f} | {success_rate:.4f} | {collision_rate:.4f} | {compliance_mean:.4f} | {overtaking_success_rate:.4f} | {overtaking_collision_rate:.4f} | {overtaking_compliance_mean:.4f} | {last_train_head_on_set_coverage:.3f}/{last_train_crossing_set_coverage:.3f}/{last_train_overtaking_set_coverage:.3f} | {last_train_beta:.4f} | {last_train_kappa:.4f} |".format(**row)
        )
    lines += ["", "## Aggregate (mean +/- sample SD; median; range)", ""]
    for key in ("auc", "success_rate", "collision_rate", "compliance_mean", "overtaking_success_rate", "overtaking_collision_rate", "overtaking_compliance_mean", "last_train_coverage", "last_train_head_on_set_coverage", "last_train_crossing_set_coverage", "last_train_overtaking_set_coverage", "last_train_beta", "last_train_kappa"):
        stats = aggregate["metrics"][key]
        lines.append(f"- `{key}`: {stats['mean']:.4f} +/- {stats['sd']:.4f}; median {stats['median']:.4f}; range [{stats['min']:.4f}, {stats['max']:.4f}]")
    lines += ["", "Interpretation is descriptive only; no baseline or hard-suite comparison is included here.", ""]
    (out_root / "summary_seed21_25.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
