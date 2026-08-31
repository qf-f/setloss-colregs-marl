"""Sensitivity analysis after removing the best and worst paired seed."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import statistics

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
ANALYSIS = ROOT / "results" / "setloss_supplement_analysis"
INPUT = ANALYSIS / "experiment_a_per_seed.csv"
BOOTSTRAPS = 20_000
RNG_SEED = 20260825
METRICS = (
    "auc",
    "continuous_success",
    "hard_success",
    "head_on_success",
    "hard_collision",
    "mean_min_sep",
    "below_6m",
    "process_adherence",
)


def load_rows() -> list[dict]:
    with INPUT.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["seed"] = int(row["seed"])
        for metric in METRICS:
            row[metric] = float(row[metric])
    return rows


def bootstrap_ci(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(RNG_SEED)
    indices = rng.integers(0, len(array), size=(BOOTSTRAPS, len(array)))
    means = array[indices].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def indexed(rows: list[dict]) -> dict[tuple[str, int], dict]:
    return {(row["method"], row["seed"]): row for row in rows}


def deltas(data: dict[tuple[str, int], dict], metric: str, seeds: list[int]) -> list[float]:
    return [data[("SETLOSS", seed)][metric] - data[("MAPPO", seed)][metric] for seed in seeds]


def paired_summary(data: dict, metric: str, seeds: list[int]) -> dict:
    values = deltas(data, metric, seeds)
    low, high = bootstrap_ci(values)
    return {
        "metric": metric,
        "n": len(seeds),
        "retained_seeds": " ".join(map(str, seeds)),
        "mean_delta": statistics.fmean(values),
        "ci95_low": low,
        "ci95_high": high,
        "positive": sum(value > 0 for value in values),
        "negative": sum(value < 0 for value in values),
        "zero": sum(value == 0 for value in values),
    }


def method_summary(data: dict, method: str, seeds: list[int]) -> dict:
    result = {"method": method, "n": len(seeds)}
    for metric in METRICS:
        values = [data[(method, seed)][metric] for seed in seeds]
        result[f"{metric}_mean"] = statistics.fmean(values)
        result[f"{metric}_sd"] = statistics.stdev(values)
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: float) -> str:
    return f"{value:.4f}"


def main() -> int:
    rows = load_rows()
    data = indexed(rows)
    seeds = list(range(21, 31))

    # Common exclusions use one primary endpoint to choose the same two seeds
    # for every downstream metric. Ties are resolved by the lower seed number.
    selectors = {
        "hard_success": "paired hard-success delta",
        "auc": "paired AUC delta",
        "hard_collision": "paired collision delta",
        "mean_min_sep": "paired mean-min-separation delta",
    }
    common_cases = []
    common_paired = []
    common_methods = []
    for selector, description in selectors.items():
        ranked = sorted(
            ((data[("SETLOSS", seed)][selector] - data[("MAPPO", seed)][selector], seed) for seed in seeds),
            key=lambda item: (item[0], item[1]),
        )
        low_seed = ranked[0][1]
        high_seed = ranked[-1][1]
        retained = [seed for seed in seeds if seed not in {low_seed, high_seed}]
        case = f"trim_by_{selector}"
        common_cases.append(
            {
                "case": case,
                "selector": description,
                "removed_low_seed": low_seed,
                "removed_low_delta": ranked[0][0],
                "removed_high_seed": high_seed,
                "removed_high_delta": ranked[-1][0],
                "retained_seeds": " ".join(map(str, retained)),
            }
        )
        for metric in METRICS:
            common_paired.append({"case": case, **paired_summary(data, metric, retained)})
        for method in ("MAPPO", "EG", "SETLOSS"):
            common_methods.append({"case": case, **method_summary(data, method, retained)})

    # Metric-wise trimming always removes the numerical minimum and maximum of
    # the metric being reported. The removed seed pair may differ by metric.
    metricwise = []
    for metric in METRICS:
        ranked = sorted(
            ((data[("SETLOSS", seed)][metric] - data[("MAPPO", seed)][metric], seed) for seed in seeds),
            key=lambda item: (item[0], item[1]),
        )
        removed = {ranked[0][1], ranked[-1][1]}
        retained = [seed for seed in seeds if seed not in removed]
        metricwise.append(
            {
                **paired_summary(data, metric, retained),
                "removed_low_seed": ranked[0][1],
                "removed_low_delta": ranked[0][0],
                "removed_high_seed": ranked[-1][1],
                "removed_high_delta": ranked[-1][0],
            }
        )

    write_csv(ANALYSIS / "experiment_a_trimmed_cases.csv", common_cases)
    write_csv(ANALYSIS / "experiment_a_trimmed_common_paired.csv", common_paired)
    write_csv(ANALYSIS / "experiment_a_trimmed_common_methods.csv", common_methods)
    write_csv(ANALYSIS / "experiment_a_trimmed_metricwise.csv", metricwise)
    payload = {
        "protocol": {
            "bootstrap_resamples": BOOTSTRAPS,
            "bootstrap_seed": RNG_SEED,
            "note": "All rankings use SETLOSS minus MAPPO paired seed deltas.",
        },
        "common_exclusion_cases": common_cases,
        "common_exclusion_method_aggregates": common_methods,
        "common_exclusion_paired_results": common_paired,
        "metricwise_trimmed_results": metricwise,
    }
    (ANALYSIS / "trimmed_seed_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    primary = "trim_by_hard_success"
    primary_methods = [row for row in common_methods if row["case"] == primary]
    primary_paired = [row for row in common_paired if row["case"] == primary]
    primary_case = next(row for row in common_cases if row["case"] == primary)
    lines = [
        "# SETLOSS Best/Worst Seed Trimmed Sensitivity",
        "",
        "All rankings and deltas are paired SetLoss minus MAPPO values. Bootstrap resampling unit is the retained training seed.",
        "",
        "## Primary common-seed analysis",
        "",
        f"Ranking endpoint: hard-suite success delta. Removed seed {primary_case['removed_high_seed']} (largest delta {fmt(primary_case['removed_high_delta'])}) and seed {primary_case['removed_low_seed']} (smallest delta {fmt(primary_case['removed_low_delta'])}).",
        "",
        "| Method | AUC | Continuous success | Hard success | Collision | Min-sep (m) | P(<6m) | Head-on success |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in primary_methods:
        lines.append(
            f"| {row['method']} | {fmt(row['auc_mean'])} | {fmt(row['continuous_success_mean'])} | "
            f"{fmt(row['hard_success_mean'])} | {fmt(row['hard_collision_mean'])} | "
            f"{fmt(row['mean_min_sep_mean'])} | {fmt(row['below_6m_mean'])} | "
            f"{fmt(row['head_on_success_mean'])} |"
        )
    lines += [
        "", "| Metric | Mean delta | 95% CI | +/-/0 seeds |",
        "|---|---:|---:|---:|",
    ]
    for row in primary_paired:
        lines.append(
            f"| {row['metric']} | {fmt(row['mean_delta'])} | "
            f"[{fmt(row['ci95_low'])}, {fmt(row['ci95_high'])}] | "
            f"{row['positive']}/{row['negative']}/{row['zero']} |"
        )
    lines += [
        "", "## Metric-wise symmetric trimming", "",
        "Each row removes the numerical minimum and maximum paired delta for that same metric.", "",
        "| Metric | Removed seeds (low/high) | Trimmed delta | 95% CI | +/-/0 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in metricwise:
        lines.append(
            f"| {row['metric']} | {row['removed_low_seed']}/{row['removed_high_seed']} | "
            f"{fmt(row['mean_delta'])} | [{fmt(row['ci95_low'])}, {fmt(row['ci95_high'])}] | "
            f"{row['positive']}/{row['negative']}/{row['zero']} |"
        )
    lines += [
        "", "## Alternative common-seed rankings", "",
        "| Ranking endpoint | Removed low/high seeds | Retained seeds |",
        "|---|---:|---|",
    ]
    for row in common_cases:
        lines.append(
            f"| {row['selector']} | {row['removed_low_seed']}/{row['removed_high_seed']} | {row['retained_seeds']} |"
        )
    (ANALYSIS / "TRIMMED_SEED_ANALYSIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote trimmed-seed analysis to {ANALYSIS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
