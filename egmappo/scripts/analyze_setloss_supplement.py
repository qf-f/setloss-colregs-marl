"""Summarize the SETLOSS JMSE seed-extension and risk-penalty experiments."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import statistics

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "results" / "setloss_supplement_analysis"
SEEDS10 = tuple(range(21, 31))
SEEDS5 = tuple(range(21, 26))
METHODS = ("MAPPO", "EG", "SETLOSS")
BOOTSTRAPS = 20_000
BOOTSTRAP_SEED = 20260825

METRIC_LABELS = {
    "auc": "continuous AUC",
    "continuous_success": "continuous success",
    "hard_success": "hard success",
    "head_on_success": "head-on hard success",
    "hard_collision": "hard collision",
    "mean_min_sep": "mean minimum separation (m)",
    "below_6m": "P(min-sep < 6m)",
    "process_adherence": "hard process adherence",
}


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def training_path(method: str, seed: int) -> Path:
    root = "setloss_confirm5" if seed <= 25 else "setloss_confirm10_extra"
    stem = f"{method.lower()}_seed{seed}"
    return ROOT / "results" / root / stem / f"{stem}.json"


def hard_path(method: str, seed: int) -> Path:
    root = "setloss_confirm5" if seed <= 25 else "setloss_confirm10_extra"
    return ROOT / "results" / root / "hard_eval" / f"{method.lower()}_seed{seed}.json"


def metrics_from_records(training: dict, hard: dict) -> dict[str, float]:
    episodes = hard["episodes"]
    if len(episodes) != 1_440:
        raise ValueError(f"expected 1440 hard episodes, got {len(episodes)}")
    summary = hard["summary"]
    return {
        "auc": float(training["metrics"]["auc"]),
        "continuous_success": float(training["metrics"]["success_rate"]),
        "hard_success": float(summary["success_rate"]),
        "head_on_success": float(hard["by_encounter"]["head_on"]["success_rate"]),
        "hard_collision": float(summary["collision_rate"]),
        "mean_min_sep": float(summary["min_separation"]["mean"]),
        "below_6m": float(summary["min_separation"]["below_6m_rate"]),
        "process_adherence": float(summary["process_adherence_rate"]),
    }


def bootstrap_mean_ci(values: list[float]) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, len(array), size=(BOOTSTRAPS, len(array)))
    means = array[indices].mean(axis=1)
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def comparison(rows: list[dict], candidate: str, baseline: str) -> list[dict]:
    indexed = {(row["method"], row["seed"]): row for row in rows}
    output: list[dict] = []
    for metric in METRIC_LABELS:
        deltas = [
            indexed[(candidate, seed)][metric] - indexed[(baseline, seed)][metric]
            for seed in SEEDS10
        ]
        output.append(
            {
                "comparison": f"{candidate}-{baseline}",
                "metric": metric,
                "mean_delta": statistics.fmean(deltas),
                "ci95_low": bootstrap_mean_ci(deltas)[0],
                "ci95_high": bootstrap_mean_ci(deltas)[1],
                "positive": sum(value > 0 for value in deltas),
                "negative": sum(value < 0 for value in deltas),
                "zero": sum(value == 0 for value in deltas),
                "seed21_delta": deltas[0],
                "leave_seed21_out_mean": statistics.fmean(deltas[1:]),
                "per_seed_deltas": dict(zip(SEEDS10, deltas)),
            }
        )
    return output


def risk_metrics(label: str, seed: int) -> dict[str, float]:
    if label == "lambda_0p00":
        training = load_json(training_path("SETLOSS", seed))
        hard = load_json(hard_path("SETLOSS", seed))
    else:
        stem = f"setloss_seed{seed}"
        root = ROOT / "results" / "setloss_riskpen" / label
        training = load_json(root / stem / f"{stem}.json")
        hard = load_json(root / "hard_eval" / f"{stem}.json")
    values = metrics_from_records(training, hard)
    return values


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows: list[dict], group: str, values: tuple[str, ...]) -> list[dict]:
    result = []
    for name in sorted({row[group] for row in rows}):
        selected = [row for row in rows if row[group] == name]
        record = {group: name, "n": len(selected)}
        for metric in values:
            data = [float(row[metric]) for row in selected]
            record[f"{metric}_mean"] = statistics.fmean(data)
            record[f"{metric}_sd"] = statistics.stdev(data)
        result.append(record)
    return result


def risk_comparisons(rows: list[dict]) -> list[dict]:
    indexed = {(row["lambda"], row["seed"]): row for row in rows}
    output = []
    for label in ("lambda_0p50", "lambda_1p00"):
        for metric in METRIC_LABELS:
            deltas = [
                indexed[(label, seed)][metric]
                - indexed[("lambda_0p00", seed)][metric]
                for seed in SEEDS5
            ]
            low, high = bootstrap_mean_ci(deltas)
            output.append(
                {
                    "comparison": f"{label}-lambda_0p00",
                    "metric": metric,
                    "mean_delta": statistics.fmean(deltas),
                    "ci95_low": low,
                    "ci95_high": high,
                    "positive": sum(value > 0 for value in deltas),
                    "negative": sum(value < 0 for value in deltas),
                    "zero": sum(value == 0 for value in deltas),
                    "per_seed_deltas": dict(zip(SEEDS5, deltas)),
                }
            )
    return output


def ablation_metrics(method: str, seed: int) -> dict[str, float]:
    if method == "POINT_EG_ABSTAIN":
        stem = f"eg_seed{seed}"
        result_name = (
            "setloss_point_eg_abstain5"
            if seed <= 25
            else "setloss_point_eg_abstain10_extra"
        )
        root = ROOT / "results" / result_name
        training = load_json(root / stem / f"{stem}.json")
        hard = load_json(root / "hard_eval" / f"{stem}.json")
    else:
        training = load_json(training_path(method, seed))
        hard = load_json(hard_path(method, seed))
    values = metrics_from_records(training, hard)
    for encounter in ("head_on", "crossing", "overtaking"):
        summary = hard["by_encounter"][encounter]
        values[f"{encounter}_success"] = float(summary["success_rate"])
        values[f"{encounter}_collision"] = float(summary["collision_rate"])
        values[f"{encounter}_min_sep"] = float(summary["min_separation"]["mean"])
    return values


def paired_rows(
    rows: list[dict], group: str, candidate: str, baseline: str,
    metrics: tuple[str, ...], seeds: tuple[int, ...]
) -> list[dict]:
    indexed = {(row[group], row["seed"]): row for row in rows}
    output = []
    for metric in metrics:
        deltas = [
            indexed[(candidate, seed)][metric] - indexed[(baseline, seed)][metric]
            for seed in seeds
        ]
        low, high = bootstrap_mean_ci(deltas)
        output.append(
            {
                "comparison": f"{candidate}-{baseline}",
                "metric": metric,
                "mean_delta": statistics.fmean(deltas),
                "ci95_low": low,
                "ci95_high": high,
                "positive": sum(value > 0 for value in deltas),
                "negative": sum(value < 0 for value in deltas),
                "zero": sum(value == 0 for value in deltas),
                "per_seed_deltas": dict(zip(seeds, deltas)),
            }
        )
    return output


def plot_frontier(aggregate_rows: list[dict], mappo: dict) -> None:
    labels = {
        "lambda_0p00": "SetLoss lambda=0",
        "lambda_0p50": "SetLoss lambda=0.5",
        "lambda_1p00": "SetLoss lambda=1.0",
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), constrained_layout=True)
    axes[0].scatter(mappo["hard_collision_mean"], mappo["hard_success_mean"], s=65, marker="s", color="black")
    axes[0].annotate("MAPPO", (mappo["hard_collision_mean"], mappo["hard_success_mean"]), xytext=(5, 5), textcoords="offset points", fontsize=8)
    axes[1].scatter(mappo["hard_collision_mean"], mappo["auc_mean"], s=65, marker="s", color="black")
    axes[1].annotate("MAPPO", (mappo["hard_collision_mean"], mappo["auc_mean"]), xytext=(5, 5), textcoords="offset points", fontsize=8)
    for row in aggregate_rows:
        label = labels[row["lambda"]]
        x = row["hard_collision_mean"]
        axes[0].scatter(x, row["hard_success_mean"], s=65)
        axes[0].annotate(label, (x, row["hard_success_mean"]), xytext=(5, 5), textcoords="offset points", fontsize=8)
        axes[1].scatter(x, row["auc_mean"], s=65)
        axes[1].annotate(label, (x, row["auc_mean"]), xytext=(5, 5), textcoords="offset points", fontsize=8)
    axes[0].set(xlabel="Hard-suite collision rate", ylabel="Hard-suite success rate")
    axes[1].set(xlabel="Hard-suite collision rate", ylabel="Continuous-evaluation AUC")
    for axis in axes:
        axis.grid(alpha=0.25)
    fig.savefig(OUTPUT / "risk_frontier.png", dpi=220)
    fig.savefig(OUTPUT / "risk_frontier.pdf")
    plt.close(fig)


def fmt(value: float) -> str:
    return f"{value:.4f}"


def markdown_report(
    method_aggregate: list[dict], comparisons: list[dict], risk_aggregate: list[dict],
    risk_delta: list[dict], mappo5: dict, ablation_aggregate: list[dict],
    ablation_delta: list[dict], ablation_labels: dict[str, str]
) -> str:
    lines = [
        "# SETLOSS JMSE Supplementary Experiment Report",
        "",
        f"Bootstrap unit: training seed; paired resamples: {BOOTSTRAPS}; seeds: 21-30 (experiment A) and 21-25 (experiment B).",
        "",
        "## Experiment A: 10-seed aggregate",
        "",
        "| Method | AUC | Continuous success | Hard success | Hard collision | Mean min-sep (m) | P(<6m) | Head-on success |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in method_aggregate:
        lines.append(
            f"| {row['method']} | {fmt(row['auc_mean'])} +/- {fmt(row['auc_sd'])} | "
            f"{fmt(row['continuous_success_mean'])} +/- {fmt(row['continuous_success_sd'])} | "
            f"{fmt(row['hard_success_mean'])} +/- {fmt(row['hard_success_sd'])} | "
            f"{fmt(row['hard_collision_mean'])} +/- {fmt(row['hard_collision_sd'])} | "
            f"{fmt(row['mean_min_sep_mean'])} +/- {fmt(row['mean_min_sep_sd'])} | "
            f"{fmt(row['below_6m_mean'])} +/- {fmt(row['below_6m_sd'])} | "
            f"{fmt(row['head_on_success_mean'])} +/- {fmt(row['head_on_success_sd'])} |"
        )
    lines += ["", "## Experiment A: paired differences", "", "All deltas are candidate minus baseline.", "", "| Comparison | Metric | Mean delta | 95% CI | +/-/0 seeds | Leave seed21 out |", "|---|---|---:|---:|---:|---:|"]
    for row in comparisons:
        lines.append(
            f"| {row['comparison']} | {METRIC_LABELS[row['metric']]} | {fmt(row['mean_delta'])} | "
            f"[{fmt(row['ci95_low'])}, {fmt(row['ci95_high'])}] | "
            f"{row['positive']}/{row['negative']}/{row['zero']} | {fmt(row['leave_seed21_out_mean'])} |"
        )
    lines += ["", "## Experiment B: risk-penalty frontier", "", "| Method | AUC | Hard success | Hard collision | Mean min-sep (m) | P(<6m) | Head-on success |", "|---|---:|---:|---:|---:|---:|---:|"]
    lines.append(
        f"| MAPPO | {fmt(mappo5['auc_mean'])} | {fmt(mappo5['hard_success_mean'])} | "
        f"{fmt(mappo5['hard_collision_mean'])} | {fmt(mappo5['mean_min_sep_mean'])} | "
        f"{fmt(mappo5['below_6m_mean'])} | {fmt(mappo5['head_on_success_mean'])} |"
    )
    for row in risk_aggregate:
        lines.append(
            f"| SetLoss lambda={row['lambda'].replace('lambda_', '').replace('p', '.')} | {fmt(row['auc_mean'])} | "
            f"{fmt(row['hard_success_mean'])} | {fmt(row['hard_collision_mean'])} | "
            f"{fmt(row['mean_min_sep_mean'])} | {fmt(row['below_6m_mean'])} | {fmt(row['head_on_success_mean'])} |"
        )
    lines += ["", "## Experiment B: paired differences from lambda=0", "", "| Comparison | Metric | Mean delta | 95% CI | +/-/0 seeds |", "|---|---|---:|---:|---:|"]
    for row in risk_delta:
        lines.append(
            f"| {row['comparison']} | {METRIC_LABELS[row['metric']]} | {fmt(row['mean_delta'])} | "
            f"[{fmt(row['ci95_low'])}, {fmt(row['ci95_high'])}] | "
            f"{row['positive']}/{row['negative']}/{row['zero']} |"
        )
    lines += [
        "", "## Experiment C: point-vs-set / overtaking-abstention ablation", "",
        "| Arm | AUC | Hard success | Hard collision | Mean min-sep (m) | Head-on success | Crossing success | Overtaking success |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ablation_aggregate:
        lines.append(
            f"| {ablation_labels[row['arm']]} | {fmt(row['auc_mean'])} | {fmt(row['hard_success_mean'])} | "
            f"{fmt(row['hard_collision_mean'])} | {fmt(row['mean_min_sep_mean'])} | "
            f"{fmt(row['head_on_success_mean'])} | {fmt(row['crossing_success_mean'])} | "
            f"{fmt(row['overtaking_success_mean'])} |"
        )
    lines += [
        "", "Paired decomposition: abstain minus Point-EG isolates overtaking abstention; SetLoss minus abstain isolates set supervision under matched abstention.", "",
        "| Comparison | Metric | Mean delta | 95% CI | +/-/0 seeds |",
        "|---|---|---:|---:|---:|",
    ]
    for row in ablation_delta:
        lines.append(
            f"| {row['comparison']} | {row['metric']} | {fmt(row['mean_delta'])} | "
            f"[{fmt(row['ci95_low'])}, {fmt(row['ci95_high'])}] | "
            f"{row['positive']}/{row['negative']}/{row['zero']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in SEEDS10:
        for method in METHODS:
            values = metrics_from_records(
                load_json(training_path(method, seed)), load_json(hard_path(method, seed))
            )
            rows.append({"method": method, "seed": seed, **values})
    metrics = tuple(METRIC_LABELS)
    method_aggregate = aggregate(rows, "method", metrics)
    comparisons = comparison(rows, "SETLOSS", "MAPPO") + comparison(rows, "SETLOSS", "EG")

    risk_rows = []
    for label in ("lambda_0p00", "lambda_0p50", "lambda_1p00"):
        for seed in SEEDS5:
            risk_rows.append({"lambda": label, "seed": seed, **risk_metrics(label, seed)})
    risk_aggregate = aggregate(risk_rows, "lambda", metrics)
    risk_delta = risk_comparisons(risk_rows)

    mappo5_rows = [row for row in rows if row["method"] == "MAPPO" and row["seed"] in SEEDS5]
    mappo5 = aggregate(mappo5_rows, "method", metrics)[0]

    ablation_labels = {
        "EG": "Point-EG",
        "POINT_EG_ABSTAIN": "Point-EG + overtaking abstention",
        "SETLOSS": "SetLoss + overtaking abstention",
    }
    ablation_metrics_list = metrics + (
        "head_on_collision", "head_on_min_sep",
        "crossing_success", "crossing_collision", "crossing_min_sep",
        "overtaking_success", "overtaking_collision", "overtaking_min_sep",
    )
    ablation_rows = []
    for arm in ablation_labels:
        for seed in SEEDS10:
            ablation_rows.append({"arm": arm, "seed": seed, **ablation_metrics(arm, seed)})
    ablation_aggregate = aggregate(ablation_rows, "arm", ablation_metrics_list)
    ablation_delta = (
        paired_rows(ablation_rows, "arm", "POINT_EG_ABSTAIN", "EG", ablation_metrics_list, SEEDS10)
        + paired_rows(ablation_rows, "arm", "SETLOSS", "POINT_EG_ABSTAIN", ablation_metrics_list, SEEDS10)
        + paired_rows(ablation_rows, "arm", "SETLOSS", "EG", ablation_metrics_list, SEEDS10)
    )
    ablation_subgroups = []
    for subgroup, subgroup_seeds in (
        ("seeds_21_25", SEEDS5),
        ("seeds_26_30", tuple(range(26, 31))),
        ("seeds_21_30", SEEDS10),
    ):
        for candidate, baseline in (
            ("POINT_EG_ABSTAIN", "EG"),
            ("SETLOSS", "POINT_EG_ABSTAIN"),
        ):
            for row in paired_rows(
                ablation_rows, "arm", candidate, baseline,
                ablation_metrics_list, subgroup_seeds
            ):
                ablation_subgroups.append({"subgroup": subgroup, **row})

    write_csv(OUTPUT / "experiment_a_per_seed.csv", rows, ["method", "seed", *metrics])
    write_csv(
        OUTPUT / "experiment_a_bootstrap.csv",
        comparisons,
        ["comparison", "metric", "mean_delta", "ci95_low", "ci95_high", "positive", "negative", "zero", "seed21_delta", "leave_seed21_out_mean"],
    )
    write_csv(OUTPUT / "experiment_b_per_seed.csv", risk_rows, ["lambda", "seed", *metrics])
    write_csv(
        OUTPUT / "experiment_b_bootstrap.csv",
        risk_delta,
        ["comparison", "metric", "mean_delta", "ci95_low", "ci95_high", "positive", "negative", "zero"],
    )
    write_csv(OUTPUT / "experiment_c_per_seed.csv", ablation_rows, ["arm", "seed", *ablation_metrics_list])
    write_csv(
        OUTPUT / "experiment_c_bootstrap.csv",
        ablation_delta,
        ["comparison", "metric", "mean_delta", "ci95_low", "ci95_high", "positive", "negative", "zero"],
    )
    write_csv(
        OUTPUT / "experiment_c_subgroup_bootstrap.csv",
        ablation_subgroups,
        ["subgroup", "comparison", "metric", "mean_delta", "ci95_low", "ci95_high", "positive", "negative", "zero"],
    )
    payload = {
        "protocol": {"bootstrap_resamples": BOOTSTRAPS, "bootstrap_seed": BOOTSTRAP_SEED},
        "experiment_a": {"per_seed": rows, "aggregate": method_aggregate, "paired": comparisons},
        "experiment_b": {"per_seed": risk_rows, "aggregate": risk_aggregate, "paired_vs_lambda0": risk_delta},
        "experiment_c": {
            "per_seed": ablation_rows,
            "aggregate": ablation_aggregate,
            "paired": ablation_delta,
            "subgroup_sensitivity": ablation_subgroups,
        },
    }
    (OUTPUT / "supplement_summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "REPORT.md").write_text(
        markdown_report(
            method_aggregate, comparisons, risk_aggregate, risk_delta, mappo5,
            ablation_aggregate, ablation_delta, ablation_labels
        ), encoding="utf-8"
    )
    plot_frontier(risk_aggregate, mappo5)
    print(f"wrote supplementary analysis to {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
