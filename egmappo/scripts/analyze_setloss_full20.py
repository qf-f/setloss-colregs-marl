"""Summarize the seed0-20 SETLOSS-full batch after hard-suite evaluation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics

import numpy as np
from scipy.stats import wilcoxon


ROOT = Path(__file__).resolve().parent.parent
SEEDS = tuple(range(0, 21))
METHODS = ("MAPPO", "EG", "SETLOSS")
BOOTSTRAPS = 20_000
BOOTSTRAP_SEED = 20260831

METRICS = (
    "train_auc",
    "train_success",
    "train_collision",
    "train_compliance",
    "hard_success",
    "hard_collision",
    "hard_min_sep_mean",
    "hard_below_6m",
    "hard_process_adherence",
    "hard_head_on_success",
    "hard_crossing_success",
    "hard_overtaking_success",
    "hard_head_on_collision",
    "hard_crossing_collision",
    "hard_overtaking_collision",
)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def training_path(root: Path, method: str, seed: int) -> Path:
    stem = f"{method.lower()}_seed{seed}"
    return root / stem / f"{stem}.json"


def hard_path(root: Path, method: str, seed: int) -> Path:
    return root / "hard_eval" / f"{method.lower()}_seed{seed}.json"


def collect(root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for seed in SEEDS:
        for method in METHODS:
            train_file = training_path(root, method, seed)
            hard_file = hard_path(root, method, seed)
            training = load(train_file)
            hard = load(hard_file)
            if len(training["curve"]) != 50 or len(training["final_evaluation"]["episodes"]) != 60:
                raise ValueError(f"incomplete training artifact: {train_file}")
            if len(hard["episodes"]) != 1_440:
                raise ValueError(f"incomplete hard-suite artifact: {hard_file}")
            final = training["metrics"]
            summary = hard["summary"]
            row: dict[str, object] = {
                "method": method,
                "seed": seed,
                "train_auc": float(final["auc"]),
                "train_success": float(final["success_rate"]),
                "train_collision": float(final["collision_rate"]),
                "train_compliance": float(final["compliance_mean"]),
                "hard_success": float(summary["success_rate"]),
                "hard_collision": float(summary["collision_rate"]),
                "hard_min_sep_mean": float(summary["min_separation"]["mean"]),
                "hard_below_6m": float(summary["min_separation"]["below_6m_rate"]),
                "hard_process_adherence": float(summary["process_adherence_rate"]),
                "train_json": str(train_file.relative_to(ROOT)),
                "hard_json": str(hard_file.relative_to(ROOT)),
            }
            for encounter in ("head_on", "crossing", "overtaking"):
                encounter_summary = hard["by_encounter"][encounter]
                row[f"hard_{encounter}_success"] = float(encounter_summary["success_rate"])
                row[f"hard_{encounter}_collision"] = float(encounter_summary["collision_rate"])
            rows.append(row)
    return rows


def aggregate(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        record: dict[str, object] = {"method": method, "n": len(selected)}
        for metric in METRICS:
            values = [float(row[metric]) for row in selected]
            record[f"{metric}_mean"] = statistics.fmean(values)
            record[f"{metric}_sd"] = statistics.stdev(values)
        output.append(record)
    return output


def paired(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    index = {(str(row["method"]), int(row["seed"])): row for row in rows}
    comparisons = (
        ("SETLOSS-POINT_EG", "SETLOSS", "EG"),
        ("SETLOSS-MAPPO", "SETLOSS", "MAPPO"),
        ("POINT_EG-MAPPO", "EG", "MAPPO"),
    )
    delta_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    for comparison_index, (label, candidate, baseline) in enumerate(comparisons):
        for metric_index, metric in enumerate(METRICS):
            deltas: list[float] = []
            for seed in SEEDS:
                candidate_value = float(index[(candidate, seed)][metric])
                baseline_value = float(index[(baseline, seed)][metric])
                delta = candidate_value - baseline_value
                deltas.append(delta)
                delta_rows.append(
                    {
                        "comparison": label,
                        "candidate": candidate,
                        "baseline": baseline,
                        "seed": seed,
                        "metric": metric,
                        "candidate_value": candidate_value,
                        "baseline_value": baseline_value,
                        "delta": delta,
                    }
                )
            values = np.asarray(deltas, dtype=np.float64)
            rng = np.random.default_rng(BOOTSTRAP_SEED + comparison_index * 100 + metric_index)
            sampled = values[rng.integers(0, len(values), size=(BOOTSTRAPS, len(values)))].mean(axis=1)
            low, high = np.percentile(sampled, [2.5, 97.5])
            if np.all(values == 0.0):
                statistic, p_value = 0.0, 1.0
            else:
                result = wilcoxon(values, zero_method="wilcox", alternative="two-sided", method="auto")
                statistic, p_value = float(result.statistic), float(result.pvalue)
            summary_rows.append(
                {
                    "comparison": label,
                    "candidate": candidate,
                    "baseline": baseline,
                    "metric": metric,
                    "n": len(values),
                    "mean_delta": statistics.fmean(deltas),
                    "median_delta": statistics.median(deltas),
                    "ci95_low": float(low),
                    "ci95_high": float(high),
                    "wilcoxon_statistic": statistic,
                    "wilcoxon_pvalue": p_value,
                    "positive": sum(value > 0 for value in deltas),
                    "negative": sum(value < 0 for value in deltas),
                    "zero": sum(value == 0 for value in deltas),
                }
            )
    return delta_rows, summary_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: object, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def report(
    rows: list[dict[str, object]],
    method_rows: list[dict[str, object]],
    delta_rows: list[dict[str, object]],
    paired_rows: list[dict[str, object]],
) -> str:
    lines = [
        "# SETLOSS full：seed0-20 汇总",
        "",
        "统计单位为训练 seed，共 21 个 matched seeds。每个 run 包含 50 条训练曲线、60 个连续评价 episode 和 1,440 个 hard-suite episode。",
        "所有差值均为 candidate - baseline；碰撞率为正表示候选方法碰撞更多。主比较为 SetLoss - Point-EG。",
        "bootstrap 为 20,000 次 seed 级配对 percentile bootstrap；同时报告双侧 Wilcoxon signed-rank p 值。",
        "",
        "## 方法均值",
        "",
        "| Method | AUC | Train success | Train collision | Train compliance | Hard success | Hard collision | Hard min-sep (m) | Hard adherence |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in method_rows:
        lines.append(
            f"| {row['method']} | {fmt(row['train_auc_mean'])} +/- {fmt(row['train_auc_sd'])} | "
            f"{fmt(row['train_success_mean'])} +/- {fmt(row['train_success_sd'])} | "
            f"{fmt(row['train_collision_mean'])} +/- {fmt(row['train_collision_sd'])} | "
            f"{fmt(row['train_compliance_mean'])} +/- {fmt(row['train_compliance_sd'])} | "
            f"{fmt(row['hard_success_mean'])} +/- {fmt(row['hard_success_sd'])} | "
            f"{fmt(row['hard_collision_mean'])} +/- {fmt(row['hard_collision_sd'])} | "
            f"{fmt(row['hard_min_sep_mean_mean'], 3)} +/- {fmt(row['hard_min_sep_mean_sd'], 3)} | "
            f"{fmt(row['hard_process_adherence_mean'])} +/- {fmt(row['hard_process_adherence_sd'])} |"
        )
    lines += [
        "",
        "## 配对 bootstrap 与 Wilcoxon",
        "",
        "| Comparison | Metric | Mean delta | Median | 95% CI | Wilcoxon p | +/-/0 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    headline = {
        "train_auc", "hard_success", "hard_collision", "hard_min_sep_mean",
        "hard_below_6m", "hard_process_adherence", "hard_crossing_success",
        "hard_crossing_collision", "hard_overtaking_success", "hard_overtaking_collision",
    }
    for row in paired_rows:
        if row["metric"] not in headline:
            continue
        lines.append(
            f"| {row['comparison']} | {row['metric']} | {fmt(row['mean_delta'])} | "
            f"{fmt(row['median_delta'])} | [{fmt(row['ci95_low'])}, {fmt(row['ci95_high'])}] | "
            f"{float(row['wilcoxon_pvalue']):.6f} | {row['positive']}/{row['negative']}/{row['zero']} |"
        )
    lines += [
        "",
        "## 主比较逐 seed：SetLoss - Point-EG",
        "",
        "| Seed | Delta AUC | Delta hard success | Delta collision | Delta min-sep | Delta P(<6m) | Delta crossing success | Delta overtaking success |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    selected = [row for row in delta_rows if row["comparison"] == "SETLOSS-POINT_EG"]
    by_seed_metric = {(int(row["seed"]), str(row["metric"])): row for row in selected}
    for seed in SEEDS:
        metrics = ("train_auc", "hard_success", "hard_collision", "hard_min_sep_mean", "hard_below_6m", "hard_crossing_success", "hard_overtaking_success")
        lines.append("| " + str(seed) + " | " + " | ".join(fmt(by_seed_metric[(seed, metric)]["delta"]) for metric in metrics) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, default=ROOT / "results/setloss_full20")
    parser.add_argument("--output", type=Path, default=ROOT / "results/setloss_full20/analysis")
    args = parser.parse_args()
    result_root = args.result_root.resolve()
    output = args.output.resolve()
    rows = collect(result_root)
    method_rows = aggregate(rows)
    delta_rows, paired_rows = paired(rows)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "seed_metrics.csv", rows)
    write_csv(output / "paired_deltas.csv", delta_rows)
    write_csv(output / "paired_statistics.csv", paired_rows)
    payload = {
        "protocol": {
            "seeds": list(SEEDS),
            "methods": list(METHODS),
            "bootstrap_resamples": BOOTSTRAPS,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "primary_comparison": "SETLOSS-POINT_EG",
        },
        "method_aggregate": method_rows,
        "seed_metrics": rows,
        "paired_deltas": delta_rows,
        "paired_statistics": paired_rows,
    }
    (output / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (output / "REPORT.md").write_text(report(rows, method_rows, delta_rows, paired_rows), encoding="utf-8")
    print(f"wrote {len(rows)} method-seed rows and {len(paired_rows)} paired statistics rows to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
