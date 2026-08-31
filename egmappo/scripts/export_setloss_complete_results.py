"""Export complete seed-level SETLOSS supplementary results."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "setloss_supplement_analysis"
BOOTSTRAPS = 20_000
RNG_SEED = 20260825
ENCOUNTERS = ("head_on", "crossing", "overtaking")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def standard_paths(method: str, seed: int) -> tuple[Path, Path]:
    root_name = "setloss_confirm5" if seed <= 25 else "setloss_confirm10_extra"
    root = ROOT / "results" / root_name
    stem = f"{method.lower()}_seed{seed}"
    return root / stem / f"{stem}.json", root / "hard_eval" / f"{stem}.json"


def abstain_paths(seed: int) -> tuple[Path, Path]:
    root_name = (
        "setloss_point_eg_abstain5"
        if seed <= 25
        else "setloss_point_eg_abstain10_extra"
    )
    root = ROOT / "results" / root_name
    stem = f"eg_seed{seed}"
    return root / stem / f"{stem}.json", root / "hard_eval" / f"{stem}.json"


def risk_paths(label: str, seed: int) -> tuple[Path, Path]:
    if label == "SETLOSS_L0":
        return standard_paths("SETLOSS", seed)
    directory = {"SETLOSS_L05": "lambda_0p50", "SETLOSS_L10": "lambda_1p00"}[label]
    root = ROOT / "results" / "setloss_riskpen" / directory
    stem = f"setloss_seed{seed}"
    return root / stem / f"{stem}.json", root / "hard_eval" / f"{stem}.json"


def flatten_summary(prefix: str, summary: dict, row: dict) -> None:
    row[f"{prefix}_success"] = float(summary["success_rate"])
    row[f"{prefix}_collision"] = float(summary["collision_rate"])
    if "process_adherence_rate" in summary:
        row[f"{prefix}_process_adherence"] = float(summary["process_adherence_rate"])
    if "compliant_success_rate" in summary:
        row[f"{prefix}_compliant_success"] = float(summary["compliant_success_rate"])
    separation = summary.get("min_separation")
    if separation:
        for source, target in (
            ("mean", "min_sep_mean"),
            ("median", "min_sep_median"),
            ("p10", "min_sep_p10"),
            ("minimum", "min_sep_minimum"),
            ("below_4m_rate", "below_4m"),
            ("below_6m_rate", "below_6m"),
        ):
            row[f"{prefix}_{target}"] = float(separation[source])
    if "steps_mean" in summary:
        row[f"{prefix}_steps_mean"] = float(summary["steps_mean"])
    for index, value in enumerate(summary.get("action_counts", [])):
        row[f"{prefix}_action{index}_count"] = int(value)
    for index, value in enumerate(summary.get("action_fractions", [])):
        row[f"{prefix}_action{index}_fraction"] = float(value)


def seed_record(experiment: str, variant: str, seed: int, train_path: Path, hard_path: Path) -> dict:
    training = load(train_path)
    hard = load(hard_path)
    if len(training["curve"]) != 50 or len(training["final_evaluation"]["episodes"]) != 60:
        raise ValueError(f"incomplete training artifact: {train_path}")
    if len(hard["episodes"]) != 1_440:
        raise ValueError(f"incomplete hard evaluation: {hard_path}")
    final = training["final_evaluation"]
    row = {
        "experiment": experiment,
        "variant": variant,
        "seed": seed,
        "train_auc": float(training["metrics"]["auc"]),
        "train_final_success": float(final["success_rate"]),
        "train_final_collision": float(final["collision_rate"]),
        "train_final_compliance": float(final["compliance_mean"]),
        "train_final_rule_adherence": float(final["rule_adherence_rate"]),
        "train_final_compliant_success": float(final["compliant_success_rate"]),
    }
    for encounter in ENCOUNTERS:
        summary = final["by_encounter"][encounter]
        prefix = f"train_{encounter}"
        for source, target in (
            ("success_rate", "success"),
            ("collision_rate", "collision"),
            ("compliance_mean", "compliance"),
            ("rule_adherence_rate", "rule_adherence"),
            ("compliant_success_rate", "compliant_success"),
        ):
            row[f"{prefix}_{target}"] = float(summary[source])
    for index, value in enumerate(final.get("action_counts", [])):
        row[f"train_action{index}_count"] = int(value)
    flatten_summary("hard", hard["summary"], row)
    for encounter in ENCOUNTERS:
        flatten_summary(f"hard_{encounter}", hard["by_encounter"][encounter], row)
    row["train_json"] = str(train_path.relative_to(ROOT))
    row["hard_json"] = str(hard_path.relative_to(ROOT))
    return row


def collect() -> list[dict]:
    rows: list[dict] = []
    for seed in range(21, 31):
        for method, variant in (("MAPPO", "MAPPO"), ("EG", "POINT_EG"), ("SETLOSS", "SETLOSS")):
            rows.append(seed_record("A", variant, seed, *standard_paths(method, seed)))
    for seed in range(21, 26):
        rows.append(seed_record("B", "MAPPO", seed, *standard_paths("MAPPO", seed)))
        for label in ("SETLOSS_L0", "SETLOSS_L05", "SETLOSS_L10"):
            rows.append(seed_record("B", label, seed, *risk_paths(label, seed)))
    for seed in range(21, 31):
        rows.append(seed_record("C", "POINT_EG", seed, *standard_paths("EG", seed)))
        rows.append(seed_record("C", "POINT_EG_ABSTAIN", seed, *abstain_paths(seed)))
        rows.append(seed_record("C", "SETLOSS", seed, *standard_paths("SETLOSS", seed)))
    return rows


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if fields is None:
        fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def numeric_metrics(rows: list[dict]) -> list[str]:
    excluded = {"experiment", "variant", "seed", "train_json", "hard_json"}
    return [key for key in rows[0] if key not in excluded]


def paired_exports(rows: list[dict], metrics: list[str]) -> tuple[list[dict], list[dict]]:
    index = {(row["experiment"], row["variant"], row["seed"]): row for row in rows}
    definitions = (
        ("A", "SETLOSS-MAPPO", "SETLOSS", "MAPPO", tuple(range(21, 31))),
        ("A", "SETLOSS-POINT_EG", "SETLOSS", "POINT_EG", tuple(range(21, 31))),
        ("B", "SETLOSS_L05-SETLOSS_L0", "SETLOSS_L05", "SETLOSS_L0", tuple(range(21, 26))),
        ("B", "SETLOSS_L10-SETLOSS_L0", "SETLOSS_L10", "SETLOSS_L0", tuple(range(21, 26))),
        ("B", "SETLOSS_L0-MAPPO", "SETLOSS_L0", "MAPPO", tuple(range(21, 26))),
        ("B", "SETLOSS_L05-MAPPO", "SETLOSS_L05", "MAPPO", tuple(range(21, 26))),
        ("B", "SETLOSS_L10-MAPPO", "SETLOSS_L10", "MAPPO", tuple(range(21, 26))),
        ("C", "ABSTAIN-POINT_EG", "POINT_EG_ABSTAIN", "POINT_EG", tuple(range(21, 31))),
        ("C", "SETLOSS-ABSTAIN", "SETLOSS", "POINT_EG_ABSTAIN", tuple(range(21, 31))),
        ("C", "SETLOSS-POINT_EG", "SETLOSS", "POINT_EG", tuple(range(21, 31))),
    )
    per_seed: list[dict] = []
    bootstrap: list[dict] = []
    for experiment, comparison, candidate, baseline, seeds in definitions:
        for metric in metrics:
            values = []
            for seed in seeds:
                candidate_value = float(index[(experiment, candidate, seed)][metric])
                baseline_value = float(index[(experiment, baseline, seed)][metric])
                delta = candidate_value - baseline_value
                values.append(delta)
                per_seed.append(
                    {
                        "experiment": experiment,
                        "comparison": comparison,
                        "seed": seed,
                        "metric": metric,
                        "candidate": candidate_value,
                        "baseline": baseline_value,
                        "delta": delta,
                    }
                )
            array = np.asarray(values, dtype=np.float64)
            rng = np.random.default_rng(RNG_SEED)
            sampled = array[rng.integers(0, len(array), size=(BOOTSTRAPS, len(array)))].mean(axis=1)
            low, high = np.percentile(sampled, [2.5, 97.5])
            bootstrap.append(
                {
                    "experiment": experiment,
                    "comparison": comparison,
                    "metric": metric,
                    "n": len(values),
                    "mean_delta": statistics.fmean(values),
                    "ci95_low": float(low),
                    "ci95_high": float(high),
                    "positive": sum(value > 0 for value in values),
                    "negative": sum(value < 0 for value in values),
                    "zero": sum(value == 0 for value in values),
                }
            )
    return per_seed, bootstrap


def artifact_index(rows: list[dict]) -> list[dict]:
    output = []
    seen = set()
    for row in rows:
        key = (row["train_json"], row["hard_json"])
        if key in seen:
            continue
        seen.add(key)
        train_path = ROOT / row["train_json"]
        hard_path = ROOT / row["hard_json"]
        training = load(train_path)
        hard = load(hard_path)
        checkpoint = train_path.with_suffix(".pt")
        output.append(
            {
                "train_json": row["train_json"],
                "hard_json": row["hard_json"],
                "checkpoint": str(checkpoint.relative_to(ROOT)),
                "method": training["method"],
                "seed": training["seed"],
                "curve_rows": len(training["curve"]),
                "final_eval_episodes": len(training["final_evaluation"]["episodes"]),
                "hard_episodes": len(hard["episodes"]),
                "initial_actor_sha256": training["initial_actor_sha256"],
                "checkpoint_sha256": sha256(checkpoint),
                "hard_checkpoint_hash_matches": sha256(checkpoint) == hard["checkpoint_sha256"],
            }
        )
    return output


def fmt(value: object, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def table_seed_core(lines: list[str], title: str, selected: list[dict]) -> None:
    lines += [
        "", f"### {title}", "",
        "| Variant | Seed | AUC | Final succ | Hard succ | Hard coll | Min-sep | P(<6m) | Head-on succ | Crossing succ | Overtaking succ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in selected:
        lines.append(
            f"| {row['variant']} | {row['seed']} | {fmt(row['train_auc'])} | "
            f"{fmt(row['train_final_success'])} | {fmt(row['hard_success'])} | "
            f"{fmt(row['hard_collision'])} | {fmt(row['hard_min_sep_mean'], 3)} | "
            f"{fmt(row['hard_below_6m'])} | {fmt(row['hard_head_on_success'])} | "
            f"{fmt(row['hard_crossing_success'])} | {fmt(row['hard_overtaking_success'])} |"
        )


def table_encounter(lines: list[str], title: str, selected: list[dict]) -> None:
    lines += [
        "", f"### {title}：hard suite 会遇分解", "",
        "| Variant | Seed | HO S/C/sep | CR S/C/sep | OT S/C/sep |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in selected:
        cell = lambda encounter: (
            f"{fmt(row[f'hard_{encounter}_success'])}/"
            f"{fmt(row[f'hard_{encounter}_collision'])}/"
            f"{fmt(row[f'hard_{encounter}_min_sep_mean'], 3)}"
        )
        lines.append(
            f"| {row['variant']} | {row['seed']} | {cell('head_on')} | "
            f"{cell('crossing')} | {cell('overtaking')} |"
        )


def delta_table(lines: list[str], title: str, delta_rows: list[dict], comparison: str) -> None:
    metrics = (
        "train_auc", "hard_success", "hard_collision", "hard_min_sep_mean",
        "hard_below_6m", "hard_head_on_success", "hard_crossing_success",
        "hard_overtaking_success",
    )
    index = {(row["seed"], row["metric"]): row for row in delta_rows if row["comparison"] == comparison}
    seeds = sorted({row["seed"] for row in delta_rows if row["comparison"] == comparison})
    lines += [
        "", f"### {title}（candidate - baseline）", "",
        "| Seed | ΔAUC | ΔHard succ | ΔColl | ΔMin-sep | ΔP(<6m) | ΔHO succ | ΔCR succ | ΔOT succ |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed in seeds:
        values = [index[(seed, metric)]["delta"] for metric in metrics]
        lines.append(
            f"| {seed} | " + " | ".join(fmt(value) for value in values) + " |"
        )


def report(rows: list[dict], delta_rows: list[dict], bootstrap: list[dict]) -> str:
    lines = [
        "# SETLOSS 补充实验：完整 seed 级结果",
        "",
        "统计单位为训练 seed。每个 run 包含 50 条训练曲线记录、60 个最终连续评测 episodes 和 1,440 个冻结 hard-suite episodes。所有差值均为 candidate - baseline；bootstrap 为 20,000 次训练 seed 级配对重采样。",
        "",
        "缩写：HO=head-on，CR=crossing，OT=overtaking；会遇单元格为 success/collision/mean-min-sep(m)。",
    ]
    for experiment, title in (("A", "实验 A：10-seed 三方法"), ("B", "实验 B：风险惩罚"), ("C", "实验 C：10-seed 三臂归因")):
        selected = [row for row in rows if row["experiment"] == experiment]
        lines += ["", f"## {title}"]
        table_seed_core(lines, "逐 seed 核心指标", selected)
        table_encounter(lines, title, selected)
    lines += ["", "## 逐 seed 配对差值"]
    for title, comparison in (
        ("实验 A：SetLoss - MAPPO", "SETLOSS-MAPPO"),
        ("实验 B：lambda=0.5 - lambda=0", "SETLOSS_L05-SETLOSS_L0"),
        ("实验 B：lambda=1.0 - lambda=0", "SETLOSS_L10-SETLOSS_L0"),
        ("实验 C：abstain - Point-EG", "ABSTAIN-POINT_EG"),
        ("实验 C：SetLoss - abstain", "SETLOSS-ABSTAIN"),
    ):
        delta_table(lines, title, delta_rows, comparison)
    core_metrics = {
        "train_auc", "hard_success", "hard_collision", "hard_min_sep_mean",
        "hard_below_6m", "hard_head_on_success", "hard_crossing_success",
        "hard_crossing_collision", "hard_overtaking_success", "hard_overtaking_collision",
    }
    lines += [
        "", "## 核心 paired bootstrap 总表", "",
        "| Exp | Comparison | Metric | Mean delta | 95% CI | +/-/0 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in bootstrap:
        if row["metric"] not in core_metrics:
            continue
        lines.append(
            f"| {row['experiment']} | {row['comparison']} | {row['metric']} | "
            f"{fmt(row['mean_delta'])} | [{fmt(row['ci95_low'])}, {fmt(row['ci95_high'])}] | "
            f"{row['positive']}/{row['negative']}/{row['zero']} |"
        )
    lines += [
        "", "## 文件说明", "",
        "- `complete_seed_metrics.csv`：全部 seed 级连续评测、hard 总体、三类会遇、分位数、阈值率、步数和动作分布。",
        "- `complete_paired_deltas.csv`：全部指标的逐 seed candidate/baseline/delta 长表。",
        "- `complete_bootstrap_results.csv`：全部指标的均值差、95% CI 和正负 seed 数。",
        "- `complete_artifact_index.csv`：每个原始 JSON/checkpoint、记录数和哈希审计。",
        "- `complete_results.json`：上述结构化数据的 JSON 合集。",
        "- 原始 hard JSON 中保留每个 episode 的场景几何和结果；索引表给出其准确路径。",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = collect()
    metrics = numeric_metrics(rows)
    delta_rows, bootstrap = paired_exports(rows, metrics)
    artifacts = artifact_index(rows)
    write_csv(OUT / "complete_seed_metrics.csv", rows)
    write_csv(OUT / "complete_paired_deltas.csv", delta_rows)
    write_csv(OUT / "complete_bootstrap_results.csv", bootstrap)
    write_csv(OUT / "complete_artifact_index.csv", artifacts)
    payload = {
        "protocol": {"bootstrap_resamples": BOOTSTRAPS, "bootstrap_seed": RNG_SEED},
        "seed_metrics": rows,
        "paired_deltas": delta_rows,
        "bootstrap": bootstrap,
        "artifacts": artifacts,
    }
    (OUT / "complete_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (OUT / "COMPLETE_SEED_RESULTS_ZH.md").write_text(
        report(rows, delta_rows, bootstrap), encoding="utf-8"
    )
    print(f"exported {len(rows)} seed records, {len(delta_rows)} deltas, {len(bootstrap)} bootstrap rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
