"""Matched 2x2 supervision-target and overtaking-activation ablation."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import torch
import yaml

from egmappo.env.colregs import Obligation, classify_encounter
from egmappo.env.hard_scenarios import generate_hard_scenario, hard_suite
from egmappo.env.kinematics import VesselState, wrap_to_pi
from egmappo.eval.colregs_compliance import _cpa_tcpa, _risk_window, RuleAdherenceSpec
from scripts.hard_eval import make_env, policy_fn, run_episode
from scripts.hard_eval_confirm5 import _load_actor, checkpoint_specs


SPEC = RuleAdherenceSpec()
SEEDS = (21, 22, 23, 24, 25)
DIFFICULTIES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
ORIENTATIONS = ("axis", "random")
ENCOUNTERS = ("head_on", "crossing", "overtaking")
BOOTSTRAP_RESAMPLES = 20_000
OUTPUT = ROOT / "results/supervision_activation_ablation"


@dataclass(frozen=True)
class ArmSpec:
    key: str
    label: str
    target: str
    activation: str
    result_root: Path
    method: str


ARM_SPECS = (
    ArmSpec("point_full", "Point-EG (full)", "point", "full", ROOT / "results/setloss_confirm5", "EG"),
    ArmSpec(
        "point_abstain",
        "Point-EG (no overtaking)",
        "point",
        "abstain",
        ROOT / "results/setloss_point_eg_abstain5",
        "EG",
    ),
    ArmSpec(
        "set_full",
        "SetLoss (full)",
        "set",
        "full",
        ROOT / "results/setloss_full5",
        "SETLOSS",
    ),
    ArmSpec(
        "set_abstain",
        "SetLoss (no overtaking)",
        "set",
        "abstain",
        ROOT / "results/setloss_confirm5",
        "SETLOSS",
    ),
)


def validate_factorial_design(arms: Sequence[ArmSpec]) -> set[tuple[str, str]]:
    expected = {
        ("point", "full"),
        ("point", "abstain"),
        ("set", "full"),
        ("set", "abstain"),
    }
    cells = [(arm.target, arm.activation) for arm in arms]
    if len(cells) != len(set(cells)):
        raise ValueError("duplicate factorial cells")
    missing = expected - set(cells)
    extra = set(cells) - expected
    if missing:
        raise ValueError(f"missing factorial cells: {sorted(missing)}")
    if extra:
        raise ValueError(f"unexpected factorial cells: {sorted(extra)}")
    return set(cells)


def episode_mechanism(
    states: Mapping[str, Sequence[VesselState]],
    actions: Sequence[Mapping[str, int]],
    *,
    encounter: str,
    own_agent: str,
    target_agent: str,
    spec: RuleAdherenceSpec = SPEC,
) -> dict[str, object]:
    own = list(states[own_agent])
    target = list(states[target_agent])
    window = _risk_window(own, target, spec)
    empty = {
        "encounter": encounter,
        "own_agent": own_agent,
        "risk_window_present": False,
        "risk_action_steps": 0,
        "risk_action_counts": [0, 0, 0, 0, 0],
        "soft_starboard_fraction": 0.0,
        "hard_starboard_fraction": 0.0,
        "starboard_fraction": 0.0,
        "hard_share_among_starboard": 0.0,
        "mean_commanded_starboard_rate": 0.0,
        "max_starboard_alteration_deg": 0.0,
        "peak_starboard_yaw_rate": 0.0,
    }
    if window is None:
        return empty

    start, end = window
    cpa_index = min(
        range(start, min(end + 1, len(own), len(target))),
        key=lambda index: math.hypot(
            own[index].x - target[index].x,
            own[index].y - target[index].y,
        ),
    )
    action_end = min(cpa_index, len(actions))
    selected = [int(actions[index][own_agent]) for index in range(start, action_end)]
    counts = [selected.count(action) for action in range(5)]
    steps = len(selected)
    headings = [
        wrap_to_pi(own[index].heading - own[start].heading)
        for index in range(start, cpa_index + 1)
    ]
    yaw_rates = [own[index].yaw_rate for index in range(start, cpa_index + 1)]
    soft, hard = counts[3], counts[4]
    return {
        **empty,
        "risk_window_present": True,
        "risk_window": [int(start), int(end)],
        "cpa_index": int(cpa_index),
        "risk_action_steps": steps,
        "risk_action_counts": counts,
        "soft_starboard_fraction": soft / steps if steps else 0.0,
        "hard_starboard_fraction": hard / steps if steps else 0.0,
        "starboard_fraction": (soft + hard) / steps if steps else 0.0,
        "hard_share_among_starboard": hard / (soft + hard) if soft + hard else 0.0,
        "mean_commanded_starboard_rate": (0.05 * soft + 0.10 * hard) / steps if steps else 0.0,
        "max_starboard_alteration_deg": math.degrees(max(0.0, -min(headings))),
        "peak_starboard_yaw_rate": max(0.0, -min(yaw_rates)),
    }


def give_way_pairs(
    states: Mapping[str, Sequence[VesselState]],
) -> list[tuple[str, str]]:
    agents = list(states)
    pairs: list[tuple[str, str]] = []
    for own_agent in agents:
        targets = [agent for agent in agents if agent != own_agent]
        if len(targets) != 1:
            raise ValueError("the two-ship ablation requires exactly one target per agent")
        target_agent = targets[0]
        result = classify_encounter(states[own_agent][0], states[target_agent][0])
        if result.obligation is Obligation.GIVE_WAY:
            pairs.append((own_agent, target_agent))
    return pairs


def aggregate_mechanism_rows(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    active = [row for row in rows if bool(row["risk_window_present"])]
    counts = np.sum(
        np.asarray([row["risk_action_counts"] for row in active], dtype=np.int64),
        axis=0,
    ) if active else np.zeros(5, dtype=np.int64)
    steps = int(counts.sum())
    return {
        "episode_agents": len(rows),
        "risk_window_episode_agents": len(active),
        "risk_window_rate": len(active) / len(rows) if rows else 0.0,
        "risk_action_steps": steps,
        "risk_action_counts": counts.tolist(),
        "soft_starboard_fraction": float(counts[3] / steps) if steps else 0.0,
        "hard_starboard_fraction": float(counts[4] / steps) if steps else 0.0,
        "starboard_fraction": float((counts[3] + counts[4]) / steps) if steps else 0.0,
        "hard_share_among_starboard": float(counts[4] / (counts[3] + counts[4]))
        if counts[3] + counts[4]
        else 0.0,
        "mean_commanded_starboard_rate": float(
            (0.05 * counts[3] + 0.10 * counts[4]) / steps
        ) if steps else 0.0,
        "max_starboard_alteration_deg": statistics.fmean(
            float(row["max_starboard_alteration_deg"]) for row in active
        ) if active else 0.0,
        "peak_starboard_yaw_rate": statistics.fmean(
            float(row["peak_starboard_yaw_rate"]) for row in active
        ) if active else 0.0,
    }


def _paired_bootstrap_ci(
    values: Sequence[float], *, resamples: int, seed: int = 20260826
) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    sampled = array[rng.integers(0, len(array), size=(resamples, len(array)))].mean(axis=1)
    low, high = np.percentile(sampled, [2.5, 97.5])
    return float(low), float(high)


def paired_factorial_contrasts(
    rows: Sequence[Mapping[str, object]],
    *,
    metrics: Sequence[str],
    seeds: Sequence[int],
    bootstrap_resamples: int = 20_000,
) -> list[dict[str, object]]:
    indexed = {
        (str(row["arm"]), int(row["seed"])): row
        for row in rows
    }
    definitions = (
        ("set-point | full", (("set_full", 1.0), ("point_full", -1.0))),
        ("set-point | abstain", (("set_abstain", 1.0), ("point_abstain", -1.0))),
        ("full-abstain | point", (("point_full", 1.0), ("point_abstain", -1.0))),
        ("full-abstain | set", (("set_full", 1.0), ("set_abstain", -1.0))),
        (
            "target x activation interaction",
            (
                ("set_full", 1.0),
                ("point_full", -1.0),
                ("set_abstain", -1.0),
                ("point_abstain", 1.0),
            ),
        ),
    )
    output: list[dict[str, object]] = []
    for metric in metrics:
        for name, terms in definitions:
            deltas = [
                sum(
                    coefficient * float(indexed[(arm, int(seed))][metric])
                    for arm, coefficient in terms
                )
                for seed in seeds
            ]
            low, high = _paired_bootstrap_ci(
                deltas, resamples=bootstrap_resamples
            )
            output.append(
                {
                    "contrast": name,
                    "metric": metric,
                    "mean_delta": statistics.fmean(deltas),
                    "ci95_low": low,
                    "ci95_high": high,
                    "positive_seeds": sum(value > 0 for value in deltas),
                    "negative_seeds": sum(value < 0 for value in deltas),
                    "zero_seeds": sum(value == 0 for value in deltas),
                    "per_seed_deltas": dict(zip((int(seed) for seed in seeds), deltas)),
                }
            )
    return output


validate_factorial_design(ARM_SPECS)


PERFORMANCE_METRICS = (
    "auc",
    "continuous_success",
    "hard_success",
    "hard_collision",
    "mean_min_sep",
    "below_6m",
    "process_adherence",
    "head_on_success",
    "crossing_success",
    "overtaking_success",
)


def _read_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _artifact_paths(arm: ArmSpec, seed: int) -> tuple[Path, Path]:
    stem = f"{arm.method.lower()}_seed{seed}"
    return (
        arm.result_root / stem / f"{stem}.json",
        arm.result_root / "hard_eval" / f"{stem}.json",
    )


def load_performance_rows(
    arms: Sequence[ArmSpec] = ARM_SPECS,
    seeds: Sequence[int] = SEEDS,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for arm in arms:
        for seed in seeds:
            training_path, hard_path = _artifact_paths(arm, int(seed))
            training = _read_json(training_path)
            hard = _read_json(hard_path)
            summary = hard["summary"]
            by_encounter = hard["by_encounter"]
            rows.append(
                {
                    "arm": arm.key,
                    "label": arm.label,
                    "target": arm.target,
                    "activation": arm.activation,
                    "seed": int(seed),
                    "auc": float(training["metrics"]["auc"]),
                    "continuous_success": float(training["metrics"]["success_rate"]),
                    "hard_success": float(summary["success_rate"]),
                    "hard_collision": float(summary["collision_rate"]),
                    "mean_min_sep": float(summary["min_separation"]["mean"]),
                    "below_6m": float(summary["min_separation"]["below_6m_rate"]),
                    "process_adherence": float(summary["process_adherence_rate"]),
                    "head_on_success": float(by_encounter["head_on"]["success_rate"]),
                    "crossing_success": float(by_encounter["crossing"]["success_rate"]),
                    "overtaking_success": float(by_encounter["overtaking"]["success_rate"]),
                }
            )
    return rows


def aggregate_performance(
    rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for arm in ARM_SPECS:
        selected = [row for row in rows if row["arm"] == arm.key]
        record: dict[str, object] = {
            "arm": arm.key,
            "label": arm.label,
            "target": arm.target,
            "activation": arm.activation,
            "n": len(selected),
        }
        for metric in PERFORMANCE_METRICS:
            values = [float(row[metric]) for row in selected]
            record[f"{metric}_mean"] = statistics.fmean(values)
            record[f"{metric}_sd"] = statistics.stdev(values)
        output.append(record)
    return output


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty CSV")
    fields = [key for key in rows[0] if key != "per_seed_deltas"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _mechanism_cache_path(arm: ArmSpec, seed: int, output: Path) -> Path:
    return output / "mechanism_cache" / f"{arm.key}_seed{seed}.json"


def _mechanism_cache_complete(path: Path, per_cell: int) -> bool:
    if not path.is_file():
        return False
    try:
        record = _read_json(path)
        return (
            int(record["per_cell"]) == int(per_cell)
            and set(record["by_encounter"]) == set(ENCOUNTERS)
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def _ensure_conditional_action_metrics(record: dict[str, object]) -> dict[str, object]:
    for metrics in record["by_encounter"].values():
        counts = metrics["risk_action_counts"]
        starboard = int(counts[3]) + int(counts[4])
        metrics["hard_share_among_starboard"] = (
            float(counts[4]) / starboard if starboard else 0.0
        )
    return record


def evaluate_mechanism_seed(
    arm: ArmSpec,
    seed: int,
    *,
    per_cell: int,
) -> dict[str, object]:
    torch.set_num_threads(1)
    config_path = (
        ROOT / "configs/setloss_full5.yaml"
        if arm.key == "set_full"
        else ROOT / "configs/setloss_point_eg_abstain5.yaml"
        if arm.key == "point_abstain"
        else ROOT / "configs/setloss_confirm5.yaml"
    )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    spec = checkpoint_specs(
        arm.result_root,
        methods=(arm.method,),
        seeds=(int(seed),),
    )[0]
    algo = _load_actor(spec, config)
    environment = make_env(config)
    action = policy_fn(algo)
    grid = hard_suite(
        DIFFICULTIES,
        per_cell,
        kinds=ENCOUNTERS,
        orientations=ORIENTATIONS,
    )
    grouped: dict[str, list[dict[str, object]]] = {encounter: [] for encounter in ENCOUNTERS}
    for index, (encounter, difficulty, orientation, scenario_seed) in enumerate(grid, start=1):
        scenario = generate_hard_scenario(
            encounter, difficulty, scenario_seed, orientation=orientation
        )
        action_history: list[dict[str, int]] = []

        def traced_action(env):
            selected = action(env)
            action_history.append(
                {
                    agent: int(value)
                    for agent, value in zip(env.possible_agents, selected)
                }
            )
            return selected

        run_episode(environment, scenario, traced_action)
        states = environment.episode_states
        for own_agent, target_agent in give_way_pairs(states):
            grouped[encounter].append(
                episode_mechanism(
                    states,
                    action_history,
                    encounter=encounter,
                    own_agent=own_agent,
                    target_agent=target_agent,
                )
            )
        if index % 240 == 0 or index == len(grid):
            print(
                f"mechanism {arm.key} seed={seed}: {index}/{len(grid)}",
                flush=True,
            )
    return {
        "arm": arm.key,
        "label": arm.label,
        "seed": int(seed),
        "per_cell": int(per_cell),
        "suite": {
            "difficulties": list(DIFFICULTIES),
            "orientations": list(ORIENTATIONS),
            "encounters": list(ENCOUNTERS),
        },
        "checkpoint": str(spec.checkpoint.relative_to(ROOT)),
        "by_encounter": {
            encounter: aggregate_mechanism_rows(grouped[encounter])
            for encounter in ENCOUNTERS
        },
    }


def load_or_run_mechanism(
    *,
    output: Path,
    per_cell: int,
    workers: int = 1,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    cache_dir = output / "mechanism_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    indexed_records: dict[tuple[str, int], dict[str, object]] = {}
    rows: list[dict[str, object]] = []
    pending: list[tuple[ArmSpec, int, Path]] = []
    for arm in ARM_SPECS:
        for seed in SEEDS:
            path = _mechanism_cache_path(arm, seed, output)
            if _mechanism_cache_complete(path, per_cell):
                record = _ensure_conditional_action_metrics(_read_json(path))
                print(f"SKIP mechanism cache {arm.key} seed={seed}", flush=True)
                indexed_records[(arm.key, seed)] = record
            else:
                pending.append((arm, seed, path))

    def store_record(arm: ArmSpec, seed: int, path: Path, record: dict[str, object]) -> None:
        record = _ensure_conditional_action_metrics(record)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
        indexed_records[(arm.key, seed)] = record

    if workers <= 1:
        for arm, seed, path in pending:
            store_record(
                arm,
                seed,
                path,
                evaluate_mechanism_seed(arm, seed, per_cell=per_cell),
            )
    elif pending:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(evaluate_mechanism_seed, arm, seed, per_cell=per_cell): (arm, seed, path)
                for arm, seed, path in pending
            }
            for future in as_completed(futures):
                arm, seed, path = futures[future]
                store_record(arm, seed, path, future.result())
                print(f"CACHED mechanism {arm.key} seed={seed}", flush=True)

    records = [
        indexed_records[(arm.key, seed)]
        for arm in ARM_SPECS
        for seed in SEEDS
    ]
    for arm in ARM_SPECS:
        for seed in SEEDS:
            record = indexed_records[(arm.key, seed)]
            for encounter in ENCOUNTERS:
                rows.append(
                    {
                        "arm": arm.key,
                        "label": arm.label,
                        "target": arm.target,
                        "activation": arm.activation,
                        "seed": seed,
                        "encounter": encounter,
                        **record["by_encounter"][encounter],
                    }
                )
    return records, rows


def _plot_performance(
    rows: Sequence[Mapping[str, object]], output: Path
) -> None:
    colors = ("#4D4D4D", "#D98C3F", "#2F6B9A", "#4C956C")
    panels = (
        ("auc", "Continuous AUC"),
        ("hard_success", "Difficulty-suite success"),
        ("hard_collision", "Difficulty-suite collision"),
        ("mean_min_sep", "Mean minimum separation (m)"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), constrained_layout=True)
    x = np.arange(len(ARM_SPECS))
    rng = np.random.default_rng(20260826)
    for axis, (metric, ylabel) in zip(axes.flat, panels):
        groups = [[float(row[metric]) for row in rows if row["arm"] == arm.key] for arm in ARM_SPECS]
        means = [statistics.fmean(values) for values in groups]
        sds = [statistics.stdev(values) for values in groups]
        axis.bar(x, means, yerr=sds, capsize=3, color=colors, width=0.7, edgecolor="white")
        for index, values in enumerate(groups):
            jitter = rng.uniform(-0.10, 0.10, len(values))
            axis.scatter(index + jitter, values, s=18, color="white", edgecolor=colors[index], linewidth=0.9, zorder=3)
        axis.set_ylabel(ylabel)
        axis.set_xticks(x, ("Point\nfull", "Point\nno-OT", "Set\nfull", "Set\nno-OT"))
        axis.set_ylim(bottom=0.0)
        axis.grid(axis="y", alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "figure_supervision_activation_ablation.png", dpi=300)
    fig.savefig(output / "figure_supervision_activation_ablation.pdf")
    plt.close(fig)


def _plot_mechanism(
    rows: Sequence[Mapping[str, object]], output: Path
) -> None:
    arm_colors = ("#4D4D4D", "#D98C3F", "#2F6B9A", "#4C956C")
    soft_color, hard_color = "#67A67A", "#C84B4B"
    width = 0.18
    encounter_centers = np.arange(len(ENCOUNTERS), dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), constrained_layout=True)
    rng = np.random.default_rng(20260826)
    for arm_index, arm in enumerate(ARM_SPECS):
        positions = encounter_centers + (arm_index - 1.5) * width
        soft_means, hard_means, total_sds, alteration_means, alteration_sds = [], [], [], [], []
        alteration_values = []
        for encounter in ENCOUNTERS:
            selected = [row for row in rows if row["arm"] == arm.key and row["encounter"] == encounter]
            soft = [float(row["soft_starboard_fraction"]) for row in selected]
            hard = [float(row["hard_starboard_fraction"]) for row in selected]
            alteration = [float(row["max_starboard_alteration_deg"]) for row in selected]
            soft_means.append(statistics.fmean(soft))
            hard_means.append(statistics.fmean(hard))
            total_sds.append(statistics.stdev([a + b for a, b in zip(soft, hard)]))
            alteration_means.append(statistics.fmean(alteration))
            alteration_sds.append(statistics.stdev(alteration))
            alteration_values.append(alteration)
        axes[0].bar(positions, soft_means, width, color=soft_color, edgecolor=arm_colors[arm_index], linewidth=1.1)
        axes[0].bar(positions, hard_means, width, bottom=soft_means, color=hard_color, edgecolor=arm_colors[arm_index], linewidth=1.1)
        totals = np.asarray(soft_means) + np.asarray(hard_means)
        axes[0].errorbar(positions, totals, yerr=total_sds, fmt="none", ecolor=arm_colors[arm_index], capsize=2, linewidth=1)
        axes[1].bar(positions, alteration_means, width, yerr=alteration_sds, capsize=2, color=arm_colors[arm_index], edgecolor="white", label=arm.label)
        for position, values in zip(positions, alteration_values):
            axes[1].scatter(position + rng.uniform(-0.035, 0.035, len(values)), values, s=13, color="white", edgecolor=arm_colors[arm_index], linewidth=0.8, zorder=3)
    labels = ("Head-on", "Crossing", "Overtaking")
    axes[0].set(xlabel="Encounter", ylabel="Risk-window action fraction", xticks=encounter_centers, xticklabels=labels, ylim=(0.0, 1.05))
    axes[1].set(xlabel="Encounter", ylabel="Maximum achieved starboard alteration (deg)", xticks=encounter_centers, xticklabels=labels)
    action_legend = axes[0].legend(
        handles=(
            Patch(facecolor=soft_color, edgecolor="none", label="Soft starboard"),
            Patch(facecolor=hard_color, edgecolor="none", label="Hard starboard"),
        ),
        frameon=False,
        loc="upper right",
    )
    axes[0].add_artist(action_legend)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    for axis in axes:
        axis.grid(axis="y", alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "figure_turn_magnitude_mechanism.png", dpi=300)
    fig.savefig(output / "figure_turn_magnitude_mechanism.pdf")
    plt.close(fig)


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def _report(
    aggregate: Sequence[Mapping[str, object]],
    contrasts: Sequence[Mapping[str, object]],
    mechanism_rows: Sequence[Mapping[str, object]],
) -> str:
    lines = [
        "# Supervision-Activation Ablation",
        "",
        "Matched 2x2 design: supervision target (point/set) x overtaking activation (full/abstain). All cells use seeds 21-25, the same training budget, risk gate, and 1,440-episode frozen difficulty suite per checkpoint.",
        "",
        "## Aggregate performance",
        "",
        "| Arm | AUC | Continuous success | Hard success | Hard collision | Mean min-sep (m) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate:
        lines.append(
            f"| {row['label']} | {_fmt(row['auc_mean'])} +/- {_fmt(row['auc_sd'])} | "
            f"{_fmt(row['continuous_success_mean'])} +/- {_fmt(row['continuous_success_sd'])} | "
            f"{_fmt(row['hard_success_mean'])} +/- {_fmt(row['hard_success_sd'])} | "
            f"{_fmt(row['hard_collision_mean'])} +/- {_fmt(row['hard_collision_sd'])} | "
            f"{_fmt(row['mean_min_sep_mean'])} +/- {_fmt(row['mean_min_sep_sd'])} |"
        )
    lines += [
        "",
        "## Paired factorial contrasts",
        "",
        "Positive values mean the first named level is larger. Confidence intervals use 20,000 paired seed-level bootstrap resamples.",
        "",
        "| Contrast | Metric | Mean delta | 95% CI | +/-/0 seeds |",
        "|---|---|---:|---:|---:|",
    ]
    headline = {"auc", "hard_success", "hard_collision", "mean_min_sep"}
    for row in contrasts:
        if row["metric"] not in headline:
            continue
        lines.append(
            f"| {row['contrast']} | {row['metric']} | {_fmt(row['mean_delta'])} | "
            f"[{_fmt(row['ci95_low'])}, {_fmt(row['ci95_high'])}] | "
            f"{row['positive_seeds']}/{row['negative_seeds']}/{row['zero_seeds']} |"
        )
    lines += [
        "",
        "## Mechanism measures",
        "",
        "Action fractions are micro-averaged over give-way-vessel actions from risk-window entry through the action leading into CPA. Achieved alteration is first averaged over episode-agent units, then reported by training seed.",
        "",
        "| Arm | Encounter | Soft-stbd fraction | Hard-stbd fraction | Total stbd | Hard share among stbd | Max stbd alteration (deg) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ARM_SPECS:
        for encounter in ENCOUNTERS:
            selected = [row for row in mechanism_rows if row["arm"] == arm.key and row["encounter"] == encounter]
            lines.append(
                f"| {arm.label} | {encounter} | "
                f"{_fmt(statistics.fmean(float(row['soft_starboard_fraction']) for row in selected))} | "
                f"{_fmt(statistics.fmean(float(row['hard_starboard_fraction']) for row in selected))} | "
                f"{_fmt(statistics.fmean(float(row['starboard_fraction']) for row in selected))} | "
                f"{_fmt(statistics.fmean(float(row['hard_share_among_starboard']) for row in selected))} | "
                f"{_fmt(statistics.fmean(float(row['max_starboard_alteration_deg']) for row in selected))} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--per-cell", type=int, default=40)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-mechanism", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.per_cell <= 0:
        parser.error("--per-cell must be positive")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    performance = load_performance_rows()
    aggregate = aggregate_performance(performance)
    contrasts = paired_factorial_contrasts(
        performance,
        metrics=PERFORMANCE_METRICS,
        seeds=SEEDS,
        bootstrap_resamples=BOOTSTRAP_RESAMPLES,
    )
    _write_csv(output / "performance_per_seed.csv", performance)
    _write_csv(output / "performance_aggregate.csv", aggregate)
    _write_csv(output / "factorial_contrasts.csv", contrasts)
    _plot_performance(performance, output)

    mechanism_records: list[dict[str, object]] = []
    mechanism_rows: list[dict[str, object]] = []
    if not args.skip_mechanism:
        mechanism_records, mechanism_rows = load_or_run_mechanism(
            output=output, per_cell=args.per_cell, workers=args.workers
        )
        _write_csv(output / "mechanism_per_seed.csv", mechanism_rows)
        _plot_mechanism(mechanism_rows, output)
        (output / "REPORT.md").write_text(
            _report(aggregate, contrasts, mechanism_rows), encoding="utf-8"
        )
    payload = {
        "protocol": {
            "design": "2x2 target(point,set) x overtaking_activation(full,abstain)",
            "seeds": list(SEEDS),
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "mechanism_per_cell": args.per_cell,
        },
        "performance": {
            "per_seed": performance,
            "aggregate": aggregate,
            "contrasts": contrasts,
        },
        "mechanism": {
            "cache_records": mechanism_records,
            "per_seed": mechanism_rows,
        },
    }
    (output / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote supervision-activation analysis to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
