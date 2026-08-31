"""Selective Confidence-Ranked SETLOSS offline gate.

This stage reuses the frozen protocol-v2 scorer.  It does not train a scorer,
touch PPO, or reinterpret the protocol-v2 failure.  A threshold is selected on
the existing development/calibration split, frozen, and then evaluated once on
the untouched item offsets 300..309.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_THRESHOLDS = (0.60, 0.70, 0.80, 0.85, 0.90, 0.95)


def wilson_interval(correct: int, total: int, z: float = 1.96) -> tuple[float | None, float | None]:
    """Return a simple 95% Wilson interval for a binomial proportion."""
    if total <= 0:
        return None, None
    proportion = correct / total
    denominator = 1.0 + z * z / total
    centre = proportion + z * z / (2.0 * total)
    spread = z * math.sqrt(
        proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total)
    )
    return (centre - spread) / denominator, (centre + spread) / denominator


def selective_curve(
    probabilities: np.ndarray,
    labels: np.ndarray,
    encounters: np.ndarray,
    safety_critical: np.ndarray,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> list[dict[str, object]]:
    """Build confidence/reliability/coverage rows for critical crossings."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    encounters = np.asarray(encounters, dtype=object)
    safety_critical = np.asarray(safety_critical, dtype=bool)
    if not (
        probabilities.ndim == 1
        and probabilities.shape == labels.shape == encounters.shape == safety_critical.shape
    ):
        raise ValueError("all selective gate inputs must be aligned one-dimensional arrays")

    subset = (encounters == "crossing") & safety_critical
    subset_count = int(subset.sum())
    if subset_count == 0:
        raise ValueError("validation has no crossing safety-critical examples")

    confidence = np.maximum(probabilities, 1.0 - probabilities)
    predicted_hard = probabilities >= 0.5
    correct = predicted_hard == labels.astype(bool)
    rows: list[dict[str, object]] = []
    for threshold in thresholds:
        if not 0.5 <= float(threshold) <= 1.0:
            raise ValueError("thresholds must be in [0.5, 1.0]")
        selected = subset & (confidence + 1e-12 >= float(threshold))
        selected_count = int(selected.sum())
        correct_count = int(correct[selected].sum())
        incorrect_count = selected_count - correct_count
        accuracy = correct_count / selected_count if selected_count else None
        predicted_positive = selected & predicted_hard
        true_positive = int((predicted_positive & labels.astype(bool)).sum())
        hard_predictions = int(predicted_positive.sum())
        hard_precision = true_positive / hard_predictions if hard_predictions else None
        ci_low, ci_high = wilson_interval(correct_count, selected_count)
        rows.append(
            {
                "threshold": float(threshold),
                "subset_count": subset_count,
                "selected_count": selected_count,
                "correct": correct_count,
                "incorrect": incorrect_count,
                "coverage": selected_count / subset_count,
                "accuracy": accuracy,
                "selective_precision": accuracy,
                "hard_precision": hard_precision,
                "accuracy_ci95": [ci_low, ci_high],
            }
        )
    return rows


def choose_threshold(
    curve: Sequence[dict[str, object]],
    *,
    min_accuracy_ci_low: float = 0.90,
    min_coverage: float = 0.25,
) -> dict[str, object]:
    """Choose maximum coverage subject to preregistered reliability limits."""
    eligible = [
        row
        for row in curve
        if row["accuracy_ci95"][0] is not None
        and float(row["accuracy_ci95"][0]) >= min_accuracy_ci_low
        and float(row["coverage"]) >= min_coverage
    ]
    if not eligible:
        raise RuntimeError("no threshold satisfies the selective reliability gate")
    return max(
        eligible,
        key=lambda row: (float(row["coverage"]), float(row["accuracy"]), -float(row["threshold"])),
    )


def selective_guidance(hard_probability: float, threshold: float) -> dict[str, object]:
    """Describe the offline gate decision used by a future SETLOSS integration."""
    probability = float(hard_probability)
    if not 0.0 <= probability <= 1.0:
        raise ValueError("hard_probability must be in [0, 1]")
    confidence = max(probability, 1.0 - probability)
    active = confidence + 1e-12 >= float(threshold)
    return {
        "mode": "ranked_setloss" if active else "setloss_equal_fallback",
        "ranking_active": active,
        "preferred_action": "HARD" if probability >= 0.5 else "SOFT",
        "hard_probability": probability,
        "confidence": confidence,
        "guidance_strength": abs(2.0 * probability - 1.0) if active else 0.0,
    }


def write_validation_artifacts(
    output_dir: Path,
    curve: Sequence[dict[str, object]],
    selected: dict[str, object],
) -> None:
    """Write the requested curve as both reusable CSV data and a PNG figure."""
    csv_path = output_dir / "validation_confidence_reliability_coverage.csv"
    columns = (
        "threshold",
        "subset_count",
        "selected_count",
        "correct",
        "incorrect",
        "coverage",
        "accuracy",
        "selective_precision",
        "hard_precision",
        "accuracy_ci95_low",
        "accuracy_ci95_high",
    )
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in curve:
            writer.writerow(
                {
                    **{key: row[key] for key in columns[:-2]},
                    "accuracy_ci95_low": row["accuracy_ci95"][0],
                    "accuracy_ci95_high": row["accuracy_ci95"][1],
                }
            )

    import matplotlib.pyplot as plt

    thresholds = np.asarray([float(row["threshold"]) for row in curve])
    accuracy = np.asarray([float(row["accuracy"]) for row in curve])
    ci_low = np.asarray([float(row["accuracy_ci95"][0]) for row in curve])
    ci_high = np.asarray([float(row["accuracy_ci95"][1]) for row in curve])
    coverage = np.asarray([float(row["coverage"]) for row in curve])
    figure, accuracy_axis = plt.subplots(figsize=(8.0, 4.8))
    accuracy_axis.plot(thresholds, accuracy, marker="o", color="#1f77b4", label="Accuracy")
    accuracy_axis.fill_between(thresholds, ci_low, ci_high, color="#1f77b4", alpha=0.16, label="Accuracy 95% CI")
    accuracy_axis.axhline(0.90, color="#1f77b4", linestyle=":", linewidth=1.2)
    accuracy_axis.set_xlabel("Confidence threshold")
    accuracy_axis.set_ylabel("Reliability / accuracy", color="#1f77b4")
    accuracy_axis.set_ylim(0.65, 1.0)
    accuracy_axis.grid(alpha=0.2)

    coverage_axis = accuracy_axis.twinx()
    coverage_axis.plot(thresholds, coverage, marker="s", linestyle="--", color="#d62728", label="Coverage")
    coverage_axis.axhline(0.25, color="#d62728", linestyle=":", linewidth=1.2)
    coverage_axis.set_ylabel("Coverage", color="#d62728")
    coverage_axis.set_ylim(0.0, 1.0)
    chosen = float(selected["threshold"])
    accuracy_axis.axvline(chosen, color="#2ca02c", linestyle="--", linewidth=1.4, label=f"Frozen threshold = {chosen:.2f}")
    handles_a, labels_a = accuracy_axis.get_legend_handles_labels()
    handles_c, labels_c = coverage_axis.get_legend_handles_labels()
    accuracy_axis.legend(handles_a + handles_c, labels_a + labels_c, loc="lower left")
    accuracy_axis.set_title("Crossing safety-critical validation: confidence, reliability, coverage")
    figure.tight_layout()
    figure.savefig(output_dir / "validation_confidence_reliability_coverage.png", dpi=180)
    plt.close(figure)


def write_markdown_report(
    output_dir: Path,
    curve: Sequence[dict[str, object]],
    selected: dict[str, object],
    test_report: dict[str, object] | None = None,
) -> None:
    lines = [
        "# Selective Confidence-Ranked SETLOSS Offline Gate",
        "",
        "The frozen protocol-v2 scorer was reused without retraining. No PPO or RL training ran.",
        "",
        "## Validation threshold curve (crossing safety-critical)",
        "",
        "| threshold | accuracy | 95% CI | coverage | correct | incorrect |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in curve:
        lines.append(
            f"| {float(row['threshold']):.2f} | {float(row['accuracy']):.4f} | "
            f"[{float(row['accuracy_ci95'][0]):.4f}, {float(row['accuracy_ci95'][1]):.4f}] | "
            f"{float(row['coverage']):.4f} | {int(row['correct'])} | {int(row['incorrect'])} |"
        )
    lines.extend(
        [
            "",
            f"Frozen threshold: **{float(selected['threshold']):.2f}**. Selection required validation CI lower bound >= 0.90 and coverage >= 0.25.",
            "",
            "Low-confidence states fall back to ordinary equal-candidate SETLOSS; high-confidence states may use soft ranking guidance.",
        ]
    )
    if test_report is not None:
        row = test_report["test_at_frozen_threshold"]
        lines.extend(
            [
                "",
                "## One-time untouched test (offsets 300..309)",
                "",
                f"Verdict: **{test_report['verdict']}**",
                "",
                f"Accuracy {float(row['accuracy']):.4f}, 95% CI [{float(row['accuracy_ci95'][0]):.4f}, {float(row['accuracy_ci95'][1]):.4f}], "
                f"coverage {float(row['coverage']):.4f}, correct {int(row['correct'])}, incorrect {int(row['incorrect'])}.",
                "",
                "Because the offline gate failed, PPO integration remains disabled.",
            ]
        )
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_rows(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _ranker_probabilities(artifact: Path, rows: list[dict[str, object]]):
    import torch

    eligible = [row for row in rows if row.get("hard_preferred") is not None]
    arrays = SimpleNamespace(
        features=np.asarray([row["features"] for row in eligible], dtype=np.float32),
        labels=np.asarray([int(bool(row["hard_preferred"])) for row in eligible], dtype=np.int64),
        encounters=np.asarray([str(row["encounter"]) for row in eligible], dtype=object),
        safety_critical=np.asarray([bool(row["safety_critical"]) for row in eligible], dtype=bool),
    )
    payload = torch.load(str(artifact), map_location="cpu")
    architecture = str(payload["architecture"])
    if architecture == "mlp":
        model = torch.nn.Sequential(
            torch.nn.Linear(18, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1)
        )
        state_dict = {
            "0.weight": payload["state_dict"]["hidden.0.weight"],
            "0.bias": payload["state_dict"]["hidden.0.bias"],
            "2.weight": payload["state_dict"]["output.weight"],
            "2.bias": payload["state_dict"]["output.bias"],
        }
    elif architecture == "linear":
        model = torch.nn.Linear(18, 1)
        state_dict = {
            "weight": payload["state_dict"]["output.weight"],
            "bias": payload["state_dict"]["output.bias"],
        }
    else:
        raise ValueError(f"unsupported scorer architecture: {architecture}")
    model.load_state_dict(state_dict)
    normalized = (
        (arrays.features - np.asarray(payload["feature_mean"]))
        / np.asarray(payload["feature_scale"])
    ).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.as_tensor(normalized)).numpy().reshape(-1)
    logits = logits / float(payload["temperature"])
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
    return probabilities, arrays


def analyze_validation(artifact: Path, validation: Path) -> tuple[list[dict[str, object]], dict[str, object]]:
    probabilities, arrays = _ranker_probabilities(artifact, _load_rows(validation))
    curve = selective_curve(
        probabilities,
        arrays.labels,
        arrays.encounters,
        arrays.safety_critical,
    )
    return curve, choose_threshold(curve)


def generate_untouched_test(
    output: Path,
    *,
    checkpoint_root: Path,
    config_path: Path,
    per_cell: int = 10,
    item_offset: int = 300,
) -> None:
    """Generate the one-time untouched split without training or threshold search."""
    if output.exists():
        raise RuntimeError(f"one-time test already exists: {output}")

    import yaml
    from egmappo.env.hard_scenarios import generate_offline_scenario
    from egmappo.expert.confidence_ranker import offline_scenario_grid
    from egmappo.expert.rule_expert import RuleExpert
    from scripts.confidence_rank_gate import (
        _environment,
        _load_actor,
        checkpoint_specs,
        policy_fn,
        replay_scenario_records,
    )

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    checkpoints = checkpoint_specs(checkpoint_root)
    scenarios = offline_scenario_grid(800_000, per_cell=per_cell, item_offset=item_offset)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for checkpoint_index, checkpoint in enumerate(checkpoints, start=1):
            actor = _load_actor(checkpoint, config)
            policy = policy_fn(actor)
            environment = _environment(config)
            expert = RuleExpert(n_neighbors=1, magnitude_mode="encounter")
            for scenario_index, scenario_spec in enumerate(scenarios, start=1):
                scenario = generate_offline_scenario(
                    scenario_spec.encounter,
                    scenario_spec.difficulty,
                    scenario_spec.scenario_seed,
                    orientation=scenario_spec.orientation,
                )
                rows = replay_scenario_records(
                    environment,
                    scenario,
                    policy=policy,
                    expert=expert,
                    scenario_seed=scenario_spec.scenario_seed,
                    difficulty=scenario_spec.difficulty,
                    orientation=scenario_spec.orientation,
                    method=checkpoint.method,
                    train_seed=checkpoint.seed,
                )
                for row in rows:
                    handle.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                if scenario_index % 100 == 0 or scenario_index == len(scenarios):
                    print(
                        f"untouched test: checkpoint {checkpoint_index}/{len(checkpoints)} "
                        f"scenario {scenario_index}/{len(scenarios)}",
                        flush=True,
                    )
    temporary.replace(output)


def run_selective_gate(
    *,
    output_dir: Path,
    artifact: Path,
    validation: Path,
    checkpoint_root: Path,
    config_path: Path,
    analysis_only: bool = False,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    freeze_path = output_dir / "threshold_freeze.json"
    report_path = output_dir / "selective_gate_report.json"

    if freeze_path.exists():
        freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
        curve = freeze["validation_curve"]
        selected = freeze["selected"]
    else:
        curve, selected = analyze_validation(artifact, validation)
        freeze = {
            "method": "Selective Confidence-Ranked SETLOSS",
            "scorer_retrained": False,
            "validation_source": str(validation),
            "threshold_candidates": list(DEFAULT_THRESHOLDS),
            "selection_rule": {"min_accuracy_ci95_low": 0.90, "min_coverage": 0.25},
            "validation_curve": curve,
            "selected": selected,
            "fallback": "confidence below threshold uses ordinary equal-candidate SETLOSS",
            "old_protocol_v2": {
                "offsets": "200..209",
                "verdict": "OFFLINE_GATE_FAIL",
                "status": "preserved and not reinterpreted",
            },
            "no_rl_training": True,
        }
        freeze_path.write_text(json.dumps(freeze, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    write_validation_artifacts(output_dir, curve, selected)

    if analysis_only:
        write_markdown_report(output_dir, curve, selected)
        return freeze
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        write_markdown_report(output_dir, curve, selected, report)
        return report

    test_path = output_dir / "test_offsets_300_309.jsonl"
    generate_untouched_test(
        test_path,
        checkpoint_root=checkpoint_root,
        config_path=config_path,
        per_cell=10,
        item_offset=300,
    )
    probabilities, arrays = _ranker_probabilities(artifact, _load_rows(test_path))
    test_row = selective_curve(
        probabilities,
        arrays.labels,
        arrays.encounters,
        arrays.safety_critical,
        thresholds=(float(selected["threshold"]),),
    )[0]
    passed = (
        test_row["accuracy_ci95"][0] is not None
        and float(test_row["accuracy_ci95"][0]) >= 0.90
        and float(test_row["coverage"]) >= 0.25
    )
    report = {
        "method": "Selective Confidence-Ranked SETLOSS",
        "verdict": "SELECTIVE_GATE_PASS" if passed else "SELECTIVE_GATE_FAIL",
        "scorer_retrained": False,
        "threshold_frozen_before_test": True,
        "frozen_threshold": float(selected["threshold"]),
        "test_offsets": "300..309",
        "test_at_frozen_threshold": test_row,
        "fallback": "confidence below threshold uses ordinary equal-candidate SETLOSS",
        "no_rl_training": True,
        "ppo_integration_allowed": bool(passed),
    }
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_markdown_report(output_dir, curve, selected, report)
    return report


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results/selective_rank_gate")
    parser.add_argument(
        "--artifact",
        type=Path,
        default=ROOT / "results/confidence_rank_gate_v2/confidence_ranker.pt",
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=ROOT / "results/confidence_rank_gate_v2/calibration.jsonl",
    )
    parser.add_argument(
        "--checkpoint-root", type=Path, default=ROOT / "results/setloss_confirm5"
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/setloss_confirm5.yaml")
    parser.add_argument("--analysis-only", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = run_selective_gate(
        output_dir=args.output,
        artifact=args.artifact,
        validation=args.validation,
        checkpoint_root=args.checkpoint_root,
        config_path=args.config,
        analysis_only=args.analysis_only,
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    verdict = report.get("verdict")
    return 0 if verdict in (None, "SELECTIVE_GATE_PASS") else 2


if __name__ == "__main__":
    raise SystemExit(main())
