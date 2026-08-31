"""Evaluate confirmation-5 frozen checkpoints on the existing hard suite.

This entry point does not train, alter checkpoints, run reference controllers,
or modify the hard-suite definition. Each method/seed result is independently
written so a repeated invocation can skip complete runs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import statistics
import sys
from typing import Iterable, Sequence

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from egmappo.algo.mappo import MAPPO
from egmappo.env.hard_scenarios import (
    generate_hard_scenario,
    hard_suite,
    realised_geometry,
)
from egmappo.train.runner import _environment, build_rule_expert
from egmappo.env.colregs import Obligation, EncounterType, classify_encounter
from scripts.hard_eval import make_env, policy_fn, run_episode


METHODS = (
    "MAPPO", "EG", "SETLOSS", "SHIELD", "SHIELD_DISTILL",
    "SHIELD_DISTILL_PROJECTED",
    "SHIELD_DISTILL_OUTCOME_PROJECTED",
)
RUNTIME_SHIELD_METHODS = frozenset(
    (
        "SHIELD", "SHIELD_DISTILL", "SHIELD_DISTILL_PROJECTED",
        "SHIELD_DISTILL_OUTCOME_PROJECTED",
    )
)
SEEDS = (21, 22, 23, 24, 25)
DIFFICULTIES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
ORIENTATIONS = ("axis", "random")
KINDS = ("head_on", "crossing", "overtaking")


@dataclass(frozen=True)
class CheckpointSpec:
    method: str
    seed: int
    checkpoint: Path
    metadata: Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_specs(
    result_root: Path,
    *,
    methods: Sequence[str] = METHODS,
    seeds: Sequence[int] = SEEDS,
) -> list[CheckpointSpec]:
    specs: list[CheckpointSpec] = []
    for seed in seeds:
        for method in methods:
            stem = f"{method.lower()}_seed{seed}"
            candidates = (
                result_root / stem,
                result_root,
                result_root / f"seed{seed}",
            )
            run_dir = next(
                (
                    candidate
                    for candidate in candidates
                    if (candidate / f"{stem}.pt").is_file()
                    and (candidate / f"{stem}.json").is_file()
                ),
                candidates[0],
            )
            checkpoint = run_dir / f"{stem}.pt"
            metadata = run_dir / f"{stem}.json"
            if not checkpoint.is_file() or not metadata.is_file():
                raise FileNotFoundError(f"missing frozen run artifacts for {method} seed {seed}")
            record = json.loads(metadata.read_text(encoding="utf-8"))
            if record.get("method") != method or int(record.get("seed", -1)) != seed:
                raise ValueError(f"metadata mismatch for {method} seed {seed}")
            expected_hash = record.get("final_checkpoint_sha256")
            if expected_hash and _sha256(checkpoint) != expected_hash:
                raise ValueError(f"checkpoint hash mismatch for {method} seed {seed}")
            specs.append(CheckpointSpec(method, int(seed), checkpoint, metadata))
    return specs


def _suite_identity(
    *,
    difficulties: Sequence[float],
    orientations: Sequence[str],
    kinds: Sequence[str],
    per_cell: int,
) -> dict[str, object]:
    return {
        "difficulties": [float(item) for item in difficulties],
        "orientations": list(orientations),
        "kinds": list(kinds),
        "per_cell": int(per_cell),
    }


def is_complete_run(
    output: Path,
    *,
    method: str,
    seed: int,
    difficulties: Sequence[float],
    orientations: Sequence[str],
    kinds: Sequence[str],
    per_cell: int,
) -> bool:
    if not output.is_file():
        return False
    expected_suite = _suite_identity(
        difficulties=difficulties,
        orientations=orientations,
        kinds=kinds,
        per_cell=per_cell,
    )
    expected_count = len(difficulties) * len(orientations) * len(kinds) * per_cell
    try:
        record = json.loads(output.read_text(encoding="utf-8"))
        episodes = record["episodes"]
        scenario_seeds = [int(row["scenario_seed"]) for row in episodes]
        return (
            record.get("method") == method
            and int(record.get("seed", -1)) == seed
            and record.get("suite") == expected_suite
            and len(episodes) == expected_count
            and len(set(scenario_seeds)) == expected_count
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def _percentile(values: Sequence[float], percentile: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


def summarize(rows: Sequence[dict[str, object]]) -> dict[str, object]:
    min_sep = [float(row["min_sep"]) for row in rows]
    action_counts = np.sum(
        np.asarray([row["action_counts"] for row in rows], dtype=np.int64), axis=0
    )
    total_actions = int(action_counts.sum())
    return {
        "count": len(rows),
        "success_rate": statistics.fmean(bool(row["success"]) for row in rows),
        "collision_rate": statistics.fmean(bool(row["collision"]) for row in rows),
        "process_adherence_rate": statistics.fmean(
            bool(row["rule_adherent"]) for row in rows
        ),
        "compliant_success_rate": statistics.fmean(
            bool(row["compliant_success"]) for row in rows
        ),
        "min_separation": {
            "mean": statistics.fmean(min_sep),
            "median": statistics.median(min_sep),
            "p10": _percentile(min_sep, 10.0),
            "minimum": min(min_sep),
            "below_4m_rate": statistics.fmean(value < 4.0 for value in min_sep),
            "below_6m_rate": statistics.fmean(value < 6.0 for value in min_sep),
        },
        "steps_mean": statistics.fmean(int(row["steps"]) for row in rows),
        "action_counts": action_counts.tolist(),
        "action_fractions": (
            (action_counts / total_actions).tolist() if total_actions else [0.0] * 5
        ),
    }


def _group_summary(
    rows: Sequence[dict[str, object]], key: str
) -> dict[str, dict[str, object]]:
    values = sorted({row[key] for row in rows}, key=str)
    return {
        str(value): summarize([row for row in rows if row[key] == value])
        for value in values
    }


def _load_actor(spec: CheckpointSpec, config: dict[str, object]) -> MAPPO:
    blob = torch.load(spec.checkpoint, map_location="cpu", weights_only=False)
    if blob.get("method") != spec.method or int(blob.get("seed", -1)) != spec.seed:
        raise ValueError(f"checkpoint identity mismatch for {spec.method} seed {spec.seed}")
    environment = _environment(config)
    algo = MAPPO(
        obs_dim=environment.observation_space("agent_0").shape[0],
        n_agents=environment.n_ships,
        device="cpu",
    )
    algo.actor.load_state_dict(blob["actor"])
    algo.actor.eval()
    return algo


def evaluate_checkpoint(
    spec: CheckpointSpec,
    config: dict[str, object],
    scenarios: Sequence[tuple[str, float, str, int, object]],
    *,
    runtime_profile: str | None = None,
) -> list[dict[str, object]]:
    algo = _load_actor(spec, config)
    environment = make_env(config)
    profile = runtime_profile or ("full" if spec.method in RUNTIME_SHIELD_METHODS else "none")
    expert = (
        build_rule_expert(config, n_neighbors=environment.n_ships - 1)
        if profile != "none"
        else None
    )
    action = policy_fn(algo, expert=expert, profile=profile)
    rows: list[dict[str, object]] = []
    for index, (kind, difficulty, orientation, scenario_seed, scenario) in enumerate(
        scenarios, start=1
    ):
        if expert is not None and hasattr(expert, "reset_shield"):
            expert.reset_shield()
        action_counts = np.zeros(5, dtype=np.int64)
        shield_steps = 0
        shield_active = 0
        shield_give_way = 0
        shield_stand_on = 0
        shield_violations = 0
        shield_overrides = 0
        first_overtaking_right_tcpa = None
        first_overtaking_nonstraight_tcpa = None

        def counted_action(env):
            nonlocal shield_steps, shield_active, shield_give_way, shield_stand_on, shield_violations, shield_overrides
            nonlocal first_overtaking_right_tcpa, first_overtaking_nonstraight_tcpa
            masks = None
            obs = None
            selected = action(env)
            if expert is not None:
                masks = action.last_masks
                obs = action.last_observations
                shield_steps += int(masks.shape[0])
                active = ~masks.all(axis=-1)
                shield_active += int(active.sum())
                shield_give_way += int(np.logical_and(active, ~masks[:, 2]).sum())
                shield_stand_on += int(np.logical_and(active, masks[:, 2]).sum())
                shield_overrides += int(np.any(action.last_unmasked_actions != selected))
            if expert is not None:
                for i, agent in enumerate(env.possible_agents):
                    other = env.possible_agents[1 - i]
                    encounter = classify_encounter(env._states[agent], env._states[other])
                    if encounter.encounter is EncounterType.OVERTAKING and encounter.obligation is Obligation.GIVE_WAY:
                        tcpa = float(obs[agent][12]) * 100.0
                        if masks[i].any() and not masks[i].all():
                            if first_overtaking_nonstraight_tcpa is None and int(selected[i]) != 2:
                                first_overtaking_nonstraight_tcpa = tcpa
                            if first_overtaking_right_tcpa is None and int(selected[i]) in (3, 4):
                                first_overtaking_right_tcpa = tcpa
            if masks is not None:
                shield_violations += int(
                    sum(not bool(masks[i, int(value)]) for i, value in enumerate(selected))
                )
            action_counts[:] += np.bincount(selected, minlength=5)
            return selected

        outcome = run_episode(environment, scenario, counted_action)
        row = {
                "scenario_seed": int(scenario_seed),
                "kind": kind,
                "difficulty": float(difficulty),
                "orientation": orientation,
                **realised_geometry(scenario),
                **outcome,
                "action_counts": action_counts.tolist(),
            }
        if expert is not None:
            row["shield_active_fraction"] = shield_active / shield_steps if shield_steps else 0.0
            row["shield_give_way_fraction"] = shield_give_way / shield_steps if shield_steps else 0.0
            row["shield_stand_on_fraction"] = shield_stand_on / shield_steps if shield_steps else 0.0
            row["shield_violations"] = shield_violations
            row["shield_overrides"] = shield_overrides
            row["runtime_profile"] = profile
            row["collision_while_shield_active"] = bool(row["collision"] and shield_active > 0)
            row["first_overtaking_right_tcpa"] = first_overtaking_right_tcpa
            row["first_overtaking_nonstraight_tcpa"] = first_overtaking_nonstraight_tcpa
        rows.append(row)
        if index % 120 == 0 or index == len(scenarios):
            print(
                f"  {spec.method} seed={spec.seed} {index}/{len(scenarios)}",
                flush=True,
            )
    return rows


def _result_payload(
    spec: CheckpointSpec,
    rows: list[dict[str, object]],
    *,
    suite: dict[str, object],
    config_path: Path,
    runtime_profile: str | None = None,
) -> dict[str, object]:
    return {
        "method": spec.method,
        "seed": spec.seed,
        "source_method": spec.method,
        "runtime_profile": runtime_profile or ("full" if spec.method in RUNTIME_SHIELD_METHODS else "none"),
        "checkpoint": str(spec.checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": _sha256(spec.checkpoint),
        "config": str(config_path.relative_to(ROOT)),
        "suite": suite,
        "summary": summarize(rows),
        "by_encounter": _group_summary(rows, "kind"),
        "by_difficulty": _group_summary(rows, "difficulty"),
        "by_orientation": _group_summary(rows, "orientation"),
        "episodes": rows,
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-root", type=Path, default=ROOT / "results/setloss_confirm5"
    )
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/setloss_confirm5.yaml"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/setloss_confirm5/hard_eval"
    )
    parser.add_argument("--per-cell", type=int, default=40)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.per_cell <= 0:
        parser.error("--per-cell must be positive")
    args.result_root = args.result_root.resolve()
    args.config = args.config.resolve()
    args.output = args.output.resolve()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    specs = checkpoint_specs(
        args.result_root,
        methods=tuple(args.methods),
        seeds=tuple(args.seeds),
    )
    suite = _suite_identity(
        difficulties=DIFFICULTIES,
        orientations=ORIENTATIONS,
        kinds=KINDS,
        per_cell=args.per_cell,
    )
    grid = hard_suite(
        DIFFICULTIES,
        args.per_cell,
        kinds=KINDS,
        orientations=ORIENTATIONS,
    )
    scenarios = [
        (kind, difficulty, orientation, scenario_seed,
         generate_hard_scenario(kind, difficulty, scenario_seed, orientation=orientation))
        for kind, difficulty, orientation, scenario_seed in grid
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    print(
        f"hard suite: {len(scenarios)} scenarios/checkpoint x {len(specs)} checkpoints",
        flush=True,
    )

    for spec in specs:
        output = args.output / f"{spec.method.lower()}_seed{spec.seed}.json"
        if is_complete_run(
            output,
            method=spec.method,
            seed=spec.seed,
            difficulties=DIFFICULTIES,
            orientations=ORIENTATIONS,
            kinds=KINDS,
            per_cell=args.per_cell,
        ):
            print(f"SKIP complete {spec.method} seed={spec.seed}", flush=True)
            continue
        print(f"START {spec.method} seed={spec.seed}", flush=True)
        rows = evaluate_checkpoint(spec, config, scenarios)
        payload = _result_payload(
            spec, rows, suite=suite, config_path=args.config.resolve()
        )
        temporary = output.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)
        print(f"DONE {spec.method} seed={spec.seed}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
