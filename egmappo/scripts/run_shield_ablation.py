"""Run evaluation-only shield ablations on the frozen two-ship checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.hard_eval_confirm5 import (  # noqa: E402
    CheckpointSpec,
    DIFFICULTIES,
    KINDS,
    ORIENTATIONS,
    _result_payload,
    checkpoint_specs,
    evaluate_checkpoint,
    is_complete_run,
)
from egmappo.env.hard_scenarios import generate_hard_scenario, hard_suite  # noqa: E402


def _scenarios(per_cell: int):
    grid = hard_suite(
        DIFFICULTIES, per_cell, kinds=KINDS, orientations=ORIENTATIONS
    )
    return [
        (
            kind,
            difficulty,
            orientation,
            scenario_seed,
            generate_hard_scenario(
                kind, difficulty, scenario_seed, orientation=orientation
            ),
        )
        for kind, difficulty, orientation, scenario_seed in grid
    ]


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _specs(seeds: tuple[int, ...]) -> tuple[list[CheckpointSpec], list[CheckpointSpec]]:
    mappo = []
    for result_root in (
        ROOT / "results/setloss_confirm5",
        ROOT / "results/setloss_confirm10_extra",
    ):
        available = tuple(seed for seed in seeds if (result_root / f"mappo_seed{seed}").exists())
        if available:
            mappo.extend(checkpoint_specs(result_root, methods=("MAPPO",), seeds=available))
    shield = checkpoint_specs(
        ROOT / "frozen/v3.1_fixed_20260826/results/shieldrl_v31_fixed",
        methods=("SHIELD",),
        seeds=seeds,
    )
    return mappo, shield


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-cell", type=int, default=40)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(21, 31)))
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/shield_ablation_v31"
    )
    args = parser.parse_args()
    seeds = tuple(args.seeds)
    config_path = ROOT / "configs/setloss_confirm5.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    scenarios = _scenarios(args.per_cell)
    mappo_specs, shield_specs = _specs(seeds)
    mappo_by_seed = {spec.seed: spec for spec in mappo_specs}
    shield_by_seed = {spec.seed: spec for spec in shield_specs}

    jobs = []
    for seed in seeds:
        jobs.append(("mappo_full", mappo_by_seed[seed], "full"))
        jobs.append(("v31_none", shield_by_seed[seed], "none"))
        jobs.append(("v31_give_way_only", shield_by_seed[seed], "give_way_only"))
        jobs.append(("v31_no_hard", shield_by_seed[seed], "no_hard"))

    for arm, spec, profile in jobs:
        output = args.output / f"{arm}_seed{spec.seed}.json"
        if is_complete_run(
            output,
            method=spec.method,
            seed=spec.seed,
            difficulties=DIFFICULTIES,
            orientations=ORIENTATIONS,
            kinds=KINDS,
            per_cell=args.per_cell,
        ) and json.loads(output.read_text(encoding="utf-8")).get("runtime_profile") == profile:
            print(f"SKIP {arm} seed={spec.seed}", flush=True)
            continue
        print(f"START {arm} seed={spec.seed} profile={profile}", flush=True)
        rows = evaluate_checkpoint(spec, config, scenarios, runtime_profile=profile)
        payload = _result_payload(
            spec,
            rows,
            suite={
                "difficulties": list(DIFFICULTIES),
                "orientations": list(ORIENTATIONS),
                "kinds": list(KINDS),
                "per_cell": args.per_cell,
            },
            config_path=config_path,
            runtime_profile=profile,
        )
        payload["arm"] = arm
        _write(output, payload)
        print(f"DONE {arm} seed={spec.seed}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
