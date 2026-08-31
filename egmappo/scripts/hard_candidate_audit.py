"""Offline audit of state-conditioned COLREGs candidate sets.

The audit replays only scenario IDs that already failed at least one frozen
hard-suite evaluation. It does not train, mutate the hard suite, or change the
expert. Candidate sets are evaluated counterfactually from the observed state:
the own vessel holds one action for 12 seconds while the target goes straight.
The horizon and thresholds are frozen audit assumptions, not tuned parameters.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Mapping, Sequence

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from egmappo.env.colregs import EncounterType, Obligation, classify_encounter, relative_bearing
from egmappo.env.hard_scenarios import generate_hard_scenario
from egmappo.env.kinematics import (
    HARD_STARBOARD,
    STRAIGHT,
    STARBOARD,
    VesselState,
    step_kinematics,
)
from egmappo.eval.colregs_compliance import RuleAdherenceSpec, _cpa_tcpa
from scripts.hard_eval import make_env, policy_fn
from scripts.hard_eval_confirm5 import (
    DIFFICULTIES,
    KINDS,
    METHODS,
    ORIENTATIONS,
    SEEDS,
    CheckpointSpec,
    _load_actor,
    checkpoint_specs,
)


ALL_ACTIONS = (0, 1, 2, 3, 4)
SAFE_DISTANCE = RuleAdherenceSpec().d_safe
RISK_CPA = RuleAdherenceSpec().d_cpa_risk
LATE_TCPA = RuleAdherenceSpec().late_tcpa
AUDIT_HORIZON = 12
VARIANTS = (
    "current_set",
    "kinematic_safe12",
    "kinematic_safe12_timed",
    "kinematic_safe12_timed_side",
)


def admissible_actions(
    *,
    variant: str,
    encounter: str,
    give_way: bool,
    active: bool,
    tcpa: float,
    projected_min_sep: Mapping[int, float],
    projected_passing_ok: Mapping[int, bool],
) -> tuple[int, ...]:
    """Return a frozen candidate set for one observed state.

    ``current_set`` is the existing SETLOSS semantics. The other variants add
    constraints in a fixed order: short-horizon safety, Rule 8 urgency, then
    passing geometry. Inactive or stand-on states abstain by returning all
    actions, so this audit never invents a new obligation.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown candidate variant: {variant}")
    if not active or not give_way:
        return ALL_ACTIONS

    if encounter in ("head_on", "crossing"):
        allowed = [STARBOARD, HARD_STARBOARD]
    elif encounter == "overtaking":
        allowed = list(ALL_ACTIONS)
    else:
        return ALL_ACTIONS

    if variant == "current_set":
        return tuple(allowed) if encounter != "overtaking" else ALL_ACTIONS

    allowed = [action for action in allowed if projected_min_sep.get(action, -math.inf) >= SAFE_DISTANCE]
    if variant in ("kinematic_safe12_timed", "kinematic_safe12_timed_side"):
        if encounter in ("head_on", "crossing") and tcpa < LATE_TCPA:
            allowed = [action for action in allowed if action == HARD_STARBOARD]
    if variant == "kinematic_safe12_timed_side" and encounter in ("head_on", "crossing"):
        allowed = [action for action in allowed if projected_passing_ok.get(action, False)]
    return tuple(allowed)


def _segment_min_distance(own: Sequence[VesselState], target: Sequence[VesselState]) -> float:
    best = math.inf
    for first, second in zip(zip(own, target), zip(own[1:], target[1:])):
        a0, b0 = first
        a1, b1 = second
        p0 = (a0.x - b0.x, a0.y - b0.y)
        p1 = (a1.x - b1.x, a1.y - b1.y)
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        den = dx * dx + dy * dy
        u = 0.0 if den <= 1e-12 else max(
            0.0, min(1.0, -(p0[0] * dx + p0[1] * dy) / den)
        )
        best = min(best, math.hypot(p0[0] + u * dx, p0[1] + u * dy))
    return best


def project_action(
    own: VesselState,
    target: VesselState,
    *,
    action: int,
    encounter: str,
    dt: float,
    r_max: float,
    yaw_time_constant: float,
    horizon: int = AUDIT_HORIZON,
) -> tuple[float, bool]:
    """Project one action against a straight-running target for ``horizon`` steps."""
    own_states = [own]
    target_states = [target]
    for _ in range(horizon):
        own_states.append(
            step_kinematics(
                own_states[-1],
                action,
                dt=dt,
                r_max=r_max,
                yaw_time_constant=yaw_time_constant,
            )
        )
        target_states.append(
            step_kinematics(
                target_states[-1],
                STRAIGHT,
                dt=dt,
                r_max=r_max,
                yaw_time_constant=yaw_time_constant,
            )
        )
    distances = [
        math.hypot(a.x - b.x, a.y - b.y)
        for a, b in zip(own_states, target_states)
    ]
    closest = min(range(len(distances)), key=distances.__getitem__)
    if encounter == "head_on":
        passing_ok = relative_bearing(own_states[closest], target_states[closest]) > 0.0
    elif encounter == "crossing":
        passing_ok = abs(relative_bearing(target_states[closest], own_states[closest])) > math.pi / 2.0
    else:
        passing_ok = True
    return _segment_min_distance(own_states, target_states), bool(passing_ok)


def _load_hard_rows(hard_root: Path) -> tuple[dict[tuple[str, int, int], dict], dict[int, dict]]:
    rows: dict[tuple[str, int, int], dict] = {}
    scenarios: dict[int, dict] = {}
    for method in METHODS:
        for seed in SEEDS:
            path = hard_root / f"{method.lower()}_seed{seed}.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            for row in payload["episodes"]:
                key = (method, seed, int(row["scenario_seed"]))
                rows[key] = row
                existing = scenarios.setdefault(int(row["scenario_seed"]), row)
                if (
                    existing["kind"] != row["kind"]
                    or float(existing["difficulty"]) != float(row["difficulty"])
                    or existing["orientation"] != row["orientation"]
                ):
                    raise ValueError(f"scenario metadata mismatch for {row['scenario_seed']}")
    return rows, scenarios


def failure_scenario_ids(rows: Mapping[tuple[str, int, int], dict]) -> list[int]:
    return sorted({
        scenario_id
        for (_, _, scenario_id), row in rows.items()
        if bool(row["collision"]) or float(row["min_sep"]) < SAFE_DISTANCE or not bool(row["success"])
    })


def _state_record(
    *,
    spec: CheckpointSpec,
    source: dict,
    timestep: int,
    own: VesselState,
    target: VesselState,
    actual_action: int,
    encounter: str,
    give_way: bool,
    active: bool,
    cpa: float,
    tcpa: float,
    projected_min_sep: Mapping[int, float],
    projected_passing_ok: Mapping[int, bool],
) -> dict:
    eventual_danger = bool(
        source["collision"] or float(source["min_sep"]) < SAFE_DISTANCE or not source["success"]
    )
    variants = {
        variant: list(admissible_actions(
            variant=variant,
            encounter=encounter,
            give_way=give_way,
            active=active,
            tcpa=tcpa,
            projected_min_sep=projected_min_sep,
            projected_passing_ok=projected_passing_ok,
        ))
        for variant in VARIANTS
    }
    return {
        "method": spec.method,
        "train_seed": spec.seed,
        "scenario_seed": int(source["scenario_seed"]),
        "kind": source["kind"],
        "difficulty": float(source["difficulty"]),
        "orientation": source["orientation"],
        "timestep": int(timestep),
        "encounter": encounter,
        "give_way": bool(give_way),
        "active": bool(active),
        "cpa": float(cpa),
        "tcpa": float(tcpa),
        "actual_action": int(actual_action),
        "actual_predicted_min_sep": float(projected_min_sep.get(actual_action, math.nan)),
        "eventual_danger": eventual_danger,
        "eventual_collision": bool(source["collision"]),
        "eventual_success": bool(source["success"]),
        "eventual_min_sep": float(source["min_sep"]),
        "projected_min_sep": {str(k): float(v) for k, v in projected_min_sep.items()},
        "projected_passing_ok": {str(k): bool(v) for k, v in projected_passing_ok.items()},
        "candidates": variants,
    }


def replay_policy(
    spec: CheckpointSpec,
    config: dict,
    scenarios: Mapping[int, dict],
    source_rows: Mapping[tuple[str, int, int], dict],
    scenario_ids: Sequence[int],
) -> list[dict]:
    algo = _load_actor(spec, config)
    policy = policy_fn(algo)
    env = make_env(config)
    dt = float(config["environment"].get("dt", 1.0))
    r_max = float(config["environment"].get("r_max", 0.10))
    yaw_time_constant = float(config["environment"].get("yaw_time_constant", 5.0))
    records: list[dict] = []
    for index, scenario_id in enumerate(scenario_ids, start=1):
        source = source_rows[(spec.method, spec.seed, scenario_id)]
        scenario_meta = scenarios[scenario_id]
        scenario = generate_hard_scenario(
            scenario_meta["kind"],
            float(scenario_meta["difficulty"]),
            scenario_id,
            orientation=scenario_meta["orientation"],
        )
        env.reset(seed=0, options={"scenario": scenario})
        counts = np.zeros(5, dtype=np.int64)
        while env.agents:
            actions = policy(env)
            counts += np.bincount(actions, minlength=5)
            own = env._states["agent_0"]
            target = env._states["agent_1"]
            cpa, tcpa = _cpa_tcpa(own, target)
            encounter_result = classify_encounter(own, target)
            encounter = encounter_result.encounter.value
            give_way = encounter_result.obligation is Obligation.GIVE_WAY
            active = tcpa > 0.0 and cpa < RISK_CPA
            if active and give_way and encounter in ("head_on", "crossing", "overtaking"):
                projected_min_sep: dict[int, float] = {}
                projected_passing_ok: dict[int, bool] = {}
                for action in ALL_ACTIONS:
                    projected_min_sep[action], projected_passing_ok[action] = project_action(
                        own,
                        target,
                        action=action,
                        encounter=encounter,
                        dt=dt,
                        r_max=r_max,
                        yaw_time_constant=yaw_time_constant,
                    )
                records.append(_state_record(
                    spec=spec,
                    source=source,
                    timestep=env._step_count,
                    own=own,
                    target=target,
                    actual_action=int(actions[0]),
                    encounter=encounter,
                    give_way=give_way,
                    active=active,
                    cpa=cpa,
                    tcpa=tcpa,
                    projected_min_sep=projected_min_sep,
                    projected_passing_ok=projected_passing_ok,
                ))
            env.step({agent: int(action) for agent, action in zip(env.possible_agents, actions)})
        expected = np.asarray(source["action_counts"], dtype=np.int64)
        if not np.array_equal(counts, expected):
            raise ValueError(f"deterministic replay mismatch for {spec.method} seed {spec.seed} scenario {scenario_id}")
        if index % 100 == 0 or index == len(scenario_ids):
            print(f"  {spec.method} seed={spec.seed} failure-scenarios {index}/{len(scenario_ids)}", flush=True)
    return records


def _rate(rows: Sequence[dict], predicate) -> float | None:
    return None if not rows else float(sum(bool(predicate(row)) for row in rows) / len(rows))


def _summary(rows: Sequence[dict]) -> dict[str, object]:
    out: dict[str, object] = {}
    for variant in VARIANTS:
        active = [row for row in rows if row["candidates"][variant] != list(ALL_ACTIONS) or row["active"]]
        # All records are active give-way states; the explicit split keeps the
        # summary readable and makes the conditional denominators auditable.
        dangerous = [row for row in active if row["eventual_danger"]]
        safe = [row for row in active if not row["eventual_danger"]]
        unsafe_actual = [row for row in active if row["actual_predicted_min_sep"] < SAFE_DISTANCE]
        excluded = lambda row: row["actual_action"] not in row["candidates"][variant]
        allowed_sizes = [len(row["candidates"][variant]) for row in active]
        out[variant] = {
            "active_states": len(active),
            "dangerous_active_states": len(dangerous),
            "safe_active_states": len(safe),
            "mean_candidate_set_size": statistics.fmean(allowed_sizes) if allowed_sizes else None,
            "empty_set_rate": _rate(active, lambda row: not row["candidates"][variant]),
            "dangerous_actual_excluded_rate": _rate(dangerous, excluded),
            "safe_actual_retention_rate": _rate(safe, lambda row: not excluded(row)),
            "dangerous_predicted_unsafe_action_rate": len([row for row in dangerous if row in unsafe_actual]) / len(dangerous) if dangerous else None,
            "predicted_unsafe_action_excluded_rate": _rate(unsafe_actual, excluded),
            "rescue_candidate_rate": _rate(
                dangerous,
                lambda row: bool(row["candidates"][variant]) and excluded(row)
                and any(float(row["projected_min_sep"][str(action)]) >= SAFE_DISTANCE
                        for action in row["candidates"][variant]),
            ),
            "by_encounter": {},
        }
        for encounter in ("head_on", "crossing", "overtaking"):
            subset = [row for row in active if row["encounter"] == encounter]
            dangerous_subset = [row for row in subset if row["eventual_danger"]]
            safe_subset = [row for row in subset if not row["eventual_danger"]]
            out[variant]["by_encounter"][encounter] = {
                "active_states": len(subset),
                "dangerous_excluded_rate": _rate(dangerous_subset, excluded),
                "safe_retention_rate": _rate(safe_subset, lambda row: not excluded(row)),
                "empty_set_rate": _rate(subset, lambda row: not row["candidates"][variant]),
                "mean_candidate_set_size": statistics.fmean(
                    len(row["candidates"][variant]) for row in subset
                ) if subset else None,
            }
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hard-root", type=Path, default=ROOT / "results/setloss_confirm5/hard_eval")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/setloss_confirm5.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "results/setloss_confirm5/candidate_audit")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    source_rows, scenarios = _load_hard_rows(args.hard_root)
    scenario_ids = failure_scenario_ids(source_rows)
    if not scenario_ids:
        raise RuntimeError("no hard-suite failure episodes found")
    selected_scenarios = {scenario_id: scenarios[scenario_id] for scenario_id in scenario_ids}
    specs = checkpoint_specs(args.hard_root.parent)
    # checkpoint_specs expects the confirmation result root, not the hard-output root.
    if args.hard_root.name == "hard_eval":
        specs = checkpoint_specs(args.hard_root.parent)
    else:
        raise ValueError("--hard-root must be the confirmation hard_eval directory")
    args.output.mkdir(parents=True, exist_ok=True)
    all_records: list[dict] = []
    for spec in specs:
        print(f"START {spec.method} seed={spec.seed}", flush=True)
        all_records.extend(replay_policy(
            spec, config, selected_scenarios, source_rows, scenario_ids
        ))
        print(f"DONE {spec.method} seed={spec.seed}", flush=True)
    payload = {
        "protocol": {
            "source": "existing hard-suite failure rows",
            "failure_definition": "collision OR min_sep < 6m OR not success",
            "source_scenario_count": len(scenario_ids),
            "policy_count": len(specs),
            "audit_state_count": len(all_records),
            "variants": list(VARIANTS),
            "prediction": {
                "own_action_hold_steps": AUDIT_HORIZON,
                "target_policy": "straight",
                "safe_distance_m": SAFE_DISTANCE,
                "risk_cpa_m": RISK_CPA,
                "late_tcpa_s": LATE_TCPA,
            },
            "no_training": True,
            "hard_suite_unchanged": True,
        },
        "summary": _summary(all_records),
        "examples": [
            row for row in all_records
            if row["eventual_danger"]
            and any(
                row["actual_action"] not in row["candidates"][variant]
                for variant in VARIANTS[1:]
            )
        ][:500],
    }
    (args.output / "audit_report.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output / "audit_states.jsonl").open("w", encoding="utf-8") as handle:
        for row in all_records:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    print(json.dumps(payload["protocol"], indent=2), flush=True)
    print(f"wrote {args.output / 'audit_report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
