"""Offline policy-conditioned refinement audit for SETLOSS.

For the first ambiguous active state in each scenario, force SOFT_STBD or
HARD_STBD for exactly one decision step.  From the next step onward every
vessel resumes the same frozen greedy SETLOSS policy.  The environment is
deterministic after reset, so this audit deliberately runs one paired branch
per state and studies stability across the five frozen policies instead of
pretending repeated continuation seeds provide independent evidence.

This module never trains, modifies a checkpoint, or changes PPO/SETLOSS code.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egmappo.env.hard_scenarios import generate_offline_scenario, realised_geometry
from egmappo.env.kinematics import HARD_STARBOARD, STARBOARD, VesselState, wrap_to_pi
from egmappo.eval.colregs_compliance import EpisodeRecord, RuleAdherenceSpec, assess_episode
from egmappo.expert.confidence_ranker import offline_scenario_grid
from egmappo.train.runner import _environment, build_rule_expert
from scripts.hard_eval_confirm5 import CheckpointSpec, _load_actor, checkpoint_specs


ACTION_NAMES = {STARBOARD: "SOFT_STBD", HARD_STARBOARD: "HARD_STBD"}
DEFAULT_DIFFICULTIES = (0.0, 0.5, 1.0)
DEFAULT_ORIENTATIONS = ("axis", "random")
DEFAULT_ENCOUNTERS = ("head_on", "crossing")
DEFAULT_SEEDS = (21, 22, 23, 24, 25)
SPEC = RuleAdherenceSpec()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_bearing(own: VesselState, target: VesselState) -> float:
    return wrap_to_pi(math.atan2(target.y - own.y, target.x - own.x) - own.heading)


def _closest_index(own: Sequence[VesselState], target: Sequence[VesselState]) -> int:
    return min(
        range(min(len(own), len(target))),
        key=lambda index: math.hypot(
            own[index].x - target[index].x,
            own[index].y - target[index].y,
        ),
    )


def passing_margin_deg(
    encounter: str,
    own: Sequence[VesselState],
    target: Sequence[VesselState],
) -> float:
    """Continuous signed margin to the existing Boolean passing criterion."""
    if not own or not target:
        raise ValueError("passing margin requires non-empty state sequences")
    index = _closest_index(own, target)
    if encounter == "head_on":
        margin = _relative_bearing(own[index], target[index])
    elif encounter == "crossing":
        margin = abs(_relative_bearing(target[index], own[index])) - math.pi / 2.0
    else:
        raise ValueError("refinement audit only supports head_on and crossing")
    return float(math.degrees(margin))


def _continuous_minimum_separation(
    own: Sequence[VesselState], target: Sequence[VesselState]
) -> float:
    best = math.inf
    count = min(len(own), len(target))
    for index in range(count - 1):
        p0x = own[index].x - target[index].x
        p0y = own[index].y - target[index].y
        p1x = own[index + 1].x - target[index + 1].x
        p1y = own[index + 1].y - target[index + 1].y
        dx, dy = p1x - p0x, p1y - p0y
        denominator = dx * dx + dy * dy
        fraction = (
            0.0
            if denominator <= 1e-12
            else max(0.0, min(1.0, -(p0x * dx + p0y * dy) / denominator))
        )
        best = min(best, math.hypot(p0x + fraction * dx, p0y + fraction * dy))
    if count == 1:
        best = math.hypot(own[0].x - target[0].x, own[0].y - target[0].y)
    return float(best)


def action_preference(hard_value: float, soft_value: float, *, tolerance: float = 1e-9) -> str:
    delta = float(hard_value) - float(soft_value)
    if delta > tolerance:
        return "hard"
    if delta < -tolerance:
        return "soft"
    return "tie"


def _greedy_policy(algo) -> Callable:
    def policy(environment) -> dict[str, int]:
        agents = list(environment.agents)
        observations = environment._observations()
        matrix = np.stack([observations[agent] for agent in agents])
        with torch.no_grad():
            logits = algo.actor(torch.as_tensor(matrix, dtype=torch.float32, device=algo.device))
        return {
            agent: int(action)
            for agent, action in zip(agents, logits.argmax(dim=-1).cpu().numpy())
        }

    return policy


def rollout_branch(
    environment,
    policy: Callable,
    *,
    agent: str,
    target: str,
    encounter: str,
    first_action: int,
    gamma: float,
) -> dict[str, object]:
    """Run one forced action, then restore the exact same frozen policy."""
    branch = deepcopy(environment)
    start_index = len(branch.episode_states[agent]) - 1
    start_distance = branch._goal_distance(agent)
    initial_cpa, initial_tcpa = branch._cpa_tcpa(agent, target)
    discounted_agent_return = 0.0
    discounted_team_return = 0.0
    discount = 1.0
    collision = False
    continuation_first_action = None
    steps = 0
    first = True
    while branch.agents:
        actions = policy(branch)
        if first:
            actions[agent] = int(first_action)
            first = False
        elif continuation_first_action is None:
            continuation_first_action = int(actions[agent])
        _, rewards, _, _, infos = branch.step(actions)
        discounted_agent_return += discount * float(rewards[agent])
        discounted_team_return += discount * sum(float(value) for value in rewards.values())
        collision = collision or any(bool(info["collision"]) for info in infos.values())
        discount *= gamma
        steps += 1

    states = branch.episode_states
    own_future = states[agent][start_index:]
    target_future = states[target][start_index:]
    success = len(branch._goal_paid) == branch.n_ships and not collision
    adherence = assess_episode(
        EpisodeRecord(
            encounter=encounter,
            states=states,
            goals={name: branch._goals[name] for name in branch.possible_agents},
            goal_radius=branch.goal_radius,
            collided=collision,
            own=agent,
            target=target,
            obligation="give_way",
        ),
        SPEC,
    )
    return {
        "forced_action": int(first_action),
        "forced_action_name": ACTION_NAMES[int(first_action)],
        "continuation_first_action": continuation_first_action,
        "steps": int(steps),
        "discounted_agent_return": float(discounted_agent_return),
        "discounted_team_return": float(discounted_team_return),
        "collision": bool(collision),
        "success": bool(success),
        "rule_adherent": bool(adherence.rule_adherent),
        "manoeuvre_correct": bool(adherence.manoeuvre_correct),
        "passing_side_correct": bool(adherence.passing_side_correct),
        "resumed_to_goal": bool(adherence.resumed_to_goal),
        "future_min_separation": _continuous_minimum_separation(own_future, target_future),
        "passing_margin_deg": passing_margin_deg(encounter, own_future, target_future),
        "goal_progress": float(start_distance - branch._goal_distance(agent)),
        "initial_cpa": float(initial_cpa),
        "initial_tcpa": float(initial_tcpa),
        "reasons": list(adherence.reasons),
    }


def _safety_preference(hard: dict, soft: dict) -> str:
    if bool(hard["collision"]) != bool(soft["collision"]):
        return "soft" if hard["collision"] else "hard"
    return action_preference(hard["future_min_separation"], soft["future_min_separation"])


def _boolean_preference(hard: dict, soft: dict, key: str) -> str:
    if bool(hard[key]) == bool(soft[key]):
        return "tie"
    return "hard" if hard[key] else "soft"


def evaluate_scenario(spec, algo, config: dict, scenario) -> dict[str, object] | None:
    environment = _environment(config)
    observations, _ = environment.reset(seed=0, options={"scenario": scenario})
    expert = build_rule_expert(config, n_neighbors=environment.n_ships - 1)
    policy = _greedy_policy(algo)
    while environment.agents:
        active = []
        for agent in environment.agents:
            output = expert.act(observations[agent])
            if output.mask > 0 and tuple(output.allowed_actions) == (STARBOARD, HARD_STARBOARD):
                active.append((agent, output))
        if active:
            agent, output = next(
                (item for item in active if item[0] == "agent_0"), active[0]
            )
            target = next(name for name in environment.possible_agents if name != agent)
            soft = rollout_branch(
                environment,
                policy,
                agent=agent,
                target=target,
                encounter=output.encounter.value,
                first_action=STARBOARD,
                gamma=float(config["algorithm"]["gamma"]),
            )
            hard = rollout_branch(
                environment,
                policy,
                agent=agent,
                target=target,
                encounter=output.encounter.value,
                first_action=HARD_STARBOARD,
                gamma=float(config["algorithm"]["gamma"]),
            )
            return {
                "method": spec.method,
                "train_seed": int(spec.seed),
                "decision_step": int(environment._step_count),
                "agent": agent,
                "encounter": output.encounter.value,
                "observation": np.asarray(observations[agent], dtype=float).tolist(),
                "soft": soft,
                "hard": hard,
                "preferences": {
                    "return": action_preference(
                        hard["discounted_team_return"], soft["discounted_team_return"]
                    ),
                    "safety": _safety_preference(hard, soft),
                    "rule_adherence": _boolean_preference(hard, soft, "rule_adherent"),
                    "success": _boolean_preference(hard, soft, "success"),
                    "passing_margin": action_preference(
                        hard["passing_margin_deg"], soft["passing_margin_deg"]
                    ),
                },
            }
        actions = policy(environment)
        observations, _, _, _, _ = environment.step(actions)
    return None


def _scalar_summary(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p10": float(np.percentile(array, 10.0)),
        "p90": float(np.percentile(array, 90.0)),
    }


def summarize_pairs(rows: Sequence[dict[str, object]]) -> dict[str, object]:
    if not rows:
        return {"count": 0}
    preference_keys = ("return", "safety", "rule_adherence", "success", "passing_margin")
    preferences = {}
    for key in preference_keys:
        if "preferences" in rows[0]:
            values = [row["preferences"][key] for row in rows]
        elif key == "return":
            values = [
                action_preference(
                    row["hard"]["discounted_team_return"],
                    row["soft"]["discounted_team_return"],
                )
                for row in rows
            ]
        else:
            continue
        count = Counter(values)
        preferences[key] = {name: int(count.get(name, 0)) for name in ("hard", "soft", "tie")}

    numeric = (
        "discounted_team_return",
        "future_min_separation",
        "passing_margin_deg",
        "goal_progress",
    )
    deltas = {
        key: _scalar_summary(
            [float(row["hard"][key]) - float(row["soft"][key]) for row in rows]
        )
        for key in numeric
    }
    result = {
        "count": len(rows),
        "collision_rate": {
            action: statistics.fmean(bool(row[action]["collision"]) for row in rows)
            for action in ("hard", "soft")
        },
        "success_rate": {
            action: statistics.fmean(bool(row[action]["success"]) for row in rows)
            for action in ("hard", "soft")
        },
        "rule_adherence_rate": {
            action: statistics.fmean(bool(row[action]["rule_adherent"]) for row in rows)
            for action in ("hard", "soft")
        },
        "delta_hard_minus_soft": deltas,
    }
    for key, value in preferences.items():
        result[f"{key}_preference"] = value
    return result


def materiality_summary(rows: Sequence[dict[str, object]]) -> dict[str, int]:
    """Count outcome changes at pre-existing physical/evaluation boundaries."""
    def differs(row: dict, key: str) -> bool:
        return bool(row["hard"][key]) != bool(row["soft"][key])

    def crosses(row: dict, key: str, boundary: float) -> bool:
        hard_above = float(row["hard"][key]) >= boundary
        soft_above = float(row["soft"][key]) >= boundary
        return hard_above != soft_above

    return {
        "collision_outcome_diff": sum(differs(row, "collision") for row in rows),
        "hard_collision_rescue": sum(
            not bool(row["hard"]["collision"]) and bool(row["soft"]["collision"])
            for row in rows
        ),
        "soft_collision_rescue": sum(
            bool(row["hard"]["collision"]) and not bool(row["soft"]["collision"])
            for row in rows
        ),
        "separation_6m_crossing": sum(
            crosses(row, "future_min_separation", SPEC.d_safe) for row in rows
        ),
        "hard_only_above_6m": sum(
            float(row["hard"]["future_min_separation"]) >= SPEC.d_safe
            and float(row["soft"]["future_min_separation"]) < SPEC.d_safe
            for row in rows
        ),
        "soft_only_above_6m": sum(
            float(row["soft"]["future_min_separation"]) >= SPEC.d_safe
            and float(row["hard"]["future_min_separation"]) < SPEC.d_safe
            for row in rows
        ),
        "passing_boundary_crossing": sum(
            crosses(row, "passing_margin_deg", 0.0) for row in rows
        ),
        "hard_only_correct_passing": sum(
            float(row["hard"]["passing_margin_deg"]) >= 0.0
            and float(row["soft"]["passing_margin_deg"]) < 0.0
            for row in rows
        ),
        "soft_only_correct_passing": sum(
            float(row["soft"]["passing_margin_deg"]) >= 0.0
            and float(row["hard"]["passing_margin_deg"]) < 0.0
            for row in rows
        ),
        "rule_adherence_diff": sum(differs(row, "rule_adherent") for row in rows),
        "success_diff": sum(differs(row, "success") for row in rows),
    }


def _group_summaries(rows: Sequence[dict], key: str) -> dict[str, dict]:
    return {
        str(value): summarize_pairs([row for row in rows if row[key] == value])
        for value in sorted({row[key] for row in rows}, key=str)
    }


def scenario_consistency(rows: Sequence[dict], preference: str) -> dict[str, int]:
    grouped: dict[int, list[str]] = defaultdict(list)
    for row in rows:
        grouped[int(row["scenario_seed"])].append(row["preferences"][preference])
    counts = Counter()
    for values in grouped.values():
        non_ties = {value for value in values if value != "tie"}
        if not non_ties:
            counts["all_tie"] += 1
        elif non_ties == {"hard"}:
            counts["hard_only"] += 1
        elif non_ties == {"soft"}:
            counts["soft_only"] += 1
        else:
            counts["mixed"] += 1
    return {
        name: int(counts.get(name, 0))
        for name in ("hard_only", "soft_only", "mixed", "all_tie")
    }


def _markdown_table(summary: dict) -> list[str]:
    lines = [
        "| Slice | n | Collision H/S | Success H/S | Adherence H/S | Return pref H/S/T | Safety pref H/S/T | median Δreturn | median Δmin-sep |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in summary.items():
        ret = item.get("return_preference", {})
        safety = item.get("safety_preference", {})
        lines.append(
            f"| {name} | {item['count']} | "
            f"{item['collision_rate']['hard']:.3f}/{item['collision_rate']['soft']:.3f} | "
            f"{item['success_rate']['hard']:.3f}/{item['success_rate']['soft']:.3f} | "
            f"{item['rule_adherence_rate']['hard']:.3f}/{item['rule_adherence_rate']['soft']:.3f} | "
            f"{ret.get('hard', 0)}/{ret.get('soft', 0)}/{ret.get('tie', 0)} | "
            f"{safety.get('hard', 0)}/{safety.get('soft', 0)}/{safety.get('tie', 0)} | "
            f"{item['delta_hard_minus_soft']['discounted_team_return']['median']:.3f} | "
            f"{item['delta_hard_minus_soft']['future_min_separation']['median']:.3f} |"
        )
    return lines


def run_audit(
    *,
    checkpoint_root: Path,
    config_path: Path,
    output_dir: Path,
    seeds: Sequence[int],
    per_cell: int,
    item_offset: int,
    difficulties: Sequence[float],
    orientations: Sequence[str],
) -> dict[str, object]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    specs = checkpoint_specs(checkpoint_root, methods=("SETLOSS",), seeds=seeds)
    grid = offline_scenario_grid(
        800_000,
        per_cell=per_cell,
        item_offset=item_offset,
        difficulties=difficulties,
        encounters=DEFAULT_ENCOUNTERS,
        orientations=orientations,
    )
    rows: list[dict] = []
    missing: list[dict] = []
    for spec in specs:
        algo = _load_actor(spec, config)
        for index, scenario_spec in enumerate(grid, start=1):
            scenario = generate_offline_scenario(
                scenario_spec.encounter,
                scenario_spec.difficulty,
                scenario_spec.scenario_seed,
                orientation=scenario_spec.orientation,
            )
            result = evaluate_scenario(spec, algo, config, scenario)
            identity = {
                "scenario_seed": int(scenario_spec.scenario_seed),
                "difficulty": float(scenario_spec.difficulty),
                "orientation": scenario_spec.orientation,
                "requested_encounter": scenario_spec.encounter,
                **realised_geometry(scenario),
            }
            if result is None:
                missing.append({"train_seed": int(spec.seed), **identity})
            else:
                rows.append({**identity, **result})
            if index % max(1, len(grid) // 4) == 0 or index == len(grid):
                print(f"SETLOSS seed={spec.seed}: {index}/{len(grid)} scenarios", flush=True)

    overall = summarize_pairs(rows)
    by_encounter = _group_summaries(rows, "encounter")
    by_difficulty = _group_summaries(rows, "difficulty")
    by_orientation = _group_summaries(rows, "orientation")
    by_train_seed = _group_summaries(rows, "train_seed")
    report = {
        "identity": {
            "method": "SETLOSS",
            "seeds": [int(seed) for seed in seeds],
            "checkpoint_sha256": {
                str(spec.seed): _sha256(spec.checkpoint) for spec in specs
            },
            "config": str(config_path.resolve()),
            "config_sha256": _sha256(config_path),
            "continuation": "deterministic frozen greedy policy",
            "forced_steps": 1,
            "scenario_domain": 800_000,
            "item_offset": int(item_offset),
            "per_cell": int(per_cell),
            "difficulties": [float(value) for value in difficulties],
            "orientations": list(orientations),
            "encounters": list(DEFAULT_ENCOUNTERS),
        },
        "sampled_pairs": len(rows),
        "scenarios_without_ambiguous_active_state": len(missing),
        "overall": overall,
        "material_outcome_changes": materiality_summary(rows),
        "by_encounter": by_encounter,
        "by_difficulty": by_difficulty,
        "by_orientation": by_orientation,
        "by_train_seed": by_train_seed,
        "scenario_consistency": {
            key: scenario_consistency(rows, key)
            for key in ("return", "safety", "rule_adherence", "success", "passing_margin")
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in (
        ("paired_states.json", rows),
        ("missing_states.json", missing),
        ("audit_report.json", report),
    ):
        destination = output_dir / name
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(destination)

    markdown = [
        "# Policy-Conditioned SETLOSS Refinement Audit",
        "",
        "No training or scorer fitting was performed. Each pair forces SOFT_STBD or HARD_STBD for one step, then restores the same frozen greedy SETLOSS policy for every vessel.",
        "",
        f"Paired states: **{len(rows)}**. Scenarios with no ambiguous active state: **{len(missing)}**.",
        "",
        "Positive deltas mean HARD_STBD minus SOFT_STBD. Preference counts are descriptive and are not a predeclared pass/fail gate.",
        "",
        "## Overall and encounter slices",
        "",
        *_markdown_table({"overall": overall, **by_encounter}),
        "",
        "## Stability across frozen policy seeds",
        "",
        "Counts group the same scenario geometry across checkpoints. `mixed` means at least one checkpoint preferred each direction; active decision states can occur at different timesteps, so this is scenario-level rather than identical-state stability.",
        "",
        "| Metric | Hard only | Soft only | Mixed | All tie |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, values in report["scenario_consistency"].items():
        markdown.append(
            f"| {key} | {values['hard_only']} | {values['soft_only']} | {values['mixed']} | {values['all_tie']} |"
        )
    material = report["material_outcome_changes"]
    markdown.extend(
        [
            "",
            "## Material outcome changes",
            "",
            f"- Collision outcome differs: {material['collision_outcome_diff']} "
            f"(HARD rescue {material['hard_collision_rescue']}, SOFT rescue {material['soft_collision_rescue']}).",
            f"- Existing 6 m separation boundary crossed: {material['separation_6m_crossing']} "
            f"(HARD only safe {material['hard_only_above_6m']}, SOFT only safe {material['soft_only_above_6m']}).",
            f"- Passing boundary crossed: {material['passing_boundary_crossing']} "
            f"(HARD only correct {material['hard_only_correct_passing']}, SOFT only correct {material['soft_only_correct_passing']}).",
            f"- Rule-adherence outcome differs: {material['rule_adherence_diff']}; success outcome differs: {material['success_diff']}.",
        ]
    )
    markdown.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "This audit estimates checkpoint-conditioned one-step action effects only. It does not establish novelty, a universal refinement rule, or an online-training gate. The deterministic environment makes repeated greedy continuations identical; uncertainty is therefore assessed through scenario and checkpoint variation.",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return report


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint-root", type=Path, default=ROOT / "results/setloss_confirm5"
    )
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/setloss_confirm5.yaml"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/policy_conditioned_refinement"
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--per-cell", type=int, default=10)
    parser.add_argument("--item-offset", type=int, default=500)
    parser.add_argument(
        "--difficulties", nargs="+", type=float, default=list(DEFAULT_DIFFICULTIES)
    )
    parser.add_argument(
        "--orientations", nargs="+", choices=DEFAULT_ORIENTATIONS, default=list(DEFAULT_ORIENTATIONS)
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.per_cell <= 0:
        parser.error("--per-cell must be positive")
    if any(value < 0.0 or value > 1.0 for value in args.difficulties):
        parser.error("difficulties must be in [0, 1]")
    report = run_audit(
        checkpoint_root=args.checkpoint_root,
        config_path=args.config,
        output_dir=args.output,
        seeds=args.seeds,
        per_cell=args.per_cell,
        item_offset=args.item_offset,
        difficulties=args.difficulties,
        orientations=args.orientations,
    )
    print(json.dumps({"sampled_pairs": report["sampled_pairs"], "overall": report["overall"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
