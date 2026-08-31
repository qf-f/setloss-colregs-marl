"""One runner for MAPPO, matched reward shaping, and EG-MAPPO."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import yaml

from egmappo.algo.eg_loss import beta_schedule
from egmappo.algo.egv3_guidance import annealed_kappa, delayed_constant_kappa
from egmappo.algo.mappo import MAPPO, collect_rollout
from egmappo.env.colregs import EncounterType
from egmappo.env.multiship_env import MultiShipEnv
from egmappo.eval.evaluator import evaluate_policy
from egmappo.expert.rule_expert import RuleExpert


METHOD_FLAGS = {
    "MAPPO": {
        "use_rs": False, "use_eg": False, "use_egv3": False, "use_set_loss": False,
    },
    "RS": {
        "use_rs": True, "use_eg": False, "use_egv3": False, "use_set_loss": False,
    },
    "EG": {
        "use_rs": False, "use_eg": True, "use_egv3": False, "use_set_loss": False,
    },
    "EGV3": {
        "use_rs": False, "use_eg": False, "use_egv3": True, "use_set_loss": False,
    },
    "SETLOSS": {
        "use_rs": False, "use_eg": False, "use_egv3": False, "use_set_loss": True,
    },
    "SHIELD": {
        "use_rs": False, "use_eg": False, "use_egv3": False, "use_set_loss": False,
        "use_shield": True,
    },
    "SHIELD_DISTILL": {
        "use_rs": False, "use_eg": False, "use_egv3": False, "use_set_loss": True,
        "use_shield": True,
    },
    "SHIELD_DISTILL_PROJECTED": {
        "use_rs": False, "use_eg": False, "use_egv3": False, "use_set_loss": True,
        "use_shield": True, "project_set_loss": True,
    },
    "SHIELD_DISTILL_OUTCOME_PROJECTED": {
        "use_rs": False, "use_eg": False, "use_egv3": False, "use_set_loss": True,
        "use_shield": True, "project_set_loss": True,
        "outcome_gate_set_loss": True, "delayed_projected_set_loss": True,
    },
}
TRAIN_SCENARIO_BASE = 1_000_000
TRAIN_SCENARIO_RUN_STRIDE = 100_000
TRAIN_SCENARIO_ITERATION_STRIDE = 1_000


def training_scenario_seed(run_seed: int, iteration: int) -> int:
    return (
        TRAIN_SCENARIO_BASE
        + int(run_seed) * TRAIN_SCENARIO_RUN_STRIDE
        + int(iteration) * TRAIN_SCENARIO_ITERATION_STRIDE
    )


def normalized_auc(points: list[tuple[int, float]]) -> float:
    if len(points) < 2 or points[-1][0] <= points[0][0]:
        return 0.0
    x = np.asarray([point[0] for point in points], dtype=np.float64)
    y = np.asarray([point[1] for point in points], dtype=np.float64)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy>=2 renamed trapz
    return float(trapezoid(y, x) / (x[-1] - x[0]))


def _git_commit(project_root: Path) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=project_root.parent, text=True
    ).strip()


def _git_status(project_root: Path) -> list[str]:
    output = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=project_root.parent, text=True
    )
    return [line for line in output.splitlines() if line]


def _state_dict_sha256(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        contiguous = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(str(tuple(contiguous.shape)).encode("ascii"))
        digest.update(contiguous.numpy().tobytes())
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _runtime_manifest(device: str) -> dict[str, object]:
    return {
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_cuda_version": torch.version.cuda,
    }


def _environment(config: dict) -> MultiShipEnv:
    env = config["environment"]
    reward = env["reward"]
    return MultiShipEnv(
        n_ships=env["n_ships"],
        max_steps=env["max_steps"],
        dt=env["dt"],
        r_max=env["r_max"],
        yaw_time_constant=env["yaw_time_constant"],
        safety_radius=env["safety_radius"],
        goal_radius=env["goal_radius"],
        goal_reward=reward["goal"],
        progress_coef=reward["progress"],
        collision_penalty=reward["collision"],
        time_cost=reward["time"],
        control_cost=reward["control"],
        risk_penalty_lambda=env.get("risk_penalty_lambda", 0.0),
        initial_distance_scale=env.get("initial_distance_scale", 1.0),
    )


def build_rule_expert(config: dict, n_neighbors: int) -> RuleExpert:
    configured = config["expert"].get("supervised_encounters")
    supervised = None if configured is None else tuple(EncounterType(value) for value in configured)
    return RuleExpert(
        n_neighbors=n_neighbors,
        supervised_encounters=supervised,
        magnitude_mode=config["expert"].get("magnitude_mode", "fixed"),
        risk_gate=config["expert"].get("risk_gate", "legacy"),
        overtaking_allowed_set=config["expert"].get("set_overtaking_allowed", False),
        overtaking_allowed_actions=(
            tuple(config["expert"]["set_overtaking_actions"])
            if config["expert"].get("set_overtaking_actions") is not None
            else None
        ),
        shield_d=config["expert"].get("shield", {}).get("d_shield", 14.0),
        shield_tcpa=config["expert"].get("shield", {}).get("tcpa_shield", 40.0),
        shield_d_hard=config["expert"].get("shield", {}).get("d_hard", 6.0),
        shield_tcpa_hard=config["expert"].get("shield", {}).get("tcpa_hard", 30.0),
        overtaking_commit_steps=config["expert"].get("shield", {}).get("overtaking_commit_steps", 0),
        overtaking_commit_min_deg=config["expert"].get("shield", {}).get("overtaking_commit_min_deg", 0.0),
    )


def evaluation_environment_kwargs(env: MultiShipEnv) -> dict:
    return {
        "goal_radius": env.goal_radius,
        "max_steps": env.max_steps,
        "initial_distance_scale": env.initial_distance_scale,
    }


def _checkpoint_path(output_dir: Path, method: str, seed: int, iteration: int) -> Path:
    return output_dir / f"{method.lower()}_seed{seed}_iter{iteration:04d}.pt"


def run_experiment(
    *,
    method: str,
    seed: int,
    config_path: Path,
    output_dir: Path,
    device: str = "cpu",
    iterations_override: int | None = None,
    checkpoint_iterations: list[int] | None = None,
    audit_gradient_scale: bool = False,
    eg_gradient_cap_kappa_override: float | None = None,
    egv3_kappa0_override: float | None = None,
    risk_penalty_lambda_override: float | None = None,
) -> dict:
    method = method.upper()
    if method not in METHOD_FLAGS:
        raise ValueError(f"method must be one of {sorted(METHOD_FLAGS)}")
    config_bytes = config_path.read_bytes()
    config = yaml.safe_load(config_bytes)
    if risk_penalty_lambda_override is not None:
        config["environment"]["risk_penalty_lambda"] = float(
            risk_penalty_lambda_override
        )
    if seed not in config["experiment"]["train_seeds"]:
        raise ValueError("seed is not in the frozen pilot run seed set")
    eval_seeds = config["experiment"]["eval_scenario_seeds"]
    if any(value >= TRAIN_SCENARIO_BASE for value in eval_seeds):
        raise ValueError("held-out evaluation seeds overlap the reserved training domain")

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    project_root = config_path.parent.parent
    git_commit = _git_commit(project_root)
    git_status = _git_status(project_root)
    env = _environment(config)
    algorithm = config["algorithm"]
    algo = MAPPO(
        obs_dim=env.observation_space(env.possible_agents[0]).shape[0],
        n_agents=env.n_ships,
        learning_rate=algorithm["learning_rate"],
        clip_epsilon=algorithm["clip_epsilon"],
        entropy_coef=algorithm["entropy_coef"],
        value_coef=algorithm["value_coef"],
        epochs=algorithm["epochs"],
        minibatches=algorithm["minibatches"],
        device=device,
    )
    initial_actor_sha256 = _state_dict_sha256(algo.actor)
    flags = METHOD_FLAGS[method]
    # C6: the expert is always instantiated so that MAPPO gets a coverage/agreement
    # control series. For MAPPO it is logging-only: nothing enters the batch or the
    # reward, so the optimiser sees byte-identical inputs to an expert-free run.
    expert = build_rule_expert(config, n_neighbors=env.n_ships - 1)
    log_expert_only = not any(flags.values())
    iterations = int(iterations_override if iterations_override is not None else config["pilot"]["iterations"])
    rollout_steps = algorithm["rollout_steps"]
    eval_interval = config["pilot"]["eval_interval"]
    checkpoint_iteration_set = {int(item) for item in checkpoint_iterations or []}
    if flags["use_egv3"]:
        checkpoint_iteration_set.update(range(eval_interval, iterations + 1, eval_interval))
        checkpoint_iteration_set.add(iterations)
    configured_kappa = config["expert"].get("gradient_cap_kappa")
    eg_gradient_cap_kappa = (
        eg_gradient_cap_kappa_override
        if eg_gradient_cap_kappa_override is not None
        else configured_kappa
    )
    if not (flags["use_eg"] or flags["use_set_loss"]) or flags.get(
        "project_set_loss", False
    ):
        eg_gradient_cap_kappa = None
    configured_egv3_kappa0 = config["expert"].get("egv3_kappa0")
    egv3_kappa0 = (
        egv3_kappa0_override
        if egv3_kappa0_override is not None
        else configured_egv3_kappa0
    )
    if flags["use_egv3"] and egv3_kappa0 is None:
        raise ValueError("EGV3 requires expert.egv3_kappa0")
    if not flags["use_egv3"]:
        egv3_kappa0 = None
    delayed_projected_set_loss = flags.get("delayed_projected_set_loss", False)
    projected_set_kappa_key = (
        "projected_set_kappa" if delayed_projected_set_loss else "projected_set_kappa0"
    )
    configured_projected_set_kappa0 = config["expert"].get(projected_set_kappa_key)
    projected_set_kappa0 = (
        float(configured_projected_set_kappa0)
        if configured_projected_set_kappa0 is not None
        else None
    )
    if flags.get("project_set_loss", False) and projected_set_kappa0 is None:
        raise ValueError(
            f"projected shield distillation requires expert.{projected_set_kappa_key}"
        )
    if not flags.get("project_set_loss", False):
        projected_set_kappa0 = None
    projected_set_warmup_frac = (
        float(config["expert"].get("projected_set_warmup_frac", 0.0))
        if delayed_projected_set_loss
        else None
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    curve = []
    auc_points = [(0, 0.0)]
    cumulative_steps = 0
    for iteration in range(iterations):
        batch, rollout = collect_rollout(
            env,
            algo,
            rollout_steps=rollout_steps,
            seed_start=training_scenario_seed(seed, iteration),
            gamma=algorithm["gamma"],
            gae_lambda=algorithm["gae_lambda"],
            expert=expert,
            use_rs=flags["use_rs"],
            use_eg=flags["use_eg"] or flags["use_egv3"],
            use_set_loss=flags["use_set_loss"],
            use_shield=flags.get("use_shield", False),
            outcome_gate_set_loss=flags.get("outcome_gate_set_loss", False),
            rs_lambda=config["expert"]["lambda"],
            log_expert_only=log_expert_only,
        )
        cumulative_steps += int(rollout["env_steps"])
        beta_t = (
            beta_schedule(
                iteration * rollout_steps,
                total=iterations * rollout_steps,
                cover_frac=config["expert"]["cover_frac"],
                beta0=config["expert"]["beta0"],
            )
            if flags["use_eg"]
            or (flags["use_set_loss"] and not flags.get("project_set_loss", False))
            else 0.0
        )
        egv3_kappa_t = (
            annealed_kappa(
                iteration * rollout_steps,
                total=iterations * rollout_steps,
                cover_frac=config["expert"]["cover_frac"],
                kappa0=float(egv3_kappa0),
            )
            if flags["use_egv3"]
            else 0.0
        )
        if not flags.get("project_set_loss", False):
            projected_set_kappa_t = 0.0
        elif delayed_projected_set_loss:
            projected_set_kappa_t = delayed_constant_kappa(
                iteration * rollout_steps,
                total=iterations * rollout_steps,
                warmup_frac=float(projected_set_warmup_frac),
                kappa=float(projected_set_kappa0),
            )
        else:
            projected_set_kappa_t = annealed_kappa(
                iteration * rollout_steps,
                total=iterations * rollout_steps,
                cover_frac=config["expert"]["cover_frac"],
                kappa0=float(projected_set_kappa0),
            )
        update = algo.update(
            batch,
            use_eg=flags["use_eg"],
            use_egv3=flags["use_egv3"],
            use_set_loss=flags["use_set_loss"],
            project_set_loss=flags.get("project_set_loss", False),
            beta_t=beta_t,
            audit_gradient_scale=audit_gradient_scale,
            eg_gradient_cap_kappa=eg_gradient_cap_kappa,
            egv3_kappa_t=egv3_kappa_t,
            projected_set_kappa_t=projected_set_kappa_t,
        )
        if flags["use_egv3"]:
            update["egv3_guidance"].update(
                {
                    "kappa0": float(egv3_kappa0),
                    "schedule": (
                        egv3_kappa_t / float(egv3_kappa0)
                        if float(egv3_kappa0) > 0.0
                        else 0.0
                    ),
                }
            )
        if flags.get("project_set_loss", False):
            schedule_metadata = {
                "schedule": (
                    projected_set_kappa_t / float(projected_set_kappa0)
                    if float(projected_set_kappa0) > 0.0
                    else 0.0
                ),
                "schedule_type": (
                    "delayed_constant" if delayed_projected_set_loss else "annealed"
                ),
            }
            if delayed_projected_set_loss:
                schedule_metadata.update(
                    {
                        "kappa": float(projected_set_kappa0),
                        "warmup_frac": float(projected_set_warmup_frac),
                    }
                )
            else:
                schedule_metadata["kappa0"] = float(projected_set_kappa0)
            update["shield_distill_guidance"].update(schedule_metadata)
        point = {"iteration": iteration, **rollout, "env_steps": cumulative_steps, **update}
        if (iteration + 1) % eval_interval == 0 or iteration == iterations - 1:
            evaluation = evaluate_policy(
                algo,
                eval_seeds,
                env.n_ships,
                **evaluation_environment_kwargs(env),
                expert=expert if flags.get("use_shield", False) else None,
                use_shield=flags.get("use_shield", False),
                )
            point["evaluation"] = evaluation
            auc_points.append((cumulative_steps, evaluation["success_rate"]))
            print(
                f"{method} seed={seed} iteration={iteration + 1}/{iterations} "
                f"success={evaluation['success_rate']:.3f} "
                f"agreement={point['agreement']:.3f} "
                f"collision={evaluation['collision_rate']:.3f} "
                f"compliance={evaluation['compliance_mean']:.3f}",
                flush=True,
            )
        if (iteration + 1) in checkpoint_iteration_set:
            torch.save(
                {
                    "actor": algo.actor.state_dict(),
                    "critic": algo.critic.state_dict(),
                    "method": method,
                    "seed": seed,
                    "iteration": iteration + 1,
                    "env_steps": cumulative_steps,
                },
                _checkpoint_path(output_dir, method, seed, iteration + 1),
            )
        curve.append(point)

    final_evaluation = curve[-1]["evaluation"]
    stem = f"{method.lower()}_seed{seed}"
    final_checkpoint_path = output_dir / f"{stem}.pt"
    torch.save(
        {
            "actor": algo.actor.state_dict(),
            "critic": algo.critic.state_dict(),
            "method": method,
            "seed": seed,
        },
        final_checkpoint_path,
    )
    result = {
        "method": method,
        "seed": seed,
        "flags": flags,
        "metrics": {
            "auc": normalized_auc(auc_points),
            "collision_rate": final_evaluation["collision_rate"],
            "success_rate": final_evaluation["success_rate"],
            "compliance_mean": final_evaluation["compliance_mean"],
        },
        "final_evaluation": final_evaluation,
        "curve": curve,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "git_commit": git_commit,
        "source": {
            "git_commit": git_commit,
            "git_dirty": bool(git_status),
            "git_status": git_status,
        },
        "runtime": _runtime_manifest(device),
        "run_options": {
            "device": str(device),
            "iterations_override": iterations_override,
            "checkpoint_iterations_requested": (
                [int(item) for item in checkpoint_iterations]
                if checkpoint_iterations is not None
                else None
            ),
            "audit_gradient_scale": bool(audit_gradient_scale),
            "eg_gradient_cap_kappa_override": eg_gradient_cap_kappa_override,
            "egv3_kappa0_override": egv3_kappa0_override,
            "risk_penalty_lambda_override": risk_penalty_lambda_override,
        },
        "initial_actor_sha256": initial_actor_sha256,
        "final_actor_sha256": _state_dict_sha256(algo.actor),
        "final_checkpoint_sha256": _file_sha256(final_checkpoint_path),
        "train_run_seed": seed,
        "eval_scenario_seeds": eval_seeds,
        "eg_gradient_cap_kappa": eg_gradient_cap_kappa,
        "egv3_kappa0": egv3_kappa0,
        "projected_set_kappa0": (
            None if delayed_projected_set_loss else projected_set_kappa0
        ),
        "projected_set_kappa": (
            projected_set_kappa0 if delayed_projected_set_loss else None
        ),
        "projected_set_warmup_frac": projected_set_warmup_frac,
        "expert_magnitude_mode": expert.magnitude_mode,
        "expert_risk_gate": expert.risk_gate,
        "risk_penalty_lambda": env.risk_penalty_lambda,
        "method_identity": {
            "runner_methods": sorted(METHOD_FLAGS),
            "flag_keys": sorted(flags),
            "log_expert_only": bool(log_expert_only),
            "set_label_source": (
                "shield_admissible"
                if flags.get("use_shield", False) and flags["use_set_loss"]
                else "expert_allowed_actions" if flags["use_set_loss"] else None
            ),
            "set_label_gate": (
                "shield_intervention_from_successful_collision_free_episode"
                if flags.get("outcome_gate_set_loss", False)
                else None
            ),
        },
    }
    if checkpoint_iteration_set:
        result["checkpoint_iterations"] = sorted(checkpoint_iteration_set)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{stem}.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    with (output_dir / f"{stem}_curve.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "iteration", "env_steps", "mean_reward", "coverage", "agreement",
                "guidance_weight_mean", "beta",
                "set_allowed_mass", "set_outside_mass", "set_abstain_rate",
                "set_head_on_coverage", "set_crossing_coverage", "set_overtaking_coverage",
                "shield_set_coverage", "shield_intervention_rate",
                "successful_intervention_rate", "distill_set_coverage",
                "kappa", "cap_scale_median", "cap_raw_ratio_median", "cap_raw_ratio_p90",
                "cap_post_ratio_median", "cap_post_ratio_p90", "cap_cosine_median",
                "cap_effective_ratio_median", "cap_active_fraction",
                "egv3_kappa_t", "egv3_schedule", "egv3_raw_ratio_median",
                "egv3_projected_ratio_median", "egv3_post_ratio_median",
                "egv3_post_dot_median", "egv3_actor_grad_pre_clip_median",
                "egv3_actor_grad_post_clip_median", "egv3_projection_fraction",
                "shield_distill_kappa_t", "shield_distill_schedule",
                "shield_distill_raw_ratio_median", "shield_distill_projected_ratio_median",
                "shield_distill_post_ratio_median", "shield_distill_post_dot_median",
                "shield_distill_projection_fraction",
                "approx_kl", "clip_fraction", "eval_success", "eval_collision", "eval_compliance",
            ],
        )
        writer.writeheader()
        for point in curve:
            evaluation = point.get("evaluation", {})
            cap = point.get("gradient_cap", {})
            egv3 = point.get("egv3_guidance", {})
            shield_distill = point.get("shield_distill_guidance", {})
            set_coverage = point.get("set_coverage_by_encounter", {})
            writer.writerow(
                {
                    "iteration": point["iteration"],
                    "env_steps": point["env_steps"],
                    "mean_reward": point.get("mean_reward", ""),
                    "coverage": point.get("coverage", ""),
                    "agreement": point.get("agreement", ""),
                    "guidance_weight_mean": point.get("guidance_weight_mean", ""),
                    "beta": point.get("beta", ""),
                    "set_allowed_mass": point.get("set_allowed_mass", ""),
                    "set_outside_mass": point.get("set_outside_mass", ""),
                    "set_abstain_rate": point.get("set_abstain_rate", ""),
                    "set_head_on_coverage": set_coverage.get("head_on", ""),
                    "set_crossing_coverage": set_coverage.get("crossing", ""),
                    "set_overtaking_coverage": set_coverage.get("overtaking", ""),
                    "shield_set_coverage": point.get("shield_set_coverage", ""),
                    "shield_intervention_rate": point.get("shield_intervention_rate", ""),
                    "successful_intervention_rate": point.get(
                        "successful_intervention_rate", ""
                    ),
                    "distill_set_coverage": point.get("distill_set_coverage", ""),
                    "kappa": cap.get("kappa", ""),
                    "cap_scale_median": cap.get("scale", {}).get("median", ""),
                    "cap_raw_ratio_median": cap.get("raw_ratio", {}).get("median", ""),
                    "cap_raw_ratio_p90": cap.get("raw_ratio", {}).get("p90", ""),
                    "cap_post_ratio_median": cap.get("post_ratio", {}).get("median", ""),
                    "cap_post_ratio_p90": cap.get("post_ratio", {}).get("p90", ""),
                    "cap_cosine_median": cap.get("cosine", {}).get("median", ""),
                    "cap_effective_ratio_median": cap.get("effective_ratio", {}).get("median", ""),
                    "cap_active_fraction": cap.get("cap_active_fraction", ""),
                    "egv3_kappa_t": egv3.get("kappa_t", ""),
                    "egv3_schedule": egv3.get("schedule", ""),
                    "egv3_raw_ratio_median": egv3.get("raw_ratio", {}).get("median", ""),
                    "egv3_projected_ratio_median": egv3.get("projected_ratio", {}).get("median", ""),
                    "egv3_post_ratio_median": egv3.get("post_ratio", {}).get("median", ""),
                    "egv3_post_dot_median": egv3.get("post_dot", {}).get("median", ""),
                    "egv3_actor_grad_pre_clip_median": egv3.get(
                        "actor_grad_norm_pre_clip", {}
                    ).get("median", ""),
                    "egv3_actor_grad_post_clip_median": egv3.get(
                        "actor_grad_norm_post_clip", {}
                    ).get("median", ""),
                    "egv3_projection_fraction": egv3.get("projection_fraction", ""),
                    "shield_distill_kappa_t": shield_distill.get("kappa_t", ""),
                    "shield_distill_schedule": shield_distill.get("schedule", ""),
                    "shield_distill_raw_ratio_median": shield_distill.get(
                        "raw_ratio", {}
                    ).get("median", ""),
                    "shield_distill_projected_ratio_median": shield_distill.get(
                        "projected_ratio", {}
                    ).get("median", ""),
                    "shield_distill_post_ratio_median": shield_distill.get(
                        "post_ratio", {}
                    ).get("median", ""),
                    "shield_distill_post_dot_median": shield_distill.get(
                        "post_dot", {}
                    ).get("median", ""),
                    "shield_distill_projection_fraction": shield_distill.get(
                        "projection_fraction", ""
                    ),
                    "approx_kl": point.get("approx_kl", ""),
                    "clip_fraction": point.get("clip_fraction", ""),
                    "eval_success": evaluation.get("success_rate", ""),
                    "eval_collision": evaluation.get("collision_rate", ""),
                    "eval_compliance": evaluation.get("compliance_mean", ""),
                }
            )
    return result
