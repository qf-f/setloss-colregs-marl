from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest
import torch
import yaml

from egmappo.algo.mappo import MAPPO, RolloutBatch
from egmappo.env.colregs import EncounterType
from egmappo.train import runner
from egmappo.train.runner import normalized_auc, training_scenario_seed
from scripts.run import ALLOWED_METHODS, ALLOWED_RUN_SEEDS


def test_training_scenario_seed_domain_cannot_overlap_held_out_domain():
    training = {
        training_scenario_seed(run_seed, iteration)
        for run_seed in (11, 12, 13)
        for iteration in range(50)
    }
    assert training.isdisjoint(range(2000, 2010))
    assert min(training) >= 1_000_000


def test_runner_builds_graded_cpa_expert_without_a_floor_parameter():
    expert = runner.build_rule_expert(
        {"expert": {"risk_gate": "graded_cpa", "magnitude_mode": "encounter"}},
        n_neighbors=1,
    )
    assert expert.risk_gate == "graded_cpa"
    assert not hasattr(expert, "risk_weight_floor")


def test_runner_enables_overtaking_allowed_set_from_expert_config():
    expert = runner.build_rule_expert(
        {"expert": {"set_overtaking_allowed": True}},
        n_neighbors=1,
    )
    assert expert.overtaking_allowed_set is True


def test_cli_allows_only_dev_and_frozen_formal_run_seeds():
    assert ALLOWED_RUN_SEEDS == (
        11, 12, 13,
        21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
        31, 32, 33,
        41, 42, 43, 44, 45,
    )


def test_egv3_is_a_distinct_method_channel():
    assert runner.METHOD_FLAGS["EGV3"] == {
        "use_rs": False,
        "use_eg": False,
        "use_egv3": True,
        "use_set_loss": False,
    }
    assert runner.METHOD_FLAGS["EG"] == {
        "use_rs": False,
        "use_eg": True,
        "use_egv3": False,
        "use_set_loss": False,
    }


def test_setloss_is_a_distinct_method_channel_and_cli_choice():
    assert runner.METHOD_FLAGS["SETLOSS"] == {
        "use_rs": False,
        "use_eg": False,
        "use_egv3": False,
        "use_set_loss": True,
    }
    assert "SETLOSS" in ALLOWED_METHODS


def test_shield_distill_combines_runtime_shield_with_set_loss():
    assert runner.METHOD_FLAGS["SHIELD_DISTILL"] == {
        "use_rs": False,
        "use_eg": False,
        "use_egv3": False,
        "use_set_loss": True,
        "use_shield": True,
    }
    assert "SHIELD_DISTILL" in ALLOWED_METHODS


def test_projected_shield_distill_is_a_distinct_method_channel():
    assert runner.METHOD_FLAGS["SHIELD_DISTILL_PROJECTED"] == {
        "use_rs": False,
        "use_eg": False,
        "use_egv3": False,
        "use_set_loss": True,
        "use_shield": True,
        "project_set_loss": True,
    }
    assert "SHIELD_DISTILL_PROJECTED" in ALLOWED_METHODS


def test_outcome_projected_shield_distill_is_an_isolated_method_channel():
    assert runner.METHOD_FLAGS["SHIELD_DISTILL_OUTCOME_PROJECTED"] == {
        "use_rs": False,
        "use_eg": False,
        "use_egv3": False,
        "use_set_loss": True,
        "use_shield": True,
        "project_set_loss": True,
        "outcome_gate_set_loss": True,
        "delayed_projected_set_loss": True,
    }
    assert "SHIELD_DISTILL_OUTCOME_PROJECTED" in ALLOWED_METHODS


def test_shield_distill_config_changes_only_distillation_and_method_metadata():
    root = Path(__file__).resolve().parents[1]
    v31 = yaml.safe_load(
        (root / "configs" / "shieldrl_v31.yaml").read_text(encoding="utf-8")
    )
    v32 = yaml.safe_load(
        (root / "configs" / "shieldrl_v32_distill.yaml").read_text(encoding="utf-8")
    )

    expected = deepcopy(v31)
    expected["expert"].update(
        {"beta0": 0.5, "cover_frac": 0.6, "gradient_cap_kappa": 0.025}
    )
    expected["experiment"]["confirmation_methods"] = ["SHIELD_DISTILL"]
    assert v32 == expected


def test_projected_shield_distill_config_changes_only_projection_schedule():
    root = Path(__file__).resolve().parents[1]
    v31 = yaml.safe_load(
        (root / "configs" / "shieldrl_v31.yaml").read_text(encoding="utf-8")
    )
    projected = yaml.safe_load(
        (root / "configs" / "shieldrl_v32_projected.yaml").read_text(encoding="utf-8")
    )

    expected = deepcopy(v31)
    expected["expert"].update(
        {"cover_frac": 0.6, "projected_set_kappa0": 0.0125}
    )
    expected["experiment"]["confirmation_methods"] = ["SHIELD_DISTILL_PROJECTED"]
    assert projected == expected


def test_outcome_projected_config_replaces_decay_with_gate_and_warmup():
    root = Path(__file__).resolve().parents[1]
    projected = yaml.safe_load(
        (root / "configs" / "shieldrl_v32_projected.yaml").read_text(encoding="utf-8")
    )
    gated = yaml.safe_load(
        (root / "configs" / "shieldrl_v33_outcome_projected.yaml").read_text(
            encoding="utf-8"
        )
    )

    expected = deepcopy(projected)
    expected["expert"].pop("projected_set_kappa0")
    expected["expert"].pop("cover_frac")
    expected["expert"].update(
        {"projected_set_kappa": 0.0125, "projected_set_warmup_frac": 0.2}
    )
    expected["experiment"]["confirmation_methods"] = [
        "SHIELD_DISTILL_OUTCOME_PROJECTED"
    ]
    assert gated == expected


def test_setloss_dev_config_matches_frozen_budget_and_development_seeds():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(
        (root / "configs" / "setloss_dev.yaml").read_text(encoding="utf-8")
    )

    assert config["experiment"]["train_seeds"] == [11, 12, 13]
    assert config["experiment"]["eval_scenario_seeds"] == list(range(4000, 4060))
    assert config["experiment"]["development_methods"] == ["EG", "SETLOSS"]
    assert config["pilot"] == {"iterations": 50, "eval_interval": 5}
    assert config["algorithm"]["rollout_steps"] == 2048
    assert config["expert"]["gradient_cap_kappa"] == 0.025


def test_setloss_confirmation_config_changes_only_frozen_experiment_metadata():
    root = Path(__file__).resolve().parents[1]
    development = yaml.safe_load(
        (root / "configs" / "setloss_dev.yaml").read_text(encoding="utf-8")
    )
    confirmation = yaml.safe_load(
        (root / "configs" / "setloss_confirm5.yaml").read_text(encoding="utf-8")
    )

    development_experiment = development.pop("experiment")
    confirmation_experiment = confirmation.pop("experiment")
    assert confirmation == development
    assert development_experiment["eval_scenario_seeds"] == list(range(4000, 4060))
    assert confirmation_experiment == {
        "train_seeds": [21, 22, 23, 24, 25],
        "eval_scenario_seeds": list(range(4000, 4060)),
        "confirmation_methods": ["MAPPO", "EG", "SETLOSS"],
    }


def test_point_eg_abstain_ablation_changes_only_expert_scope_and_metadata():
    root = Path(__file__).resolve().parents[1]
    confirmation = yaml.safe_load(
        (root / "configs" / "setloss_confirm5.yaml").read_text(encoding="utf-8")
    )
    ablation = yaml.safe_load(
        (root / "configs" / "setloss_point_eg_abstain5.yaml").read_text(
            encoding="utf-8"
        )
    )

    expected = deepcopy(confirmation)
    expected["expert"]["supervised_encounters"] = ["head_on", "crossing"]
    expected["experiment"] = {
        "train_seeds": [21, 22, 23, 24, 25],
        "eval_scenario_seeds": list(range(4000, 4060)),
        "supplementary_method": "EG",
        "ablation": "point_eg_with_overtaking_abstention",
    }
    assert ablation == expected


def test_confirm10_extra_config_changes_only_training_seeds_and_metadata():
    root = Path(__file__).resolve().parents[1]
    confirmation = yaml.safe_load(
        (root / "configs" / "setloss_confirm5.yaml").read_text(encoding="utf-8")
    )
    extra = yaml.safe_load(
        (root / "configs" / "setloss_confirm10_extra.yaml").read_text(
            encoding="utf-8"
        )
    )

    expected = deepcopy(confirmation)
    expected["experiment"] = {
        "train_seeds": [26, 27, 28, 29, 30],
        "eval_scenario_seeds": list(range(4000, 4060)),
        "supplementary_methods": ["MAPPO", "EG", "SETLOSS"],
    }
    assert extra == expected


def test_runner_passes_risk_penalty_to_environment():
    config = {
        "environment": {
            "n_ships": 2,
            "max_steps": 3,
            "dt": 1.0,
            "r_max": 0.1,
            "yaw_time_constant": 5.0,
            "safety_radius": 2.0,
            "goal_radius": 8.0,
            "risk_penalty_lambda": 0.5,
            "reward": {
                "goal": 10.0,
                "progress": 0.1,
                "collision": 10.0,
                "time": 0.01,
                "control": 0.002,
            },
        }
    }
    assert runner._environment(config).risk_penalty_lambda == pytest.approx(0.5)


def test_risk_penalty_config_changes_only_lambda_and_experiment_metadata():
    root = Path(__file__).resolve().parents[1]
    confirmation = yaml.safe_load(
        (root / "configs" / "setloss_confirm5.yaml").read_text(encoding="utf-8")
    )
    riskpen = yaml.safe_load(
        (root / "configs" / "setloss_riskpen.yaml").read_text(encoding="utf-8")
    )

    expected = deepcopy(confirmation)
    expected["environment"]["risk_penalty_lambda"] = 0.0
    expected["experiment"] = {
        "train_seeds": [21, 22, 23, 24, 25],
        "eval_scenario_seeds": list(range(4000, 4060)),
        "supplementary_method": "SETLOSS",
        "sweep_parameter": "risk_penalty_lambda",
    }
    assert riskpen == expected


def test_normalized_auc_uses_environment_steps_axis():
    assert normalized_auc([(0, 0.0), (10, 0.5), (20, 1.0)]) == pytest.approx(0.5)


def test_build_rule_expert_uses_configured_encounter_mask():
    expert = runner.build_rule_expert(
        {"expert": {"supervised_encounters": ["head_on", "crossing"]}},
        n_neighbors=1,
    )
    assert expert.supervised_encounters == frozenset(
        (EncounterType.HEAD_ON, EncounterType.CROSSING)
    )


def test_mask_recovery_config_changes_only_expert_mask_and_method_flags():
    root = Path(__file__).resolve().parents[1]
    base = yaml.safe_load((root / "configs" / "egmappo.yaml").read_text(encoding="utf-8"))
    recovery = yaml.safe_load(
        (root / "configs" / "recovery_mask_head_on_crossing.yaml").read_text(encoding="utf-8")
    )
    expected = deepcopy(base)
    expected["expert"]["supervised_encounters"] = ["head_on", "crossing"]
    expected["experiment"].update({"use_eg": True, "method": "EG"})
    assert recovery == expected


def test_dense_recovery_config_changes_only_initial_distance_scale():
    root = Path(__file__).resolve().parents[1]
    base = yaml.safe_load((root / "configs" / "egmappo.yaml").read_text(encoding="utf-8"))
    recovery = yaml.safe_load(
        (root / "configs" / "recovery_dense_encounter.yaml").read_text(encoding="utf-8")
    )
    expected = deepcopy(base)
    expected["environment"]["initial_distance_scale"] = 0.75
    assert recovery == expected
    environment = runner._environment(recovery)
    assert environment.initial_distance_scale == 0.75
    assert runner.evaluation_environment_kwargs(environment)["initial_distance_scale"] == 0.75


def test_egv2_config_changes_only_gradient_cap_kappa():
    root = Path(__file__).resolve().parents[1]
    base = yaml.safe_load((root / "configs" / "egmappo.yaml").read_text(encoding="utf-8"))
    egv2 = yaml.safe_load((root / "configs" / "egv2.yaml").read_text(encoding="utf-8"))
    expected = deepcopy(base)
    expected["expert"]["gradient_cap_kappa"] = 0.15
    expected["experiment"].update({"use_eg": True, "method": "EG"})
    assert egv2 == expected


def test_formal_config_changes_only_the_frozen_seed_set_from_selected_dev_config():
    root = Path(__file__).resolve().parents[1]
    selected = yaml.safe_load(
        (root / "configs" / "egv2_k0025.yaml").read_text(encoding="utf-8")
    )
    formal = yaml.safe_load(
        (root / "configs" / "egv2_formal.yaml").read_text(encoding="utf-8")
    )
    expected = deepcopy(selected)
    expected["experiment"]["train_seeds"] = [21, 22, 23, 24, 25]
    assert formal == expected


def test_run_experiment_can_dump_intermediate_checkpoints(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    config_path = tmp_path / "egmappo.yaml"
    config = yaml.safe_load((root / "configs" / "egmappo.yaml").read_text(encoding="utf-8"))
    config["pilot"]["iterations"] = 4
    config["pilot"]["eval_interval"] = 2
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    def fake_collect_rollout(env, algo, *, rollout_steps, seed_start, gamma, gae_lambda, expert, use_rs, use_eg, rs_lambda, **_kwargs):
        observations = torch.zeros((2, 2, algo.obs_dim))
        with torch.no_grad():
            logits = algo.actor(observations.reshape(-1, algo.obs_dim))
            actions = torch.zeros((2, 2), dtype=torch.long)
            old_log_probs = torch.log_softmax(logits, dim=-1)[:, 0].reshape(2, 2)
            global_states = observations.reshape(2, algo.obs_dim * algo.n_agents)
            values = algo.critic(global_states)
        batch = RolloutBatch(
            observations=observations,
            global_states=global_states,
            actions=actions,
            old_log_probs=old_log_probs,
            returns=values,
            advantages=torch.ones((2, 2)),
            expert_actions=torch.full((2, 2), 3, dtype=torch.long),
            expert_masks=torch.ones((2, 2)),
        )
        return batch, {
            "env_steps": 4,
            "episodes": 1,
            "coverage": 1.0,
            "agreement": 0.5,
        }

    def fake_evaluate_policy(*args, **kwargs):
        return {"success_rate": 0.1, "collision_rate": 0.2, "compliance_mean": 0.3}

    monkeypatch.setattr(runner, "collect_rollout", fake_collect_rollout)
    monkeypatch.setattr(runner, "evaluate_policy", fake_evaluate_policy)
    monkeypatch.setattr(runner, "_git_commit", lambda project_root: "deadbeef")
    monkeypatch.setattr(runner, "_git_status", lambda project_root: [])

    output_dir = tmp_path / "out"
    result = runner.run_experiment(
        method="EG",
        seed=11,
        config_path=config_path,
        output_dir=output_dir,
        device="cpu",
        iterations_override=4,
        checkpoint_iterations=[2, 4],
        audit_gradient_scale=True,
        eg_gradient_cap_kappa_override=0.15,
    )

    assert result["checkpoint_iterations"] == [2, 4]
    assert result["run_options"] == {
        "device": "cpu",
        "iterations_override": 4,
        "checkpoint_iterations_requested": [2, 4],
            "audit_gradient_scale": True,
            "eg_gradient_cap_kappa_override": 0.15,
            "egv3_kappa0_override": None,
            "risk_penalty_lambda_override": None,
        }
    saved_result = json.loads((output_dir / "eg_seed11.json").read_text(encoding="utf-8"))
    assert saved_result["checkpoint_iterations"] == [2, 4]
    assert (output_dir / "eg_seed11_iter0002.pt").exists()
    assert (output_dir / "eg_seed11_iter0004.pt").exists()
    assert (output_dir / "eg_seed11.pt").exists()
    saved = torch.load(output_dir / "eg_seed11_iter0004.pt", map_location="cpu")
    assert saved["iteration"] == 4
    assert saved["env_steps"] == 16
    assert result["curve"][0]["gradient_audit"]["minibatches_with_active_labels"] == 20
    cap = result["curve"][0]["gradient_cap"]
    assert cap["kappa"] == 0.15
    assert cap["post_ratio"]["p90"] <= 0.15 + 1e-7
    csv_text = (output_dir / "eg_seed11_curve.csv").read_text(encoding="utf-8")
    assert "cap_raw_ratio_median" in csv_text
    assert "cap_post_ratio_p90" in csv_text
    assert "cap_scale_median" in csv_text


def test_egv3_run_anneals_kappa_saves_eval_checkpoints_and_records_provenance(
    tmp_path, monkeypatch
):
    root = Path(__file__).resolve().parents[1]
    config_path = tmp_path / "egv3.yaml"
    config = yaml.safe_load((root / "configs" / "egmappo.yaml").read_text(encoding="utf-8"))
    config["expert"]["egv3_kappa0"] = 0.05
    config["pilot"]["iterations"] = 4
    config["pilot"]["eval_interval"] = 2
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    def fake_collect_rollout(
        env, algo, *, rollout_steps, seed_start, gamma, gae_lambda, expert, use_rs, use_eg,
        rs_lambda
    , **_kwargs):
        assert use_eg is True
        observations = torch.zeros((2, 2, algo.obs_dim))
        with torch.no_grad():
            logits = algo.actor(observations.reshape(-1, algo.obs_dim))
            actions = torch.zeros((2, 2), dtype=torch.long)
            old_log_probs = torch.log_softmax(logits, dim=-1)[:, 0].reshape(2, 2)
            global_states = observations.reshape(2, algo.obs_dim * algo.n_agents)
            values = algo.critic(global_states)
        return RolloutBatch(
            observations=observations,
            global_states=global_states,
            actions=actions,
            old_log_probs=old_log_probs,
            returns=values + 1.0,
            advantages=torch.tensor([[1.0, 0.5], [-0.5, -1.0]]),
            expert_actions=torch.full((2, 2), 3, dtype=torch.long),
            expert_masks=torch.ones((2, 2)),
        ), {
            "env_steps": 4,
            "episodes": 1,
            "coverage": 1.0,
            "agreement": 0.5,
        }

    monkeypatch.setattr(runner, "collect_rollout", fake_collect_rollout)
    monkeypatch.setattr(
        runner,
        "evaluate_policy",
        lambda *args, **kwargs: {
            "success_rate": 0.5,
            "collision_rate": 0.25,
            "compliance_mean": 0.75,
        },
    )
    monkeypatch.setattr(runner, "_git_commit", lambda project_root: "deadbeef")
    monkeypatch.setattr(runner, "_git_status", lambda project_root: [])

    output_dir = tmp_path / "out"
    result = runner.run_experiment(
        method="EGV3",
        seed=11,
        config_path=config_path,
        output_dir=output_dir,
        device="cpu",
        iterations_override=4,
    )

    assert [point["egv3_guidance"]["kappa_t"] for point in result["curve"]] == pytest.approx(
        [0.05, 0.05 * (1.0 - 1.0 / 2.4), 0.05 * (1.0 - 2.0 / 2.4), 0.0]
    )
    assert [point["egv3_guidance"]["schedule"] for point in result["curve"]] == pytest.approx(
        [1.0, 1.0 - 1.0 / 2.4, 1.0 - 2.0 / 2.4, 0.0]
    )
    assert all(point["egv3_guidance"]["kappa0"] == 0.05 for point in result["curve"])
    assert (output_dir / "egv3_seed11_iter0002.pt").exists()
    assert (output_dir / "egv3_seed11_iter0004.pt").exists()
    assert result["checkpoint_iterations"] == [2, 4]
    saved_result = json.loads((output_dir / "egv3_seed11.json").read_text(encoding="utf-8"))
    assert saved_result["checkpoint_iterations"] == [2, 4]
    assert result["runtime"]["device"] == "cpu"
    assert result["runtime"]["torch_version"] == torch.__version__
    assert result["run_options"]["iterations_override"] == 4
    assert result["run_options"]["egv3_kappa0_override"] is None
    assert result["source"]["git_commit"] == "deadbeef"
    assert result["source"]["git_dirty"] is False
    assert len(result["initial_actor_sha256"]) == 64
    assert len(result["final_actor_sha256"]) == 64
    final_checkpoint = output_dir / "egv3_seed11.pt"
    assert result["final_checkpoint_sha256"] == hashlib.sha256(
        final_checkpoint.read_bytes()
    ).hexdigest()
    csv_text = (output_dir / "egv3_seed11_curve.csv").read_text(encoding="utf-8")
    assert "egv3_kappa_t" in csv_text
    assert "egv3_schedule" in csv_text
    assert "egv3_raw_ratio_median" in csv_text
    assert "egv3_projected_ratio_median" in csv_text
    assert "egv3_actor_grad_pre_clip_median" in csv_text
    assert "egv3_actor_grad_post_clip_median" in csv_text
    assert "egv3_projection_fraction" in csv_text


def test_setloss_run_forwards_only_set_labels_and_records_diagnostics(
    tmp_path, monkeypatch
):
    root = Path(__file__).resolve().parents[1]
    config_path = tmp_path / "setloss_dev.yaml"
    config = yaml.safe_load(
        (root / "configs" / "v3_formal_enc.yaml").read_text(encoding="utf-8")
    )
    config["experiment"]["train_seeds"] = [11, 12, 13]
    config["pilot"]["iterations"] = 1
    config["pilot"]["eval_interval"] = 1
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    def fake_collect_rollout(
        env,
        algo,
        *,
        use_rs,
        use_eg,
        use_set_loss,
        **_kwargs,
    ):
        assert use_rs is False
        assert use_eg is False
        assert use_set_loss is True
        observations = torch.zeros((2, 2, algo.obs_dim))
        with torch.no_grad():
            logits = algo.actor(observations.reshape(-1, algo.obs_dim))
            actions = torch.zeros((2, 2), dtype=torch.long)
            old_log_probs = torch.log_softmax(logits, dim=-1)[:, 0].reshape(2, 2)
            global_states = observations.reshape(2, algo.obs_dim * algo.n_agents)
            values = algo.critic(global_states)
        allowed = torch.zeros((2, 2, 5), dtype=torch.bool)
        allowed[..., 3:] = True
        return RolloutBatch(
            observations=observations,
            global_states=global_states,
            actions=actions,
            old_log_probs=old_log_probs,
            returns=values + 1.0,
            advantages=torch.tensor([[1.0, 0.5], [-0.5, -1.0]]),
            expert_allowed_actions=allowed,
            expert_set_masks=torch.ones((2, 2)),
        ), {
            "env_steps": 4,
            "episodes": 1,
            "mean_reward": 0.0,
            "coverage": 1.0,
            "agreement": 0.4,
            "set_allowed_mass": 0.4,
            "set_outside_mass": 0.6,
            "set_abstain_rate": 0.0,
            "set_coverage_by_encounter": {
                "head_on": 1.0,
                "crossing": 1.0,
                "overtaking": 0.0,
            },
        }

    monkeypatch.setattr(runner, "collect_rollout", fake_collect_rollout)
    monkeypatch.setattr(
        runner,
        "evaluate_policy",
        lambda *args, **kwargs: {
            "success_rate": 0.5,
            "collision_rate": 0.25,
            "compliance_mean": 0.75,
        },
    )
    monkeypatch.setattr(runner, "_git_commit", lambda project_root: "deadbeef")
    monkeypatch.setattr(runner, "_git_status", lambda project_root: [])

    output_dir = tmp_path / "out"
    result = runner.run_experiment(
        method="SETLOSS",
        seed=11,
        config_path=config_path,
        output_dir=output_dir,
        device="cpu",
    )

    assert result["flags"] == runner.METHOD_FLAGS["SETLOSS"]
    assert result["curve"][0]["beta"] == pytest.approx(0.5)
    assert result["curve"][0]["gradient_cap"]["kappa"] == pytest.approx(0.025)
    assert result["curve"][0]["set_allowed_mass"] == pytest.approx(0.4)
    assert result["curve"][0]["set_coverage_by_encounter"]["overtaking"] == 0.0
    assert (output_dir / "setloss_seed11.pt").exists()
    saved = json.loads(
        (output_dir / "setloss_seed11.json").read_text(encoding="utf-8")
    )
    assert saved["method"] == "SETLOSS"
    csv_text = (output_dir / "setloss_seed11_curve.csv").read_text(encoding="utf-8")
    assert "set_allowed_mass" in csv_text
    assert "set_outside_mass" in csv_text
    assert "set_abstain_rate" in csv_text
    assert "set_overtaking_coverage" in csv_text


def test_shield_distill_run_forwards_shield_sets_and_records_schedule(
    tmp_path, monkeypatch
):
    root = Path(__file__).resolve().parents[1]
    config_path = tmp_path / "shield_distill.yaml"
    config = yaml.safe_load(
        (root / "configs" / "shieldrl_v32_distill.yaml").read_text(encoding="utf-8")
    )
    config["experiment"]["train_seeds"] = [11]
    config["pilot"] = {"iterations": 1, "eval_interval": 1}
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    def fake_collect_rollout(env, algo, *, use_set_loss, use_shield, **_kwargs):
        assert use_set_loss is True
        assert use_shield is True
        observations = torch.zeros((2, 2, algo.obs_dim))
        allowed = torch.zeros((2, 2, 5), dtype=torch.bool)
        allowed[..., 3:] = True
        actions = torch.full((2, 2), 4, dtype=torch.long)
        with torch.no_grad():
            raw_logits = algo.actor(observations.reshape(-1, algo.obs_dim))
            masked_logits = raw_logits.masked_fill(~allowed.reshape(-1, 5), -1e9)
            old_log_probs = torch.log_softmax(masked_logits, dim=-1).gather(
                1, actions.reshape(-1, 1)
            ).reshape(2, 2)
            global_states = observations.reshape(2, algo.obs_dim * algo.n_agents)
            values = algo.critic(global_states)
        return RolloutBatch(
            observations=observations,
            global_states=global_states,
            actions=actions,
            old_log_probs=old_log_probs,
            returns=values + 1.0,
            advantages=torch.tensor([[1.0, 0.5], [-0.5, -1.0]]),
            expert_allowed_actions=allowed,
            expert_set_masks=torch.ones((2, 2)),
            admissible_masks=allowed,
        ), {
            "env_steps": 4,
            "episodes": 1,
            "mean_reward": 0.0,
            "coverage": 1.0,
            "agreement": 0.4,
            "set_allowed_mass": 0.4,
            "set_outside_mass": 0.6,
            "set_abstain_rate": 0.0,
            "set_coverage_by_encounter": {
                "head_on": 1.0,
                "crossing": 1.0,
                "overtaking": 1.0,
            },
        }

    def fake_evaluate_policy(*args, expert, use_shield, **kwargs):
        assert expert is not None
        assert use_shield is True
        return {"success_rate": 0.5, "collision_rate": 0.0, "compliance_mean": 0.75}

    monkeypatch.setattr(runner, "collect_rollout", fake_collect_rollout)
    monkeypatch.setattr(runner, "evaluate_policy", fake_evaluate_policy)
    monkeypatch.setattr(runner, "_git_commit", lambda project_root: "deadbeef")
    monkeypatch.setattr(runner, "_git_status", lambda project_root: [])

    output_dir = tmp_path / "out"
    result = runner.run_experiment(
        method="SHIELD_DISTILL",
        seed=11,
        config_path=config_path,
        output_dir=output_dir,
        device="cpu",
    )

    assert result["curve"][0]["beta"] == pytest.approx(0.5)
    assert result["curve"][0]["gradient_cap"]["kappa"] == pytest.approx(0.025)
    assert result["method_identity"]["set_label_source"] == "shield_admissible"
    assert (output_dir / "shield_distill_seed11.pt").exists()

    projected_config_path = tmp_path / "shield_distill_projected.yaml"
    projected_config = yaml.safe_load(
        (root / "configs" / "shieldrl_v32_projected.yaml").read_text(
            encoding="utf-8"
        )
    )
    projected_config["experiment"]["train_seeds"] = [11]
    projected_config["pilot"] = {"iterations": 1, "eval_interval": 1}
    projected_config_path.write_text(
        yaml.safe_dump(projected_config, sort_keys=False), encoding="utf-8"
    )
    projected_output = tmp_path / "projected_out"
    projected = runner.run_experiment(
        method="SHIELD_DISTILL_PROJECTED",
        seed=11,
        config_path=projected_config_path,
        output_dir=projected_output,
        device="cpu",
    )

    guidance = projected["curve"][0]["shield_distill_guidance"]
    assert projected["curve"][0]["beta"] == pytest.approx(0.0)
    assert "gradient_cap" not in projected["curve"][0]
    assert guidance["kappa0"] == pytest.approx(0.0125)
    assert guidance["kappa_t"] == pytest.approx(0.0125)
    assert guidance["schedule"] == pytest.approx(1.0)
    assert guidance["post_ratio"]["p90"] <= 0.0125 + 1e-7
    assert projected["projected_set_kappa0"] == pytest.approx(0.0125)
    assert (projected_output / "shield_distill_projected_seed11.pt").exists()
