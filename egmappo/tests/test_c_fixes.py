"""Regression tests for the C0-C7 fixes."""
import json, math
import numpy as np, pytest, torch

from egmappo.algo.eg_loss import eg_auxiliary_loss
from egmappo.algo.mappo import MAPPO, collect_rollout
from egmappo.env.kinematics import HARD_STARBOARD, STARBOARD
from egmappo.env.colregs import EncounterType
from egmappo.env.multiship_env import MultiShipEnv
from egmappo.env.scenarios import generate_scenario
from egmappo.expert.rule_expert import RuleExpert
from egmappo.train.runner import METHOD_FLAGS


def _batch(seed=0, T=64):
    # seed BEFORE constructing the nets so every call gets identical init + sampling
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = MultiShipEnv(n_ships=2, max_steps=150, goal_radius=8.0)
    algo = MAPPO(obs_dim=env.observation_space("agent_0").shape[0], n_agents=2,
                 epochs=1, minibatches=2)
    expert = RuleExpert(n_neighbors=1)
    batch, _ = collect_rollout(env, algo, rollout_steps=T, seed_start=7,
                               expert=expert, use_eg=True)
    return algo, batch


# ---------- C0: method identity ----------
def test_c0_runner_exposes_distinct_guidance_and_shield_methods():
    assert set(METHOD_FLAGS) == {
        "MAPPO", "RS", "EG", "EGV3", "SETLOSS", "SHIELD", "SHIELD_DISTILL",
        "SHIELD_DISTILL_PROJECTED", "SHIELD_DISTILL_OUTCOME_PROJECTED",
    }
    assert set(METHOD_FLAGS["EGV3"]) == {
        "use_rs", "use_eg", "use_egv3", "use_set_loss"
    }
    assert METHOD_FLAGS["EGV3"]["use_egv3"] is True
    assert METHOD_FLAGS["EG"]["use_egv3"] is False
    assert METHOD_FLAGS["SHIELD"] == {
        "use_rs": False,
        "use_eg": False,
        "use_egv3": False,
        "use_set_loss": False,
        "use_shield": True,
    }
    assert METHOD_FLAGS["SHIELD_DISTILL"] == {
        **METHOD_FLAGS["SHIELD"],
        "use_set_loss": True,
    }
    assert METHOD_FLAGS["SHIELD_DISTILL_PROJECTED"] == {
        **METHOD_FLAGS["SHIELD_DISTILL"],
        "project_set_loss": True,
    }
    assert METHOD_FLAGS["SHIELD_DISTILL_OUTCOME_PROJECTED"] == {
        **METHOD_FLAGS["SHIELD_DISTILL_PROJECTED"],
        "outcome_gate_set_loss": True,
        "delayed_projected_set_loss": True,
    }


def test_c0_scenario_and_metric_fixes_present():
    rng = np.random.default_rng(4001)
    s = generate_scenario("overtaking", 2, rng)
    a, b = s.vessels[:2]
    assert (a.goal_x, a.goal_y) != (b.goal_x, b.goal_y), "overtaking goals must differ"
    xs = {generate_scenario("head_on", 2, np.random.default_rng(k)).vessels[0].x
          for k in range(4000, 4030)}
    assert len(xs) > 25, "longitudinal jitter missing"
    from egmappo.eval.metrics import _signed_lateral_offset  # noqa: F401


def test_c0_actor_and_critic_clipped_separately():
    src = open("egmappo/algo/mappo.py").read()
    assert "clip_grad_norm_(self.actor.parameters()" in src
    assert "clip_grad_norm_(self.critic.parameters()" in src
    assert "list(self.actor.parameters()) + list(self.critic.parameters()), self.max_grad_norm" not in src


# ---------- C3: beta no longer cancels ----------
@pytest.mark.parametrize("kappa", [0.025, 0.5])
def test_c3_effective_ratio_scales_with_beta(kappa):
    ratios = {}
    for beta in (0.5, 0.25, 0.0):
        algo, batch = _batch()
        m = algo.update(batch, use_eg=True, beta_t=beta, eg_gradient_cap_kappa=kappa)
        ratios[beta] = m["gradient_cap"]["effective_ratio"]["median"]
    assert ratios[0.5] > ratios[0.25] > 0.0, ratios
    assert math.isclose(ratios[0.25], ratios[0.5] / 2.0, rel_tol=1e-6), ratios
    assert ratios[0.0] == 0.0


def test_c3_cap_scale_is_independent_of_beta():
    """The cap now constrains ||g_E|| itself, so beta must not enter cap_scale.

    Compare the FIRST minibatch only: later minibatches follow an optimiser step
    whose size legitimately depends on beta.
    """
    scales = []
    for beta in (0.5, 0.1):
        algo, batch = _batch()
        m = algo.update(batch, use_eg=True, beta_t=beta, eg_gradient_cap_kappa=0.025)
        scales.append(m["gradient_cap"]["samples"][0]["scale"])
    assert math.isclose(scales[0], scales[1], rel_tol=1e-9), scales


def test_c3_beta_would_have_cancelled_before_the_fix():
    """Direct proof of the old bug: capping beta*g_E makes beta vanish."""
    algo, batch = _batch()
    obs = batch.observations[:32].reshape(-1, algo.obs_dim)
    a_e = batch.expert_actions[:32].reshape(-1)
    m_e = batch.expert_masks[:32].reshape(-1)
    norms = {}
    for beta in (0.5, 0.1):
        logits = algo.actor(obs)
        buggy = eg_auxiliary_loss(logits, a_e, m_e, beta)          # beta INSIDE
        g = torch.autograd.grad(buggy, list(algo.actor.parameters()), retain_graph=True)
        gn = float(torch.linalg.vector_norm(torch.cat([x.reshape(-1) for x in g])))
        kappa, pol_norm = 0.025, 1.0
        scale = min(1.0, kappa * pol_norm / (gn + 1e-12))
        norms[beta] = scale * gn                                    # what the old code injected
    assert math.isclose(norms[0.5], norms[0.1], rel_tol=1e-6), norms   # identical -> beta cancelled


def test_c3_large_kappa_deactivates_the_cap():
    algo, batch = _batch()
    m = algo.update(batch, use_eg=True, beta_t=0.5, eg_gradient_cap_kappa=1e6)
    assert m["gradient_cap"]["cap_active_fraction"] == 0.0


def test_c3_zero_beta_gives_zero_expert_contribution():
    algo, batch = _batch()
    m = algo.update(batch, use_eg=True, beta_t=0.0, eg_gradient_cap_kappa=0.025)
    assert m["effective_expert_loss"] == 0.0


# ---------- C6: MAPPO logging control must not change MAPPO ----------
def _actor_hash(algo):
    h = 0
    for t in algo.actor.state_dict().values():
        h ^= hash(t.detach().cpu().numpy().tobytes())
    return h


def test_c6_log_expert_only_does_not_change_the_batch():
    torch.manual_seed(0)
    env = MultiShipEnv(n_ships=2, max_steps=150, goal_radius=8.0)
    algo = MAPPO(obs_dim=env.observation_space("agent_0").shape[0], n_agents=2)
    torch.manual_seed(123)
    plain, s0 = collect_rollout(env, algo, rollout_steps=64, seed_start=7)
    torch.manual_seed(123)
    logged, s1 = collect_rollout(env, algo, rollout_steps=64, seed_start=7,
                                 expert=RuleExpert(n_neighbors=1), log_expert_only=True)
    for f in ("observations", "actions", "old_log_probs", "returns", "advantages", "global_states"):
        assert torch.equal(getattr(plain, f), getattr(logged, f)), f
    assert logged.expert_actions is None and logged.expert_masks is None
    assert s0["agreement"] == 0.0 and s0["coverage"] == 0.0
    assert s1["coverage"] > 0.0, "MAPPO control series must report real coverage"


# ---------- C7: encounter-conditioned magnitude ----------
def test_c7_fixed_mode_is_unchanged():
    assert RuleExpert(1).magnitude_mode == "fixed"


def test_c7_encounter_mode_emits_hard_starboard_where_g1_says_so():
    exp = RuleExpert(1, magnitude_mode="encounter")
    assert exp.ENCOUNTER_MAGNITUDE[EncounterType.HEAD_ON] == HARD_STARBOARD
    assert exp.ENCOUNTER_MAGNITUDE[EncounterType.CROSSING] == HARD_STARBOARD
    assert exp.ENCOUNTER_MAGNITUDE[EncounterType.OVERTAKING] == STARBOARD


def test_c7_masks_agree_between_modes():
    """Changing magnitude must not change WHEN the expert fires (G5 lift preserved)."""
    fixed, enc = RuleExpert(1), RuleExpert(1, magnitude_mode="encounter")
    env = MultiShipEnv(n_ships=2, max_steps=150, goal_radius=8.0)
    n_fire = 0
    for seed in range(4000, 4060):
        obs, _ = env.reset(seed=seed)
        for _ in range(40):
            for a in env.possible_agents:
                f, e = fixed.act(obs[a]), enc.act(obs[a])
                assert f.mask == e.mask
                n_fire += f.mask
            obs, _, _, _, _ = env.step({a: 2 for a in env.agents})
            if not env.agents:
                break
    assert n_fire > 0
