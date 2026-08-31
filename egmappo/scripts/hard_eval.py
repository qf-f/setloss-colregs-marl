"""Harder held-out evaluation on FROZEN checkpoints. No retraining.

Two things are measured on the identical scenario grid:

  1. the learned policies (MAPPO x5, EG-v3 rho0=.025 +C7 x5)
  2. reference controllers, which give each difficulty cell a measured
     FEASIBILITY CEILING. Without that a low score at high difficulty is
     uninterpretable -- it could mean the policy is bad or the task impossible.

References:
  straight    never acts                       (lower bound / does the cell need action at all)
  stbd_early  hard-starboard on detection, then resume  (a plain COLREGs controller)
  oracle5     at detection, take whichever of the 5 actions maximises realised
              minimum separation                (per-scenario upper reference)
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import numpy as np, torch, yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from egmappo.algo.mappo import MAPPO
from egmappo.env.multiship_env import MultiShipEnv
from egmappo.env.hard_scenarios import generate_hard_scenario, hard_suite, realised_geometry
from egmappo.env.kinematics import wrap_to_pi
from egmappo.eval.colregs_compliance import (
    EpisodeRecord, RuleAdherenceSpec, assess_episode, compliant_success)
from egmappo.train.runner import _environment

SPEC = RuleAdherenceSpec()


def make_env(cfg):
    e = _environment(cfg)
    return MultiShipEnv(n_ships=e.n_ships, goal_radius=e.goal_radius, max_steps=e.max_steps,
                        initial_distance_scale=e.initial_distance_scale)


def _min_sep_continuous(states):
    a, b = states["agent_0"], states["agent_1"]
    best = math.inf
    for k in range(len(a) - 1):
        p0 = (a[k].x - b[k].x, a[k].y - b[k].y)
        p1 = (a[k + 1].x - b[k + 1].x, a[k + 1].y - b[k + 1].y)
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        den = dx * dx + dy * dy
        u = 0.0 if den < 1e-12 else max(0.0, min(1.0, -(p0[0] * dx + p0[1] * dy) / den))
        best = min(best, math.hypot(p0[0] + u * dx, p0[1] + u * dy))
    return best


def _steer(state, goal):
    err = wrap_to_pi(math.atan2(goal[1] - state.y, goal[0] - state.x) - state.heading)
    return 0 if err > 0.25 else (1 if err > 0.05 else (2 if err > -0.05 else (3 if err > -0.25 else 4)))


def _detected(env):
    a, b = env._states["agent_0"], env._states["agent_1"]
    px, py = b.x - a.x, b.y - a.y
    wx = b.speed * math.cos(b.heading) - a.speed * math.cos(a.heading)
    wy = b.speed * math.sin(b.heading) - a.speed * math.sin(a.heading)
    w2 = wx * wx + wy * wy
    if w2 <= 1e-9:
        return False
    t = -(px * wx + py * wy) / w2
    return t > 0.0 and math.hypot(px + wx * t, py + wy * t) < 12.0


def run_episode(env, scen, act_fn):
    env.reset(seed=0, options={"scenario": scen})
    collided = False
    while env.agents:
        a = act_fn(env)
        _, _, _, _, infos = env.step({ag: int(x) for ag, x in zip(env.possible_agents, a)})
        collided = collided or any(i["collision"] for i in infos.values())
    paid = len(env._goal_paid) == env.n_ships
    rec = EpisodeRecord(encounter=scen.kind, states=env.episode_states,
                        goals={ag: env._goals[ag] for ag in env.possible_agents},
                        goal_radius=env.goal_radius, collided=collided)
    adh = assess_episode(rec, SPEC)
    return {"success": bool(paid and not collided), "collision": collided,
            "rule_adherent": adh.rule_adherent,
            "compliant_success": compliant_success(paid and not collided, not collided, adh.rule_adherent),
            "min_sep": _min_sep_continuous(env.episode_states),
            "steps": env._step_count,
            "reasons": [r.split("_tcpa_")[0].split("_below_")[0] for r in adh.reasons]}


def _profile_mask(mask, profile):
    """Apply a named deployment-only profile to a frozen shield mask."""
    if profile not in {"none", "full", "give_way_only", "no_hard"}:
        raise ValueError(f"unknown shield profile: {profile}")
    raw = np.asarray(mask, dtype=np.bool_)
    if raw.shape != (5,) or not raw.any():
        raise ValueError("shield mask must contain at least one action")
    if profile == "none" or profile == "full" or raw.all():
        return np.ones(5, dtype=np.bool_) if profile == "none" else raw.copy()
    normal_give_way = np.asarray([False, False, False, True, True], dtype=np.bool_)
    hard_give_way = np.asarray([False, False, False, False, True], dtype=np.bool_)
    normal_stand_on = np.asarray([False, False, True, False, False], dtype=np.bool_)
    hard_stand_on = np.asarray([False, False, True, True, True], dtype=np.bool_)
    if profile == "give_way_only" and (raw[2] or np.array_equal(raw, hard_stand_on)):
        return np.ones(5, dtype=np.bool_)
    if profile == "no_hard":
        if np.array_equal(raw, hard_give_way):
            return normal_give_way.copy()
        if np.array_equal(raw, hard_stand_on):
            return normal_stand_on.copy()
    return raw.copy()


def policy_fn(algo, expert=None, profile="full"):
    if profile not in {"none", "full", "give_way_only", "no_hard"}:
        raise ValueError(f"unknown shield profile: {profile}")

    def f(env):
        obs = env._observations()
        m = np.stack([obs[a] for a in env.possible_agents])
        f.last_observations = obs
        f.last_masks = None
        f.last_raw_masks = None
        f.last_unmasked_actions = None
        with torch.no_grad():
            logits = algo.actor(torch.as_tensor(m, dtype=torch.float32))
            if expert is not None:
                raw_masks = np.stack(
                    [expert.shield_admissible(obs[a], a) for a in env.possible_agents]
                )
                masks = np.stack([_profile_mask(mask, profile) for mask in raw_masks])
                f.last_masks = masks
                f.last_raw_masks = raw_masks
                f.last_unmasked_actions = logits.argmax(-1).numpy()
                logits = logits.masked_fill(~torch.as_tensor(masks, dtype=torch.bool), -1e9)
            return logits.argmax(-1).numpy()
    f.last_observations = None
    f.last_masks = None
    f.last_raw_masks = None
    f.last_unmasked_actions = None
    return f


def ref_straight(env):
    return [2] * env.n_ships


def ref_stbd_early(env):
    st = env._states
    if _detected(env):
        return [4, 4]
    return [_steer(st[a], env._goals[a]) for a in env.possible_agents]


def ref_oracle5(env_maker, scen):
    """Best of 5 held actions from first detection: per-scenario upper reference."""
    best = None
    for a0 in range(5):
      for hold_n in (6, 12, 20):
          env = env_maker()
          env.reset(seed=0, options={"scenario": scen})
          fired = [False]
          hold = [0]

          def f(e, a0=a0, fired=fired, hold=hold, hold_n=hold_n):
              if not fired[0] and _detected(e):
                  fired[0] = True
              if fired[0] and hold[0] < hold_n:
                  hold[0] += 1
                  return [a0, a0]
              return [_steer(e._states[ag], e._goals[ag]) for ag in e.possible_agents]

          env.reset(seed=0, options={"scenario": scen})
          collided = False
          while env.agents:
              act = f(env)
              _, _, _, _, infos = env.step({ag: int(x) for ag, x in zip(env.possible_agents, act)})
              collided = collided or any(i["collision"] for i in infos.values())
          paid = len(env._goal_paid) == env.n_ships
          rec = EpisodeRecord(encounter=scen.kind, states=env.episode_states,
                              goals={ag: env._goals[ag] for ag in env.possible_agents},
                              goal_radius=env.goal_radius, collided=collided)
          adh = assess_episode(rec, SPEC)
          r = {"success": bool(paid and not collided), "collision": collided,
               "rule_adherent": adh.rule_adherent,
               "compliant_success": compliant_success(paid and not collided, not collided, adh.rule_adherent),
               "min_sep": _min_sep_continuous(env.episode_states), "steps": env._step_count}
          key = (r["success"], r["rule_adherent"], r["min_sep"])
          if best is None or key > (best["success"], best["rule_adherent"], best["min_sep"]):
              best = r
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=40)
    ap.add_argument("--refs-only", action="store_true")
    ap.add_argument("--orientations", nargs="+", default=["axis", "random"])
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "configs/v3_formal_fixed.yaml").read_text())
    DIFF = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    suite = hard_suite(DIFF, a.per_cell, orientations=tuple(a.orientations))
    scens = [(k, d, o, s, generate_hard_scenario(k, d, s, orientation=o)) for k, d, o, s in suite]
    print(f"suite: {len(scens)} scenarios "
          f"({len(a.orientations)} orientations x 3 kinds x {len(DIFF)} difficulties x {a.per_cell})", flush=True)

    results = {}
    env = make_env(cfg)
    for name, fn in [("straight", ref_straight), ("stbd_early", ref_stbd_early)]:
        rows = [{**run_episode(env, sc, fn), "kind": k, "d": d, "orient": o} for k, d, o, s, sc in scens]
        results[f"ref:{name}"] = rows
        print(f"  ref {name:<12} done", flush=True)
    rows = []
    for k, d, o, s, sc in scens:
        rows.append({**ref_oracle5(lambda: make_env(cfg), sc), "kind": k, "d": d, "orient": o})
    results["ref:oracle5"] = rows
    print("  ref oracle5     done", flush=True)

    if not a.refs_only:
        for arm in ["mappo", "egv3_lo_enc"]:
            for ck in sorted((ROOT / f"results/formal_v3_valid/{arm}").glob("*_seed*.pt")):
                if "_iter" in ck.name:
                    continue
                blob = torch.load(ck, map_location="cpu", weights_only=False)
                e0 = _environment(cfg)
                algo = MAPPO(obs_dim=e0.observation_space("agent_0").shape[0], n_agents=e0.n_ships, device="cpu")
                algo.actor.load_state_dict(blob["actor"]); algo.actor.eval()
                fn = policy_fn(algo)
                rows = [{**run_episode(env, sc, fn), "kind": k, "d": d, "orient": o} for k, d, o, s, sc in scens]
                results[f"{arm}:seed{blob['seed']}"] = rows
                print(f"  {arm} seed{blob['seed']} done", flush=True)

    (ROOT / "results/hard_eval.json").write_text(json.dumps(results))
    print("wrote results/hard_eval.json")


if __name__ == "__main__":
    main()
