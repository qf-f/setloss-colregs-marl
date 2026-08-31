"""Matched-trajectory audit: MAPPO vs C7@rho0=0.025 on the frozen hard suite.

No retraining, no method changes. Every quantity is recomputed from real
simulator state; nothing is taken from an observation vector by assumption.

Answers, with matched pairs and counterfactual anchors:
  F1 wrong trigger      does the expert fire when no action is needed?
  F2 wrong action       given it fires, is its action the best one?
  F3 wrong persistence  does supervision / avoidance run too long to resume?
  F4 negative transfer  does the shared actor drift on overtaking anyway?
  PC  head-on positive control (identical method)
  AT  alteration_too_late attribution
"""
from __future__ import annotations
import argparse, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, torch, yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from egmappo.algo.mappo import MAPPO
from egmappo.env.multiship_env import MultiShipEnv
from egmappo.env.hard_scenarios import generate_hard_scenario, hard_suite
from egmappo.env.kinematics import wrap_to_pi, STRAIGHT
from egmappo.env.colregs import classify_encounter
from egmappo.expert.rule_expert import RuleExpert
from egmappo.eval.colregs_compliance import (
    EpisodeRecord, RuleAdherenceSpec, assess_episode)
from egmappo.train.runner import _environment

SPEC = RuleAdherenceSpec()
D_SAFE = SPEC.d_safe          # 6.0
ACT = ['HARD_PORT', 'PORT', 'STRAIGHT', 'SOFT_STBD', 'HARD_STBD']


def make_env(cfg):
    e = _environment(cfg)
    return MultiShipEnv(n_ships=e.n_ships, goal_radius=e.goal_radius,
                        max_steps=e.max_steps, initial_distance_scale=e.initial_distance_scale)


def geom(a, b):
    px, py = b.x - a.x, b.y - a.y
    wx = b.speed * math.cos(b.heading) - a.speed * math.cos(a.heading)
    wy = b.speed * math.sin(b.heading) - a.speed * math.sin(a.heading)
    w2 = wx * wx + wy * wy
    if w2 <= 1e-9:
        return dict(sep=math.hypot(px, py), cpa=math.hypot(px, py), tcpa=math.inf,
                    rel_speed=0.0, rel_bearing=wrap_to_pi(math.atan2(py, px) - a.heading))
    t = -(px * wx + py * wy) / w2
    cpa = math.hypot(px, py) if t < 0 else math.hypot(px + wx * t, py + wy * t)
    return dict(sep=math.hypot(px, py), cpa=cpa, tcpa=t, rel_speed=math.sqrt(w2),
                rel_bearing=wrap_to_pi(math.atan2(py, px) - a.heading))


def seg_min(states):
    a, b = states["agent_0"], states["agent_1"]
    best = math.inf
    for k in range(len(a) - 1):
        p0 = (a[k].x - b[k].x, a[k].y - b[k].y)
        p1 = (a[k + 1].x - b[k + 1].x, a[k + 1].y - b[k + 1].y)
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        den = dx * dx + dy * dy
        u = 0.0 if den < 1e-12 else max(0.0, min(1.0, -(p0[0] * dx + p0[1] * dy) / den))
        best = min(best, math.hypot(p0[0] + u * dx, p0[1] + u * dy))
    return best if len(a) > 1 else math.hypot(a[0].x - b[0].x, a[0].y - b[0].y)


def steer(s, g):
    e = wrap_to_pi(math.atan2(g[1] - s.y, g[0] - s.x) - s.heading)
    return 0 if e > 0.25 else (1 if e > 0.05 else (2 if e > -0.05 else (3 if e > -0.25 else 4)))


def rollout(env, scen, act_fn, states0=None, max_extra=None):
    """Run one episode. If states0 given, resume from that exact state."""
    env.reset(seed=0, options={"scenario": scen})
    if states0 is not None:
        env._states = {k: v for k, v in states0.items()}
        env._history = [dict(env._states)]
        env._previous_goal_dist = {a: env._goal_distance(a) for a in env.agents}
        env._goal_paid = set()
        env._step_count = 0
    coll = False
    n = 0
    while env.agents and (max_extra is None or n < max_extra):
        a = act_fn(env)
        _, _, _, _, infos = env.step({ag: int(x) for ag, x in zip(env.possible_agents, a)})
        coll = coll or any(i["collision"] for i in infos.values())
        n += 1
    return dict(collision=coll, min_sep=seg_min(env.episode_states),
                paid=len(env._goal_paid) == env.n_ships, steps=env._step_count,
                states=env.episode_states, goals=dict(env._goals))


def straight_fn(env):
    return [STRAIGHT] * env.n_ships


def steer_fn(env):
    return [steer(env._states[a], env._goals[a]) for a in env.possible_agents]


def hold_then_steer(a0, hold):
    box = {"n": 0}

    def f(env):
        if box["n"] < hold:
            box["n"] += 1
            return [a0, steer(env._states["agent_1"], env._goals["agent_1"])]
        return steer_fn(env)
    return f


def policy_fn(algo, record=None):
    def f(env):
        obs = env._observations()
        m = np.stack([obs[a] for a in env.possible_agents])
        with torch.no_grad():
            logits = algo.actor(torch.as_tensor(m, dtype=torch.float32))
            probs = torch.softmax(logits, -1).numpy()
        act = logits.argmax(-1).numpy()
        if record is not None:
            record.append((obs, probs.copy(), act.copy()))
        return act
    return f


def load(arm, seed, cfg):
    ck = ROOT / f"results/formal_v3_valid/{arm}/{'mappo' if arm=='mappo' else 'egv3'}_seed{seed}.pt"
    blob = torch.load(ck, map_location="cpu", weights_only=False)
    e = _environment(cfg)
    algo = MAPPO(obs_dim=e.observation_space("agent_0").shape[0], n_agents=e.n_ships, device="cpu")
    algo.actor.load_state_dict(blob["actor"]); algo.actor.eval()
    return algo


def audit_episode(env, scen, algo, expert):
    """One matched episode with full per-step state + expert + policy record."""
    rec = []
    r = rollout(env, scen, policy_fn(algo, rec))
    st = r["states"]
    rows = []
    for t in range(len(st["agent_0"])):
        a, b = st["agent_0"][t], st["agent_1"][t]
        g = geom(a, b)
        obs, probs, acts = rec[t] if t < len(rec) else (None, None, None)
        eo = expert.act(obs["agent_0"]) if obs is not None else None
        enc = classify_encounter(a, b)
        gx, gy = r["goals"]["agent_0"]
        rows.append(dict(
            t=t, own=(a.x, a.y, a.heading, a.speed, a.yaw_rate),
            other=(b.x, b.y, b.heading, b.speed),
            sep=g["sep"], cpa=g["cpa"], tcpa=g["tcpa"],
            rel_speed=g["rel_speed"], rel_bearing=g["rel_bearing"],
            goal_dist=math.hypot(gx - a.x, gy - a.y),
            goal_bearing=wrap_to_pi(math.atan2(gy - a.y, gx - a.x) - a.heading),
            encounter=enc.encounter.value, obligation=enc.obligation.value,
            expert_mask=(int(eo.mask) if eo else None),
            expert_action=(int(eo.action) if eo and eo.mask else None),
            probs=(probs[0].tolist() if probs is not None else None),
            action=(int(acts[0]) if acts is not None else None)))
    ep = EpisodeRecord(encounter=scen.kind, states=st, goals=r["goals"],
                       goal_radius=env.goal_radius, collided=r["collision"])
    adh = assess_episode(ep, SPEC)
    return dict(rows=rows, collision=r["collision"], success=bool(r["paid"] and not r["collision"]),
                timeout=r["steps"] >= env.max_steps, min_sep=r["min_sep"],
                rule_adherent=adh.rule_adherent,
                reasons=[x.split("_tcpa_")[0].split("_below_")[0] for x in adh.reasons],
                risk_window=adh.risk_window, net_alt_deg=adh.net_alteration_deg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=10)
    ap.add_argument("--seeds", nargs="+", type=int, default=[51, 52, 53, 54, 55])
    ap.add_argument("--out", default="results/audit_expert.json")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "configs/v3_formal_fixed.yaml").read_text())
    DIFF = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    suite = hard_suite(DIFF, a.per_cell, orientations=("axis", "random"))
    scens = [(k, d, o, s, generate_hard_scenario(k, d, s, orientation=o)) for k, d, o, s in suite]
    print(f"audit suite: {len(scens)} scenarios x {len(a.seeds)} seeds x 2 arms", flush=True)
    env = make_env(cfg)
    expert = RuleExpert(n_neighbors=1, magnitude_mode="encounter")

    # ---- reference anchors, computed once per scenario ----
    anchors = {}
    for k, d, o, s, sc in scens:
        rs = rollout(env, sc, straight_fn)
        rg = rollout(env, sc, steer_fn)
        anchors[s] = dict(straight_safe=bool((not rs["collision"]) and rs["min_sep"] >= D_SAFE),
                          straight_collides=rs["collision"], straight_min_sep=rs["min_sep"],
                          steer_safe=bool((not rg["collision"]) and rg["min_sep"] >= D_SAFE))
    print("  anchors done", flush=True)

    out = {"anchors": {str(k): v for k, v in anchors.items()}, "episodes": []}
    for arm in ["mappo", "egv3_lo_enc"]:
        for seed in a.seeds:
            algo = load(arm, seed, cfg)
            for k, d, o, s, sc in scens:
                e = audit_episode(env, sc, algo, expert)
                e.update(arm=arm, seed=seed, kind=k, d=d, orient=o, scen=s)
                out["episodes"].append(e)
            print(f"  {arm} seed{seed} done", flush=True)
    (ROOT / a.out).write_text(json.dumps(out))
    print(f"wrote {a.out}: {len(out['episodes'])} episodes")


if __name__ == "__main__":
    main()
