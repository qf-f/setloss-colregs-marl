"""Why does expert-active coverage fall from ~0.10 to ~0.045 under strong guidance?

The previous claim ("the policy learns to avoid expert-trigger states") was an
over-reading. Coverage is a RATIO -- trigger steps / total steps -- so it can
fall for at least four reasons that have nothing to do with avoidance:

  A. episodes end earlier (collision / early termination) -> fewer steps overall
  B. episodes end LATER (timeout wandering) -> denominator inflated by safe steps
  C. the encounter never develops (the pair never gets close)
  D. genuine avoidance: same scenario, same exposure, fewer trigger steps

This replays the SAME 60 held-out scenarios per checkpoint and decomposes it.
No retraining.
"""
from __future__ import annotations
import glob, json, sys
from pathlib import Path
import numpy as np, torch, yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from egmappo.algo.mappo import MAPPO
from egmappo.env.multiship_env import MultiShipEnv
from egmappo.expert.rule_expert import RuleExpert
from egmappo.train.runner import _environment

BASE = ROOT / "results/formal_v3_valid"


def replay(algo, cfg, seeds):
    env0 = _environment(cfg)
    expert = RuleExpert(n_neighbors=env0.n_ships - 1)
    out = []
    for seed in seeds:
        env = MultiShipEnv(n_ships=env0.n_ships, goal_radius=env0.goal_radius,
                           max_steps=env0.max_steps,
                           initial_distance_scale=env0.initial_distance_scale)
        obs, _ = env.reset(seed=seed)
        steps = trig = 0
        min_dist = float("inf")
        collided = False
        while env.agents:
            m = np.stack([obs[a] for a in env.possible_agents])
            with torch.no_grad():
                act = algo.actor(torch.as_tensor(m, dtype=torch.float32)).argmax(-1).numpy()
            for a in env.possible_agents:
                trig += int(expert.act(obs[a]).mask)
            steps += len(env.possible_agents)
            min_dist = min(min_dist, env._distance("agent_0", "agent_1"))
            obs, _, _, _, infos = env.step({a: int(x) for a, x in zip(env.possible_agents, act)})
            collided = collided or any(i["collision"] for i in infos.values())
        out.append({"seed": seed, "kind": env.scenario.kind, "steps": steps,
                    "trigger_steps": trig, "min_dist": min_dist, "collided": collided,
                    "episode_len": steps // env0.n_ships})
    return out


def main():
    cfg = yaml.safe_load((ROOT / "configs/v3_formal_fixed.yaml").read_text())
    seeds = cfg["experiment"]["eval_scenario_seeds"]
    rows = {}
    for arm in ["mappo", "egv3_lo", "egv3_hi", "egv3_hi_enc"]:
        d = BASE / arm
        if not d.exists():
            continue
        per = []
        for ck in sorted(d.glob("*_seed*.pt")):
            if "_iter" in ck.name:
                continue
            blob = torch.load(ck, map_location="cpu", weights_only=False)
            env0 = _environment(cfg)
            algo = MAPPO(obs_dim=env0.observation_space("agent_0").shape[0],
                         n_agents=env0.n_ships, device="cpu")
            algo.actor.load_state_dict(blob["actor"]); algo.actor.eval()
            per.append(replay(algo, cfg, seeds))
        rows[arm] = per
        print(f"replayed {arm}: {len(per)} seeds", flush=True)
    json.dump(rows, open(ROOT / "results/coverage_decomposition.json", "w"))

    print("\n" + "=" * 108)
    print("COVERAGE DECOMPOSITION (60 identical held-out scenarios per checkpoint)")
    print("=" * 108)
    print(f"{'arm':<14}{'coverage':>10}{'trig steps':>12}{'total steps':>13}{'ep len':>9}"
          f"{'timeout%':>10}{'collide%':>10}{'min dist':>10}{'never<12m':>11}")
    for arm, per in rows.items():
        cov = np.mean([sum(e["trigger_steps"] for e in s) / sum(e["steps"] for e in s) for s in per])
        trig = np.mean([np.mean([e["trigger_steps"] for e in s]) for s in per])
        tot = np.mean([np.mean([e["steps"] for e in s]) for s in per])
        ln = np.mean([np.mean([e["episode_len"] for e in s]) for s in per])
        to = np.mean([np.mean([e["episode_len"] >= 150 for e in s]) for s in per])
        co = np.mean([np.mean([e["collided"] for e in s]) for s in per])
        md = np.mean([np.mean([e["min_dist"] for e in s]) for s in per])
        nz = np.mean([np.mean([e["trigger_steps"] == 0 for e in s]) for s in per])
        print(f"{arm:<14}{cov:>10.4f}{trig:>12.1f}{tot:>13.1f}{ln:>9.1f}"
              f"{to:>10.1%}{co:>10.1%}{md:>10.2f}{nz:>11.1%}")

    print("\n--- per-scenario matched test vs MAPPO (same seed, same scenario) ---")
    base = rows.get("mappo")
    if base:
        bt = np.mean([[e["trigger_steps"] for e in s] for s in base], axis=0)
        bl = np.mean([[e["episode_len"] for e in s] for s in base], axis=0)
        for arm, per in rows.items():
            if arm == "mappo":
                continue
            at = np.mean([[e["trigger_steps"] for e in s] for s in per], axis=0)
            al = np.mean([[e["episode_len"] for e in s] for s in per], axis=0)
            print(f"{arm:<14} trigger steps/episode {bt.mean():6.1f} -> {at.mean():6.1f} "
                  f"({at.mean()-bt.mean():+.1f})   episode length {bl.mean():6.1f} -> {al.mean():6.1f} "
                  f"({al.mean()-bl.mean():+.1f})")
            # normalise out the length change: trigger steps per unit exposure
            print(f"{'':<14} trigger steps per 100 steps: "
                  f"{100*bt.sum()/ (bl.sum()*2):6.2f} -> {100*at.sum()/(al.sum()*2):6.2f}")


if __name__ == "__main__":
    main()
