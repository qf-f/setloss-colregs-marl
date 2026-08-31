"""G2: does the expert gradient carry information PAIRED with the current RL gradient?

Earlier I compared the median of ~6000 correlated cosines against the standard
deviation of a SINGLE random-vector draw (1/sqrt(d)) and called a three-decimal
coincidence proof. That was a category error, and the conclusion was wrong too:
the observed per-sample spread is ~18x the random baseline.

The correct test is an empirical null built from the same vectors:

    true      cos(g_E[i,t,m], g_R[i,t,m])          correctly paired
    shuffle_t cos(g_E[i,t,m], g_R[i,t',m']) t'!=t  paired across iterations
    shuffle_s cos(g_E[i,t,m], g_R[j,t,m])   j!=i   paired across seeds

Delta = median(true) - median(shuffle), with a cluster bootstrap over seeds.
If the CI covers zero, the expert gradient carries no pairing-specific
information about the current RL update direction.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, torch, yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from egmappo.algo.mappo import MAPPO, collect_rollout
from egmappo.algo.eg_loss import beta_schedule
from egmappo.train.runner import _environment, build_rule_expert, training_scenario_seed

SEEDS = [51, 52, 53]
ITERS = 12
PER_ITER = 2          # minibatches captured per iteration


def collect():
    cfg = yaml.safe_load((ROOT / "configs/v3_formal_fixed.yaml").read_text())
    alg = cfg["algorithm"]
    store = {}
    for seed in SEEDS:
        np.random.seed(seed); torch.manual_seed(seed)
        env = _environment(cfg)
        algo = MAPPO(obs_dim=env.observation_space("agent_0").shape[0], n_agents=env.n_ships,
                     learning_rate=alg["learning_rate"], clip_epsilon=alg["clip_epsilon"],
                     entropy_coef=alg["entropy_coef"], value_coef=alg["value_coef"],
                     epochs=alg["epochs"], minibatches=alg["minibatches"], device="cpu")
        expert = build_rule_expert(cfg, n_neighbors=env.n_ships - 1)
        gE, gR, it = [], [], []
        for i in range(ITERS):
            batch, _ = collect_rollout(env, algo, rollout_steps=alg["rollout_steps"],
                                       seed_start=training_scenario_seed(seed, i),
                                       gamma=alg["gamma"], gae_lambda=alg["gae_lambda"],
                                       expert=expert, use_eg=True,
                                       rs_lambda=cfg["expert"]["lambda"])
            beta = beta_schedule(i * alg["rollout_steps"], total=50 * alg["rollout_steps"],
                                 cover_frac=cfg["expert"]["cover_frac"], beta0=cfg["expert"]["beta0"])
            upd = algo.update(batch, use_eg=True, beta_t=beta,
                              eg_gradient_cap_kappa=cfg["expert"]["gradient_cap_kappa"],
                              capture_gradient_vectors=PER_ITER)
            for rec in upd.get("captured_gradient_vectors", []):
                gE.append(rec["g_expert"]); gR.append(rec["g_rl"]); it.append(i)
            print(f"  seed{seed} iter{i} captured={len(gE)}", flush=True)
        store[seed] = {"gE": np.stack(gE), "gR": np.stack(gR), "iter": np.array(it)}
    np.savez_compressed(ROOT / "results/g2_gradients.npz",
                        **{f"{k}_{s}": v[k] for s, v in store.items() for k in ("gE", "gR", "iter")})
    return store


def cos(a, b):
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    return np.sum(a * b, axis=-1) / np.maximum(na * nb, 1e-30)


def main():
    store = collect()
    rng = np.random.default_rng(0)
    true, sh_t, sh_s = {}, {}, {}
    seeds = list(store)
    for s in seeds:
        E, R, it = store[s]["gE"], store[s]["gR"], store[s]["iter"]
        true[s] = cos(E, R)
        # cross-ITERATION shuffle inside the same seed
        perm = rng.permutation(len(E))
        bad = perm == np.arange(len(E))
        perm[bad] = (perm[bad] + 1) % len(E)
        sh_t[s] = cos(E, R[perm])
        # cross-SEED shuffle at the same position
        other = [o for o in seeds if o != s]
        o = other[rng.integers(len(other))]
        n = min(len(E), len(store[o]["gR"]))
        sh_s[s] = cos(E[:n], store[o]["gR"][:n])

    T, ST, SS = (np.concatenate([d[s] for s in seeds]) for d in (true, sh_t, sh_s))
    d = store[seeds[0]]["gE"].shape[1]
    print("\n" + "=" * 96)
    print(f"G2 EMPIRICAL NULL   d={d}   n_true={len(T)}  n_shuffle_iter={len(ST)}  n_shuffle_seed={len(SS)}")
    print("=" * 96)
    for name, v in [("true pairing", T), ("shuffled across iterations", ST), ("shuffled across seeds", SS)]:
        print(f"  {name:<30} median={np.median(v):+.5f}  mean={np.mean(v):+.5f}  "
              f"sd={np.std(v):.5f}  P(cos<0)={np.mean(v < 0):.3f}")
    print(f"  {'random-vector baseline 1/sqrt(d)':<30} sd={d**-0.5:.5f}")

    def boot(a, b, B=5000):
        out = []
        for _ in range(B):
            pick = rng.integers(0, len(seeds), len(seeds))
            x = np.concatenate([a[seeds[p]] for p in pick])
            y = np.concatenate([b[seeds[p]] for p in pick])
            out.append(np.median(x) - np.median(y))
        return np.array(out)

    print("\n  Delta = median(true) - median(shuffle), cluster bootstrap over the 3 seeds (B=5000)")
    for name, sh in [("vs cross-iteration", sh_t), ("vs cross-seed", sh_s)]:
        b = boot(true, sh)
        lo, hi = np.percentile(b, [2.5, 97.5])
        mu = np.median(T) - np.median(np.concatenate([sh[s] for s in seeds]))
        verdict = "INFORMATIVE (CI excludes 0)" if lo > 0 or hi < 0 else "NOT DISTINGUISHABLE FROM NULL"
        print(f"    {name:<22} Delta={mu:+.5f}  CI95=[{lo:+.5f},{hi:+.5f}]   {verdict}")

    json.dump({"n_true": int(len(T)), "median_true": float(np.median(T)),
               "median_shuffle_iter": float(np.median(ST)),
               "median_shuffle_seed": float(np.median(SS)),
               "sd_true": float(np.std(T)), "random_baseline_sd": float(d ** -0.5)},
              open(ROOT / "results/g2_summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
