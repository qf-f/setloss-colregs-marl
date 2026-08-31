"""Formal matrix for the first VALID EG-v3 evaluation.

Arms are matched on the INITIAL EFFECTIVE GUIDANCE RATIO rho0 = ||g_guidance||/||g_RL||
at t=0, because after the C3 fix the two variants parameterise it differently:
    EG-v2 : rho0 = beta0 * kappa          (beta0 = 0.5)   -> kappa = 2*rho0
    EG-v3 : rho0 = kappa0                                  -> kappa0 = rho0
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from egmappo.train.runner import run_experiment

ROOT = Path(__file__).resolve().parent.parent
CFG_FIXED = ROOT / "configs/v3_formal_fixed.yaml"
CFG_ENC = ROOT / "configs/v3_formal_enc.yaml"
SEEDS = [51, 52, 53, 54, 55, 56, 57, 58, 59, 60]

ARMS = [
    # name,          method,  config,     kappa(EG), kappa0(EGV3), rho0
    ("mappo",        "MAPPO", CFG_FIXED,  None,  None,  None),
    ("rs",           "RS",    CFG_FIXED,  None,  None,  None),
    ("eg_lo",        "EG",    CFG_FIXED,  0.05,  None,  0.025),
    ("eg_hi",        "EG",    CFG_FIXED,  1.00,  None,  0.500),
    ("egv3_lo",      "EGV3",  CFG_FIXED,  None,  0.025, 0.025),
    ("egv3_hi",      "EGV3",  CFG_FIXED,  None,  0.500, 0.500),
    ("egv3_hi_enc",  "EGV3",  CFG_ENC,    None,  0.500, 0.500),
    # supplementary: does C7 help on its own, or only rescue strong guidance?
    ("egv3_lo_enc",  "EGV3",  CFG_ENC,    None,  0.025, 0.025),
    # supplementary: is the C7 benefit specific to v3's projection, or generic?
    ("eg_hi_enc",    "EG",    CFG_ENC,    1.00,  None,  0.500),
]

def main():
    only = sys.argv[1:] or [a[0] for a in ARMS]
    out_root = ROOT / "results/formal_v3_diverse"
    for name, method, cfg, kappa, kappa0, rho0 in ARMS:
        if name not in only:
            continue
        d = out_root / name
        d.mkdir(parents=True, exist_ok=True)
        for seed in SEEDS:
            tag = f"{name}/{method.lower()}_seed{seed}"
            if (d / f"{method.lower()}_seed{seed}.json").exists():
                print(f"[skip] {tag}", flush=True); continue
            t = time.time()
            r = run_experiment(
                method=method, seed=seed, config_path=cfg, output_dir=d,
                eg_gradient_cap_kappa_override=kappa,
                egv3_kappa0_override=kappa0,
            )
            m = r["metrics"]
            print(f"[done] {tag} rho0={rho0} {time.time()-t:.0f}s "
                  f"auc={m['auc']:.3f} succ={m['success_rate']:.3f} "
                  f"coll={m['collision_rate']:.3f} comp={m['compliance_mean']:.3f}", flush=True)
        (d / "arm.json").write_text(json.dumps(
            {"arm": name, "method": method, "config": cfg.name,
             "kappa": kappa, "kappa0": kappa0, "rho0": rho0, "seeds": SEEDS}, indent=2) + "\n")

if __name__ == "__main__":
    main()
