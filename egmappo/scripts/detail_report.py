from __future__ import annotations
import glob, json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent.parent / "results/formal_v3_valid"
ORDER = ["mappo","rs","eg_lo","eg_hi","egv3_lo","egv3_hi","egv3_lo_enc","egv3_hi_enc","eg_hi_enc"]
ACT = ['H_PORT','PORT','STRGT','S_STB','H_STB']
T = {2:12.706, 3:4.303, 4:3.182, 5:2.776}

def load(arm):
    out={}
    for f in sorted(glob.glob(str(BASE/arm/"*_seed*.json"))):
        d=json.load(open(f)); out[d["seed"]]=d
    return out

runs={a:load(a) for a in ORDER}
runs={a:v for a,v in runs.items() if v}

for arm,rs in runs.items():
    meta=json.loads((BASE/arm/"arm.json").read_text()) if (BASE/arm/"arm.json").exists() else {}
    print("="*118)
    print(f"ARM  {arm}   method={meta.get('method')}  kappa={meta.get('kappa')}  kappa0={meta.get('kappa0')}  "
          f"rho0={meta.get('rho0')}  config={meta.get('config')}  n={len(rs)}/5")
    print("="*118)
    print(f"{'seed':>5}{'AUC':>8}{'succ':>7}{'coll':>7}{'comp':>7} | {'head_on s/c/p':>17}{'crossing s/c/p':>19}{'overtake s/c/p':>19} | "
          f"{'cov':>6}{'agrMax':>7}{'agrFin':>7}")
    for s,d in rs.items():
        m=d["metrics"]; fe=d["final_evaluation"]; be=fe.get("by_encounter",{})
        cur=d["curve"]; ag=[p.get("agreement",0.0) for p in cur]; cv=[p.get("coverage",0.0) for p in cur]
        def cell(e):
            v=be.get(e)
            return "  --  " if not v else f"{v['success_rate']:.2f}/{v['collision_rate']:.2f}/{v['compliance_mean']:.2f}"
        print(f"{s:>5}{m['auc']:>8.3f}{m['success_rate']:>7.3f}{m['collision_rate']:>7.3f}{m['compliance_mean']:>7.3f} | "
              f"{cell('head_on'):>17}{cell('crossing'):>19}{cell('overtaking'):>19} | "
              f"{np.mean(cv):>6.3f}{max(ag):>7.3f}{ag[-1]:>7.3f}")
    a=np.array([[d["metrics"][k] for k in ["auc","success_rate","collision_rate","compliance_mean"]] for d in rs.values()])
    print(f"{'MEAN':>5}{a[:,0].mean():>8.3f}{a[:,1].mean():>7.3f}{a[:,2].mean():>7.3f}{a[:,3].mean():>7.3f}")
    if len(rs)>1:
        print(f"{'SD':>5}{a[:,0].std(ddof=1):>8.3f}{a[:,1].std(ddof=1):>7.3f}{a[:,2].std(ddof=1):>7.3f}{a[:,3].std(ddof=1):>7.3f}")
    # action distribution per seed
    print(f"\n  final greedy action distribution (60 eval episodes)")
    print(f"  {'seed':>5}" + "".join(f"{n:>8}" for n in ACT) + "     eval success curve (every 5 iters)")
    for s,d in rs.items():
        ac=np.array(d["final_evaluation"]["action_counts"],float); ac/=ac.sum()
        ev=[p["evaluation"]["success_rate"] for p in d["curve"] if "evaluation" in p]
        print(f"  {s:>5}" + "".join(f"{v:>8.3f}" for v in ac) + "     " + " ".join(f"{v:.2f}" for v in ev))
    # guidance diagnostics
    key = "egv3_guidance" if meta.get("method")=="EGV3" else ("gradient_cap" if meta.get("method")=="EG" else None)
    if key:
        print(f"\n  guidance diagnostics ({key}) at iters 0/9/19/29/39/49")
        for s,d in rs.items():
            cur=d["curve"]; line=[]
            for i in (0,9,19,29,39,49):
                g=cur[i].get(key,{})
                if key=="egv3_guidance":
                    line.append(f"k={g.get('kappa_t',0):.4f},post={g.get('post_ratio',{}).get('median') or 0:.4f},proj={g.get('projection_fraction',0):.2f}")
                else:
                    line.append(f"b={cur[i].get('beta',0):.3f},eff={g.get('effective_ratio',{}).get('median') or 0:.5f},capA={g.get('cap_active_fraction',0):.2f}")
            print(f"  {s:>5}  " + " | ".join(line))
    # provenance
    d0=next(iter(rs.values()))
    print(f"\n  provenance: commit={d0['git_commit'][:8]} dirty={d0['source']['git_dirty']} "
          f"config_sha={d0['config_sha256'][:12]} magnitude_mode={d0['expert_magnitude_mode']}")
    print(f"              runner_methods={d0['method_identity']['runner_methods']} "
          f"flag_keys={d0['method_identity']['flag_keys']} log_expert_only={d0['method_identity']['log_expert_only']}")
    print(f"              torch={d0['runtime']['torch_version']} numpy={d0['runtime']['numpy_version']} device={d0['runtime']['device']}")
    print(f"  initial_actor_sha256 (must match across arms for the same seed):")
    for s,d in rs.items():
        print(f"              seed{s}: {d['initial_actor_sha256'][:24]}  final={d['final_actor_sha256'][:16]}")
    print()

# ---- paired vs MAPPO ----
if "mappo" in runs:
    base=runs["mappo"]
    print("="*118); print("PAIRED DELTAS vs MAPPO (same train seed)"); print("="*118)
    for arm,rs in runs.items():
        if arm=="mappo": continue
        common=[s for s in rs if s in base]
        if len(common)<2: continue
        t=T.get(len(common),2.776)
        print(f"\n-- {arm}  (n={len(common)}, seeds {common}, t={t}) --")
        print(f"{'metric':<12}" + "".join(f"{'s'+str(s):>9}" for s in common) + f"{'mean':>9}{'sd':>8}{'95% CI':>20}   verdict")
        for k,lab in [("auc","AUC"),("success_rate","success"),("collision_rate","collision"),("compliance_mean","compliance")]:
            d=np.array([rs[s]["metrics"][k]-base[s]["metrics"][k] for s in common])
            mu,sd=d.mean(), d.std(ddof=1); hw=t*sd/np.sqrt(len(d))
            print(f"{lab:<12}" + "".join(f"{v:>+9.3f}" for v in d) +
                  f"{mu:>+9.3f}{sd:>8.3f}{f'[{mu-hw:+.3f},{mu+hw:+.3f}]':>20}   " +
                  ("SIGNIFICANT" if abs(mu)>hw else "not significant"))
