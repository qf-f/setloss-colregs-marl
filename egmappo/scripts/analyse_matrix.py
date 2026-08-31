from __future__ import annotations
import glob, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "results/formal_v3_valid"
ORDER = ["mappo","rs","eg_lo","eg_hi","egv3_lo","egv3_hi","egv3_lo_enc","egv3_hi_enc","eg_hi_enc"]
T4 = 2.776  # t_{0.975,4}

def load(arm):
    rows=[]
    for f in sorted(glob.glob(str(BASE/arm/"*_seed*.json"))):
        d=json.load(open(f)); m=d["metrics"]
        fe=d["final_evaluation"]; ac=np.array(fe["action_counts"],float)
        cur=d["curve"]
        agree=[p.get("agreement",0.0) for p in cur]
        cov=[p.get("coverage",0.0) for p in cur]
        be=fe.get("by_encounter",{})
        rows.append(dict(seed=d["seed"], auc=m["auc"], succ=m["success_rate"],
                         coll=m["collision_rate"], comp=m["compliance_mean"],
                         act=ac/ac.sum(), agree_final=agree[-1], agree_max=max(agree),
                         cov=float(np.mean(cov)),
                         by_enc={k:(v["success_rate"],v["collision_rate"],v["compliance_mean"]) for k,v in be.items()},
                         dirty=bool(d.get("source",{}).get("git_dirty")),
                         commit=d.get("git_commit","")[:8],
                         magmode=d.get("expert_magnitude_mode"),
                         runner=",".join(d.get("method_identity",{}).get("runner_methods",[]))))
    return rows

def col(rows,k): return np.array([r[k] for r in rows],float)

data={a:load(a) for a in ORDER}
data={a:r for a,r in data.items() if r}

print("="*100)
print("AGGREGATE (mean over seeds, n in brackets)")
print(f"{'arm':<14}{'n':>3}{'AUC':>18}{'success':>16}{'collision':>16}{'compliance':>16}")
for a,r in data.items():
    f=lambda k:(col(r,k).mean(), col(r,k).std(ddof=1) if len(r)>1 else 0.0)
    print(f"{a:<14}{len(r):>3}" + "".join(f"{m:>11.3f}+-{s:<5.3f}" for m,s in [f('auc'),f('succ'),f('coll'),f('comp')]))

if "mappo" in data:
    base={r["seed"]:r for r in data["mappo"]}
    print("\n"+"="*100)
    print("PAIRED vs MAPPO  (same train seed; 95% CI = mean +- 2.776*sd/sqrt(n))")
    print(f"{'arm':<14}{'metric':<12}{'delta':>9}{'95% CI':>22}   verdict")
    for a,r in data.items():
        if a=="mappo": continue
        common=[x for x in r if x["seed"] in base]
        if len(common)<2: continue
        for k,label in [("auc","AUC"),("succ","success"),("coll","collision"),("comp","compliance")]:
            d=np.array([x[k]-base[x["seed"]][k] for x in common])
            mu,sd=d.mean(),d.std(ddof=1); hw=T4*sd/np.sqrt(len(d))
            sig="SIGNIFICANT" if abs(mu)>hw else "not significant"
            print(f"{a:<14}{label:<12}{mu:>+9.3f}{f'[{mu-hw:+.3f},{mu+hw:+.3f}]':>22}   {sig}")

print("\n"+"="*100)
print("EXPERT DIAGNOSTICS")
names=['HARD_PORT','PORT','STRAIGHT','SOFT_STBD','HARD_STBD']
print(f"{'arm':<14}{'coverage':>9}{'agree_max':>10}{'agree_fin':>10}   " + "".join(f"{n:>11}" for n in names))
for a,r in data.items():
    act=np.mean([x["act"] for x in r],axis=0)
    print(f"{a:<14}{np.mean([x['cov'] for x in r]):>9.3f}{np.mean([x['agree_max'] for x in r]):>10.3f}"
          f"{np.mean([x['agree_final'] for x in r]):>10.3f}   " + "".join(f"{v:>11.3f}" for v in act))

print("\n"+"="*100)
print("BY ENCOUNTER (final eval, mean over seeds): success / collision / compliance")
encs=["head_on","crossing","overtaking"]
print(f"{'arm':<14}" + "".join(f"{e:>26}" for e in encs))
for a,r in data.items():
    cells=[]
    for e in encs:
        v=[x["by_enc"].get(e) for x in r if x["by_enc"].get(e)]
        cells.append("  -  " if not v else "{:.2f}/{:.2f}/{:.2f}".format(*np.mean(v,axis=0)))
    print(f"{a:<14}" + "".join(f"{c:>26}" for c in cells))

print("\n"+"="*100)
print("PROVENANCE")
for a,r in data.items():
    print(f"{a:<14} commits={sorted({x['commit'] for x in r})} dirty={any(x['dirty'] for x in r)} "
          f"magnitude_mode={sorted({x['magmode'] for x in r})} runner_methods={sorted({x['runner'] for x in r})}")
