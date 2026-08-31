"""Re-score FROZEN checkpoints with the new process-based COLREGs metric.

No retraining: the actor weights are loaded verbatim from the .pt files, so the
policies are byte-identical to the ones the original table was computed from.
"""
from __future__ import annotations
import glob, json, sys
from pathlib import Path
import torch, yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from egmappo.algo.mappo import MAPPO
from egmappo.env.multiship_env import MultiShipEnv
from egmappo.eval.evaluator import evaluate_policy
from egmappo.train.runner import _environment, _state_dict_sha256, evaluation_environment_kwargs

FROZEN = Path("/work/frozen/formal_v3_valid")
OUT = ROOT / "results/reeval_process_compliance"
AUDIT = (4000, 4001, 4002)   # one of each encounter type


def main():
    cfg = yaml.safe_load((ROOT / "configs/v3_formal_fixed.yaml").read_text())
    eval_seeds = cfg["experiment"]["eval_scenario_seeds"]
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for arm_dir in sorted(p for p in FROZEN.iterdir() if p.is_dir()):
        arm = arm_dir.name
        rows = []
        for ck in sorted(arm_dir.glob("*_seed*.pt")):
            if "_iter" in ck.name:
                continue
            blob = torch.load(ck, map_location="cpu", weights_only=False)
            env = _environment(cfg)
            algo = MAPPO(obs_dim=env.observation_space("agent_0").shape[0],
                         n_agents=env.n_ships, device="cpu")
            algo.actor.load_state_dict(blob["actor"])
            algo.critic.load_state_dict(blob["critic"])
            algo.actor.eval()
            # provenance: the loaded actor must match the frozen run's final hash
            src = json.loads((arm_dir / (ck.stem + ".json")).read_text())
            assert _state_dict_sha256(algo.actor) == src["final_actor_sha256"], \
                f"checkpoint/actor hash mismatch for {ck.name}"
            ev = evaluate_policy(algo, eval_seeds, env.n_ships,
                                 **evaluation_environment_kwargs(env),
                                 step_audit_seeds=AUDIT)
            rows.append({
                "arm": arm, "method": blob["method"], "seed": blob["seed"],
                "actor_sha256": src["final_actor_sha256"],
                "git_commit": src["git_commit"],
                "old_success": src["metrics"]["success_rate"],
                "old_collision": src["metrics"]["collision_rate"],
                "old_compliance_static": src["metrics"]["compliance_mean"],
                "new_success": ev["success_rate"],
                "new_collision": ev["collision_rate"],
                "new_compliance_static": ev["compliance_mean"],
                "rule_adherence": ev["rule_adherence_rate"],
                "compliant_success": ev["compliant_success_rate"],
                "failure_reasons": ev["adherence_failure_reasons"],
                "by_encounter": ev["by_encounter"],
                "step_audit": ev["step_audit"],
            })
            r = rows[-1]
            print(f"[{arm}/seed{blob['seed']}] succ={r['new_success']:.3f} coll={r['new_collision']:.3f} "
                  f"| static_comp {r['old_compliance_static']:.3f}->{r['new_compliance_static']:.3f} "
                  f"| RA={r['rule_adherence']:.3f} CS={r['compliant_success']:.3f}", flush=True)
        if rows:
            (OUT / f"{arm}.json").write_text(json.dumps(rows, indent=2) + "\n")
            summary[arm] = len(rows)
    print("wrote:", summary)


if __name__ == "__main__":
    main()
