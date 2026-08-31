"""Pre-commit guard: is the repository actually complete and self-consistent?

Written after the C7 implementation was found to be missing from the repository
for several rounds while its results were being reported. Run this before every
commit; any FAIL means the tree does not match the results it ships.
"""
from __future__ import annotations
import hashlib, importlib, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OK, FAIL = "  OK  ", " FAIL "
issues: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"[{OK if ok else FAIL}] {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        issues.append(name)
    return ok


REQUIRED = [
    # the three that were missing for several rounds
    "egmappo/algo/egv3_guidance.py",
    "egmappo/env/hard_scenarios.py",
    "egmappo/eval/colregs_compliance.py",
    # everything else the results depend on
    "egmappo/algo/mappo.py", "egmappo/algo/eg_loss.py", "egmappo/algo/rs_reward.py",
    "egmappo/env/multiship_env.py", "egmappo/env/scenarios.py", "egmappo/env/colregs.py",
    "egmappo/env/kinematics.py", "egmappo/eval/evaluator.py", "egmappo/eval/metrics.py",
    "egmappo/expert/rule_expert.py", "egmappo/train/runner.py",
    "scripts/identity_gate.py", "scripts/run_matrix.py", "scripts/hard_eval.py",
    "tests/test_c_fixes.py", "tests/test_colregs_compliance.py", "tests/test_hard_scenarios.py",
    "configs/v3_formal_fixed.yaml", "configs/v3_formal_enc.yaml",
    "PROVENANCE.md",
]


def main() -> int:
    print("=" * 74)
    print("verify_sync — run before every commit")
    print("=" * 74)

    missing = [p for p in REQUIRED if not (ROOT / p).exists()]
    check("required files present", not missing, f"missing: {missing}" if missing else f"{len(REQUIRED)} files")

    sys.path.insert(0, str(ROOT))
    try:
        runner = importlib.import_module("egmappo.train.runner")
        methods = sorted(runner.METHOD_FLAGS)
        check("runner exposes all four methods", methods == ["EG", "EGV3", "MAPPO", "RS"], str(methods))
    except Exception as e:
        check("runner imports", False, repr(e))
        methods = []

    try:
        expert_mod = importlib.import_module("egmappo.expert.rule_expert")
        e = expert_mod.RuleExpert(n_neighbors=1, magnitude_mode="encounter")
        check("C7 encounter-conditioned expert available", hasattr(e, "ENCOUNTER_MAGNITUDE"),
              str({k.value: v for k, v in e.ENCOUNTER_MAGNITUDE.items()}))
    except Exception as e:
        check("C7 expert available", False, repr(e))

    r = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-q", "--no-header"],
                       cwd=ROOT, capture_output=True, text=True)
    tail = (r.stdout or r.stderr).strip().splitlines()[-1] if (r.stdout or r.stderr) else ""
    check("test suite passes", r.returncode == 0, tail)

    # checkpoints must exist AND their weights must match what the run JSON claims
    bad, n_ck = [], 0
    for arm_dir in sorted((ROOT / "results/formal_v3_valid").glob("*")) if (ROOT / "results/formal_v3_valid").exists() else []:
        if not arm_dir.is_dir():
            continue
        for ck in sorted(arm_dir.glob("*_seed*.pt")):
            if "_iter" in ck.name:
                continue
            js = ck.with_suffix(".json")
            if not js.exists():
                bad.append(f"{ck.name}: no run JSON"); continue
            n_ck += 1
            try:
                import torch
                blob = torch.load(ck, map_location="cpu", weights_only=False)
                d = hashlib.sha256()
                for k, t in blob["actor"].items():
                    c = t.detach().cpu().contiguous()
                    d.update(k.encode()); d.update(str(c.dtype).encode())
                    d.update(str(tuple(c.shape)).encode()); d.update(c.numpy().tobytes())
                want = json.loads(js.read_text()).get("final_actor_sha256")
                if want and d.hexdigest() != want:
                    bad.append(f"{ck.name}: actor hash != final_actor_sha256 in run JSON")
            except Exception as ex:
                bad.append(f"{ck.name}: {ex!r}")
    check("checkpoints match their run JSON", not bad, f"{n_ck} checkpoints" if not bad else str(bad[:3]))

    strays = [p.name for p in ROOT.glob("*.tar.gz")]
    check("no source tarballs left in the tree", not strays,
          f"remove: {strays}" if strays else "")

    print("=" * 74)
    if issues:
        print(f"RESULT: {len(issues)} FAILING CHECK(S) — do not commit")
        for i in issues:
            print(f"  - {i}")
        return 1
    print("RESULT: all checks passed — safe to commit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
