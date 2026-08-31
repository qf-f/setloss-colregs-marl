"""C1: hard method-identity + provenance gate.

This is the check that would have caught the previous round's error, where a
table labelled 'EG-v3' was produced by a runner that had no EG-v3 code at all.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

REQUIRED_KEYS = {
    "method", "flags", "metrics", "final_evaluation", "config_sha256",
    "git_commit", "source", "runtime", "initial_actor_sha256",
    "final_actor_sha256", "final_checkpoint_sha256", "run_options",
    "expert_magnitude_mode", "method_identity",
}
# which runner flag must be True for each declared method
METHOD_FLAG = {"MAPPO": None, "RS": "use_rs", "EG": "use_eg", "EGV3": "use_egv3"}


def audit(run_dir: Path, declared_methods: list[str], expect_egv3: bool) -> dict:
    findings, runs = [], []
    for path in sorted(run_dir.glob("*.json")):
        if path.name in {"gate.json", "identity_gate.json", "arm.json"}:
            continue
        d = json.loads(path.read_text())
        if "method" not in d or "metrics" not in d:
            continue
        runs.append((path.name, d))

    if not runs:
        findings.append("NO_RUNS_FOUND")

    for name, d in runs:
        missing = REQUIRED_KEYS - set(d)
        if missing:
            findings.append(f"{name}: MISSING_PROVENANCE_KEYS {sorted(missing)}")
        method = d.get("method")
        if method not in declared_methods:
            findings.append(f"{name}: UNDECLARED_METHOD {method}")
        # the decisive check: the runner that wrote this file must know about EGV3
        identity = d.get("method_identity", {})
        if expect_egv3 and "EGV3" not in identity.get("runner_methods", []):
            findings.append(f"{name}: RUNNER_HAS_NO_EGV3 -> this is NOT an EG-v3 capable runner")
        if expect_egv3 and "use_egv3" not in identity.get("flag_keys", []):
            findings.append(f"{name}: FLAGS_HAVE_NO_use_egv3 {identity.get('flag_keys')}")
        # the flag that defines the method must actually be set
        want = METHOD_FLAG.get(method)
        flags = d.get("flags", {})
        if want and not flags.get(want):
            findings.append(f"{name}: METHOD_FLAG_MISMATCH {method} but {want}={flags.get(want)}")
        if method == "MAPPO" and any(flags.values()):
            findings.append(f"{name}: MAPPO_HAS_ACTIVE_FLAGS {flags}")
        if method == "EGV3" and d.get("egv3_kappa0") is None:
            findings.append(f"{name}: EGV3_WITHOUT_KAPPA0")
        if method == "EG" and d.get("eg_gradient_cap_kappa") is None:
            findings.append(f"{name}: EG_WITHOUT_KAPPA")
        src = d.get("source", {})
        if src.get("git_dirty"):
            findings.append(f"{name}: DIRTY_WORKTREE {src.get('git_status')[:5]}")

    commits = {d.get("git_commit") for _, d in runs}
    configs = {d.get("config_sha256") for _, d in runs}
    if len(commits) > 1:
        findings.append(f"MIXED_COMMITS {commits}")
    if len(configs) > 1:
        findings.append(f"MIXED_CONFIGS {configs}")

    found = sorted({d["method"] for _, d in runs})
    if found != sorted(declared_methods):
        findings.append(f"METHOD_SET_MISMATCH declared={sorted(declared_methods)} found={found}")

    return {
        "verdict": "IDENTITY_OK" if not findings else "INVALID_METHOD_IDENTITY",
        "run_count": len(runs),
        "methods_found": found,
        "declared_methods": sorted(declared_methods),
        "git_commit": sorted(c for c in commits if c),
        "config_sha256": sorted(c for c in configs if c),
        "findings": findings,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--expect-egv3", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    r = audit(a.run_dir, a.methods, a.expect_egv3)
    text = json.dumps(r, indent=2)
    print(text)
    (a.out or a.run_dir / "identity_gate.json").write_text(text + "\n", encoding="utf-8")
    return 0 if r["verdict"] == "IDENTITY_OK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
