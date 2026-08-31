"""Provenance gate for the C7 matched-trajectory audit.

This command deliberately stops before replay when the exact C7 checkpoints
used by the harder evaluation cannot be linked to the formal-run hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tarfile
from typing import Any


C7_ARM = "egv3_lo_enc"
C7_CONFIG = "configs/v3_formal_enc.yaml"
REQUIRED_SOURCE_MEMBERS = (
    "egmappo/expert/rule_expert.py",
    "egmappo/algo/egv3_guidance.py",
    "egmappo/eval/colregs_compliance.py",
)
REQUIRED_HARD_MEMBERS = (
    "results/hard_eval.json",
    "egmappo/env/hard_scenarios.py",
    "scripts/hard_eval.py",
)
NONRUNTIME_DIRTY_PATHS = {
    "?? egmappo/scripts/coverage_decomposition.py",
    "?? egmappo/scripts/gate_g2_cosine_null.py",
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_member(archive: tarfile.TarFile, name: str) -> bytes:
    extracted = archive.extractfile(name)
    if extracted is None:
        raise ValueError(f"archive member is not a regular file: {name}")
    return extracted.read()


def _load_formal_records(formal_bundle: Path) -> list[dict[str, Any]]:
    prefix = f"results/formal_v3_valid/{C7_ARM}/egv3_seed"
    records = []
    with tarfile.open(formal_bundle, "r:gz") as archive:
        for member in archive.getmembers():
            if member.isfile() and member.name.startswith(prefix) and member.name.endswith(".json"):
                records.append(json.loads(_read_member(archive, member.name)))
    return sorted(records, key=lambda record: int(record["seed"]))


def build_preflight_report(
    *,
    source_bundle: Path,
    formal_bundle: Path,
    hard_bundle: Path,
    checkpoint_root: Path,
) -> dict[str, Any]:
    source_bundle = Path(source_bundle)
    formal_bundle = Path(formal_bundle)
    hard_bundle = Path(hard_bundle)
    checkpoint_root = Path(checkpoint_root)
    errors: list[str] = []

    source_status = "PASS"
    config_bytes = b""
    try:
        with tarfile.open(source_bundle, "r:gz") as archive:
            names = set(archive.getnames())
            missing = [name for name in (C7_CONFIG, *REQUIRED_SOURCE_MEMBERS) if name not in names]
            if missing:
                raise ValueError(f"source bundle missing: {', '.join(missing)}")
            config_bytes = _read_member(archive, C7_CONFIG)
    except (OSError, tarfile.TarError, ValueError) as exc:
        source_status = "FAIL"
        errors.append(str(exc))

    hard_status = "PASS"
    try:
        with tarfile.open(hard_bundle, "r:gz") as archive:
            names = set(archive.getnames())
            missing = [name for name in REQUIRED_HARD_MEMBERS if name not in names]
            if missing:
                raise ValueError(f"hard bundle missing: {', '.join(missing)}")
    except (OSError, tarfile.TarError, ValueError) as exc:
        hard_status = "FAIL"
        errors.append(str(exc))

    try:
        records = _load_formal_records(formal_bundle)
    except (OSError, tarfile.TarError, ValueError, KeyError, json.JSONDecodeError) as exc:
        records = []
        errors.append(f"cannot load C7 formal records: {exc}")
    if not records:
        errors.append("no C7 formal records found")

    config_sha = _sha256(config_bytes) if config_bytes else None
    config_ok = bool(records and config_sha) and all(
        record.get("config_sha256") == config_sha for record in records
    )
    source_metadata_ok = bool(records) and all(
        record.get("method") == "EGV3"
        and record.get("expert_magnitude_mode") == "encounter"
        and record.get("source", {}).get("git_commit") == record.get("git_commit")
        for record in records
    )
    dirty_paths = sorted(
        {
            path
            for record in records
            for path in record.get("source", {}).get("git_status", [])
        }
    )
    runtime_dirty_paths = [path for path in dirty_paths if path not in NONRUNTIME_DIRTY_PATHS]
    run_provenance_clean = bool(records) and all(
        record.get("source", {}).get("git_dirty") is False for record in records
    )
    source_provenance_ok = source_metadata_ok and not runtime_dirty_paths
    if not config_ok:
        errors.append("C7 config hash does not match all formal records")
    if not source_provenance_ok:
        errors.append("C7 runtime method/source provenance mismatch")

    checkpoint_rows = []
    checkpoint_ok = bool(records)
    for record in records:
        seed = int(record["seed"])
        expected = checkpoint_root / C7_ARM / f"egv3_seed{seed}.pt"
        expected_sha = record.get("final_checkpoint_sha256")
        if "egv3_repaired" in {part.lower() for part in expected.parts}:
            status = "OLD_PATH_REJECTED"
        elif not expected.is_file():
            status = "MISSING"
        elif not expected_sha:
            status = "MISSING_EXPECTED_SHA"
        elif _file_sha256(expected) != expected_sha:
            status = "SHA_MISMATCH"
        else:
            status = "PASS"
        checkpoint_ok = checkpoint_ok and status == "PASS"
        checkpoint_rows.append(
            {
                "seed": seed,
                "expected_path": expected.as_posix(),
                "expected_sha256": expected_sha,
                "status": status,
            }
        )

    identity_ok = (
        source_status == "PASS"
        and hard_status == "PASS"
        and config_ok
        and source_provenance_ok
        and checkpoint_ok
    )
    return {
        "C7_IDENTITY": "PASS" if identity_ok else "FAIL",
        "C7_SOURCE_IDENTITY": "PASS" if source_status == "PASS" and source_provenance_ok else "FAIL",
        "C7_CONFIG_IDENTITY": "PASS" if config_ok else "FAIL",
        "RUN_PROVENANCE_CLEAN": "PASS" if run_provenance_clean else "FAIL",
        "HARD_SUITE_IDENTITY": hard_status,
        "HARD_EVAL_CHECKPOINT_LINK": "PASS" if checkpoint_ok else "FAIL",
        "source_bundle": source_bundle.as_posix(),
        "source_bundle_sha256": _file_sha256(source_bundle) if source_bundle.is_file() else None,
        "formal_bundle": formal_bundle.as_posix(),
        "hard_bundle": hard_bundle.as_posix(),
        "config_sha256": config_sha,
        "training_commit": records[0].get("git_commit") if records else None,
        "expert_implementation": "RuleExpert(magnitude_mode=encounter)",
        "guidance_implementation": "EGV3 projected+capped guidance, kappa0=0.025",
        "nonruntime_dirty_paths": [path for path in dirty_paths if path in NONRUNTIME_DIRTY_PATHS],
        "runtime_dirty_paths": runtime_dirty_paths,
        "checkpoints": checkpoint_rows,
        "errors": errors,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-bundle", type=Path, default=Path("egmappo_fixed_src.tar.gz"))
    parser.add_argument(
        "--formal-bundle", type=Path, default=Path("results/formal_matrix_results.tar.gz")
    )
    parser.add_argument(
        "--hard-bundle", type=Path, default=Path("results/hard_eval_bundle.tar.gz")
    )
    parser.add_argument(
        "--checkpoint-root", type=Path, default=Path("results/formal_v3_valid")
    )
    parser.add_argument("--output", type=Path, default=Path("results/c7_audit_preflight.json"))
    return parser


def main() -> int:
    args = _parser().parse_args()
    report = build_preflight_report(
        source_bundle=args.source_bundle,
        formal_bundle=args.formal_bundle,
        hard_bundle=args.hard_bundle,
        checkpoint_root=args.checkpoint_root,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["C7_IDENTITY"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
