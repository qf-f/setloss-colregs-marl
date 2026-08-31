from __future__ import annotations

import json

import pytest

from scripts.hard_eval_confirm5 import (
    checkpoint_specs,
    is_complete_run,
)


def _write_frozen_run(root, method: str, seed: int) -> None:
    stem = f"{method.lower()}_seed{seed}"
    run_dir = root / stem
    run_dir.mkdir()
    (run_dir / f"{stem}.pt").write_bytes(b"checkpoint")
    (run_dir / f"{stem}.json").write_text(
        json.dumps({"method": method, "seed": seed}), encoding="utf-8"
    )


def test_checkpoint_specs_selects_only_requested_frozen_runs(tmp_path) -> None:
    for method in ("MAPPO", "EG", "SETLOSS"):
        for seed in (21, 22):
            _write_frozen_run(tmp_path, method, seed)

    specs = checkpoint_specs(
        tmp_path,
        methods=("MAPPO", "EG", "SETLOSS"),
        seeds=(21, 22),
    )

    assert [(spec.method, spec.seed) for spec in specs] == [
        ("MAPPO", 21),
        ("EG", 21),
        ("SETLOSS", 21),
        ("MAPPO", 22),
        ("EG", 22),
        ("SETLOSS", 22),
    ]
    assert all("_iter" not in spec.checkpoint.name for spec in specs)


def test_checkpoint_specs_rejects_metadata_mismatch(tmp_path) -> None:
    _write_frozen_run(tmp_path, "MAPPO", 21)
    metadata = tmp_path / "mappo_seed21" / "mappo_seed21.json"
    metadata.write_text(json.dumps({"method": "EG", "seed": 21}), encoding="utf-8")

    with pytest.raises(ValueError, match="metadata mismatch"):
        checkpoint_specs(tmp_path, methods=("MAPPO",), seeds=(21,))


def test_checkpoint_specs_accepts_flat_shield_distill_run(tmp_path) -> None:
    stem = "shield_distill_seed27"
    (tmp_path / f"{stem}.pt").write_bytes(b"checkpoint")
    (tmp_path / f"{stem}.json").write_text(
        json.dumps({"method": "SHIELD_DISTILL", "seed": 27}),
        encoding="utf-8",
    )

    specs = checkpoint_specs(
        tmp_path,
        methods=("SHIELD_DISTILL",),
        seeds=(27,),
    )

    assert len(specs) == 1
    assert specs[0].checkpoint == tmp_path / f"{stem}.pt"


def test_complete_run_requires_exact_frozen_suite_identity(tmp_path) -> None:
    output = tmp_path / "setloss_seed21.json"
    payload = {
        "method": "SETLOSS",
        "seed": 21,
        "suite": {
            "difficulties": [0.0, 0.2],
            "orientations": ["axis", "random"],
            "kinds": ["head_on", "crossing", "overtaking"],
            "per_cell": 2,
        },
        "episodes": [{"scenario_seed": seed} for seed in range(24)],
    }
    output.write_text(json.dumps(payload), encoding="utf-8")

    assert is_complete_run(
        output,
        method="SETLOSS",
        seed=21,
        difficulties=(0.0, 0.2),
        orientations=("axis", "random"),
        kinds=("head_on", "crossing", "overtaking"),
        per_cell=2,
    )
    assert not is_complete_run(
        output,
        method="SETLOSS",
        seed=21,
        difficulties=(0.0, 0.2),
        orientations=("axis", "random"),
        kinds=("head_on", "crossing", "overtaking"),
        per_cell=3,
    )
