import hashlib
import io
import json
import tarfile

from scripts.c7_audit import build_preflight_report


def _write_tar(path, members):
    with tarfile.open(path, "w:gz") as archive:
        for name, payload in members.items():
            data = payload if isinstance(payload, bytes) else payload.encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


def test_preflight_reports_missing_latest_checkpoints_without_falling_back_to_old_results(tmp_path):
    config = b"expert:\n  magnitude_mode: encounter\n  egv3_kappa0: 0.025\n"
    checkpoint = b"frozen-c7-checkpoint"
    formal = {
        "method": "EGV3",
        "seed": 51,
        "config_sha256": hashlib.sha256(config).hexdigest(),
        "git_commit": "e9745ce",
        "source": {"git_commit": "e9745ce", "git_dirty": False},
        "final_checkpoint_sha256": hashlib.sha256(checkpoint).hexdigest(),
        "expert_magnitude_mode": "encounter",
        "run_options": {"egv3_kappa0": 0.025},
    }
    source_bundle = tmp_path / "source.tar.gz"
    formal_bundle = tmp_path / "formal.tar.gz"
    hard_bundle = tmp_path / "hard.tar.gz"
    checkpoint_root = tmp_path / "formal_v3_valid"
    checkpoint_root.mkdir()
    _write_tar(
        source_bundle,
        {
            "configs/v3_formal_enc.yaml": config,
            "egmappo/expert/rule_expert.py": "class RuleExpert: pass\n",
            "egmappo/algo/egv3_guidance.py": "def capped_guidance(): pass\n",
            "egmappo/eval/colregs_compliance.py": "class RuleAdherenceSpec: pass\n",
        },
    )
    _write_tar(
        formal_bundle,
        {"results/formal_v3_valid/egv3_lo_enc/egv3_seed51.json": json.dumps(formal)},
    )
    _write_tar(
        hard_bundle,
        {
            "results/hard_eval.json": "{}",
            "egmappo/env/hard_scenarios.py": "def hard_suite(): pass\n",
            "scripts/hard_eval.py": "# frozen hard evaluator\n",
        },
    )

    report = build_preflight_report(
        source_bundle=source_bundle,
        formal_bundle=formal_bundle,
        hard_bundle=hard_bundle,
        checkpoint_root=checkpoint_root,
    )

    assert report["C7_SOURCE_IDENTITY"] == "PASS"
    assert report["C7_CONFIG_IDENTITY"] == "PASS"
    assert report["HARD_EVAL_CHECKPOINT_LINK"] == "FAIL"
    assert report["C7_IDENTITY"] == "FAIL"
    assert report["checkpoints"][0]["expected_path"].endswith(
        "formal_v3_valid/egv3_lo_enc/egv3_seed51.pt"
    )
    assert report["checkpoints"][0]["status"] == "MISSING"


def test_preflight_passes_when_latest_checkpoint_matches_formal_sha(tmp_path):
    config = b"expert:\n  magnitude_mode: encounter\n  egv3_kappa0: 0.025\n"
    checkpoint = b"frozen-c7-checkpoint"
    formal = {
        "method": "EGV3",
        "seed": 51,
        "config_sha256": hashlib.sha256(config).hexdigest(),
        "git_commit": "e9745ce",
        "source": {"git_commit": "e9745ce", "git_dirty": False},
        "final_checkpoint_sha256": hashlib.sha256(checkpoint).hexdigest(),
        "expert_magnitude_mode": "encounter",
    }
    source_bundle = tmp_path / "source.tar.gz"
    formal_bundle = tmp_path / "formal.tar.gz"
    hard_bundle = tmp_path / "hard.tar.gz"
    checkpoint_root = tmp_path / "formal_v3_valid"
    checkpoint_path = checkpoint_root / "egv3_lo_enc" / "egv3_seed51.pt"
    checkpoint_path.parent.mkdir(parents=True)
    checkpoint_path.write_bytes(checkpoint)
    _write_tar(
        source_bundle,
        {
            "configs/v3_formal_enc.yaml": config,
            "egmappo/expert/rule_expert.py": "class RuleExpert: pass\n",
            "egmappo/algo/egv3_guidance.py": "def capped_guidance(): pass\n",
            "egmappo/eval/colregs_compliance.py": "class RuleAdherenceSpec: pass\n",
        },
    )
    _write_tar(
        formal_bundle,
        {"results/formal_v3_valid/egv3_lo_enc/egv3_seed51.json": json.dumps(formal)},
    )
    _write_tar(
        hard_bundle,
        {
            "results/hard_eval.json": "{}",
            "egmappo/env/hard_scenarios.py": "def hard_suite(): pass\n",
            "scripts/hard_eval.py": "# frozen hard evaluator\n",
        },
    )

    report = build_preflight_report(
        source_bundle=source_bundle,
        formal_bundle=formal_bundle,
        hard_bundle=hard_bundle,
        checkpoint_root=checkpoint_root,
    )

    assert report["C7_IDENTITY"] == "PASS"
    assert report["HARD_EVAL_CHECKPOINT_LINK"] == "PASS"
    assert report["checkpoints"][0]["status"] == "PASS"


def test_preflight_rejects_old_egv3_repaired_checkpoint_root(tmp_path):
    config = b"expert:\n  magnitude_mode: encounter\n  egv3_kappa0: 0.025\n"
    checkpoint = b"old-checkpoint-must-not-be-used"
    formal = {
        "method": "EGV3",
        "seed": 51,
        "config_sha256": hashlib.sha256(config).hexdigest(),
        "git_commit": "e9745ce",
        "source": {"git_commit": "e9745ce", "git_dirty": False},
        "final_checkpoint_sha256": hashlib.sha256(checkpoint).hexdigest(),
        "expert_magnitude_mode": "encounter",
    }
    source_bundle = tmp_path / "source.tar.gz"
    formal_bundle = tmp_path / "formal.tar.gz"
    hard_bundle = tmp_path / "hard.tar.gz"
    checkpoint_root = tmp_path / "results" / "egv3_repaired"
    checkpoint_path = checkpoint_root / "egv3_lo_enc" / "egv3_seed51.pt"
    checkpoint_path.parent.mkdir(parents=True)
    checkpoint_path.write_bytes(checkpoint)
    _write_tar(
        source_bundle,
        {
            "configs/v3_formal_enc.yaml": config,
            "egmappo/expert/rule_expert.py": "class RuleExpert: pass\n",
            "egmappo/algo/egv3_guidance.py": "def capped_guidance(): pass\n",
            "egmappo/eval/colregs_compliance.py": "class RuleAdherenceSpec: pass\n",
        },
    )
    _write_tar(
        formal_bundle,
        {"results/formal_v3_valid/egv3_lo_enc/egv3_seed51.json": json.dumps(formal)},
    )
    _write_tar(
        hard_bundle,
        {
            "results/hard_eval.json": "{}",
            "egmappo/env/hard_scenarios.py": "def hard_suite(): pass\n",
            "scripts/hard_eval.py": "# frozen hard evaluator\n",
        },
    )

    report = build_preflight_report(
        source_bundle=source_bundle,
        formal_bundle=formal_bundle,
        hard_bundle=hard_bundle,
        checkpoint_root=checkpoint_root,
    )

    assert report["C7_IDENTITY"] == "FAIL"
    assert report["checkpoints"][0]["status"] == "OLD_PATH_REJECTED"


def test_nonruntime_untracked_scripts_do_not_invalidate_bundled_runtime_identity(tmp_path):
    config = b"expert:\n  magnitude_mode: encounter\n  egv3_kappa0: 0.025\n"
    checkpoint = b"frozen-c7-checkpoint"
    formal = {
        "method": "EGV3",
        "seed": 51,
        "config_sha256": hashlib.sha256(config).hexdigest(),
        "git_commit": "e9745ce",
        "source": {
            "git_commit": "e9745ce",
            "git_dirty": True,
            "git_status": ["?? egmappo/scripts/gate_g2_cosine_null.py"],
        },
        "final_checkpoint_sha256": hashlib.sha256(checkpoint).hexdigest(),
        "expert_magnitude_mode": "encounter",
    }
    source_bundle = tmp_path / "source.tar.gz"
    formal_bundle = tmp_path / "formal.tar.gz"
    hard_bundle = tmp_path / "hard.tar.gz"
    checkpoint_root = tmp_path / "formal_v3_valid"
    checkpoint_path = checkpoint_root / "egv3_lo_enc" / "egv3_seed51.pt"
    checkpoint_path.parent.mkdir(parents=True)
    checkpoint_path.write_bytes(checkpoint)
    _write_tar(
        source_bundle,
        {
            "configs/v3_formal_enc.yaml": config,
            "egmappo/expert/rule_expert.py": "class RuleExpert: pass\n",
            "egmappo/algo/egv3_guidance.py": "def capped_guidance(): pass\n",
            "egmappo/eval/colregs_compliance.py": "class RuleAdherenceSpec: pass\n",
        },
    )
    _write_tar(
        formal_bundle,
        {"results/formal_v3_valid/egv3_lo_enc/egv3_seed51.json": json.dumps(formal)},
    )
    _write_tar(
        hard_bundle,
        {
            "results/hard_eval.json": "{}",
            "egmappo/env/hard_scenarios.py": "def hard_suite(): pass\n",
            "scripts/hard_eval.py": "# frozen hard evaluator\n",
        },
    )

    report = build_preflight_report(
        source_bundle=source_bundle,
        formal_bundle=formal_bundle,
        hard_bundle=hard_bundle,
        checkpoint_root=checkpoint_root,
    )

    assert report["C7_SOURCE_IDENTITY"] == "PASS"
    assert report["RUN_PROVENANCE_CLEAN"] == "FAIL"
    assert report["nonruntime_dirty_paths"] == [
        "?? egmappo/scripts/gate_g2_cosine_null.py"
    ]
