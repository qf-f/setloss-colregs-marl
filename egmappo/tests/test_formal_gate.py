import pytest

from scripts.formal_gate import decide_formal


FORMAL_SEEDS = (21, 22, 23, 24, 25)
FROZEN_CONFIG = "frozen-config-sha256"
FROZEN_COMMIT = "frozen-git-commit"


def _metric(auc, success, collision, compliance):
    return {
        "auc": auc,
        "success_rate": success,
        "collision_rate": collision,
        "compliance_mean": compliance,
    }


def _records(mappo, rs, eg):
    output = []
    for method, values in (("MAPPO", mappo), ("RS", rs), ("EG", eg)):
        for seed, metrics in zip(FORMAL_SEEDS, values):
            output.append(
                {
                    "method": method,
                    "seed": seed,
                    "metrics": metrics,
                    "config_sha256": FROZEN_CONFIG,
                    "git_commit": FROZEN_COMMIT,
                    "eg_gradient_cap_kappa": 0.025 if method == "EG" else None,
                    "flags": {
                        "use_rs": method == "RS",
                        "use_eg": method == "EG",
                    },
                    "curve": [{} for _ in range(50)],
                    "eval_scenario_seeds": list(range(2000, 2060)),
                    "final_evaluation": {
                        "episodes": [
                            {"scenario_signature": {"seed": eval_seed}}
                            for eval_seed in range(2000, 2060)
                        ]
                    },
                }
            )
    return output


def _decide(records):
    return decide_formal(
        records,
        expected_config_sha256=FROZEN_CONFIG,
        expected_git_commit=FROZEN_COMMIT,
    )


def test_formal_gate_supports_eg_when_auc_favors_eg_without_final_metric_regression():
    mappo = [_metric(0.50, 0.80, 0.20, 0.80)] * 5
    rs = [_metric(0.52, 0.80, 0.20, 0.80)] * 5
    eg = [
        _metric(0.60, 0.80, 0.20, 0.80),
        _metric(0.58, 0.90, 0.10, 0.90),
        _metric(0.57, 0.80, 0.20, 0.80),
        _metric(0.51, 0.80, 0.20, 0.80),
        _metric(0.59, 0.90, 0.10, 0.90),
    ]

    decision = _decide(_records(mappo, rs, eg))

    assert decision["primary_comparison"] == "EG_vs_RS"
    assert decision["verdict"] == "EG_POLICY_INJECTION_SUPPORTED"
    assert decision["comparisons"]["eg_vs_rs"]["auc"]["status"] == "FAVORS_EG"
    assert decision["comparisons"]["eg_vs_rs"]["collision_rate"]["oriented_deltas"][1] == 0.1


def test_formal_gate_rejects_eg_when_rs_has_a_consistent_final_metric_advantage():
    mappo = [_metric(0.50, 0.80, 0.20, 0.80)] * 5
    rs = [_metric(0.52, 0.90, 0.10, 0.90)] * 5
    eg = [_metric(0.60, 0.70, 0.30, 0.70)] * 5

    decision = _decide(_records(mappo, rs, eg))

    assert decision["verdict"] == "EG_POLICY_INJECTION_NOT_SUPPORTED"
    assert decision["comparisons"]["eg_vs_rs"]["success_rate"]["status"] == "FAVORS_RS"
    assert decision["comparisons"]["eg_vs_rs"]["collision_rate"]["status"] == "FAVORS_RS"


def test_formal_gate_requires_exactly_the_frozen_five_seeds_and_four_metrics():
    values = [_metric(0.50, 0.80, 0.20, 0.80)] * 5
    bad_seed_records = _records(values, values, values)
    bad_seed_records[-1]["seed"] = 26
    with pytest.raises(ValueError, match="21, 22, 23, 24, 25"):
        _decide(bad_seed_records)

    missing_metric_records = _records(values, values, values)
    del missing_metric_records[0]["metrics"]["success_rate"]
    with pytest.raises(ValueError, match="four frozen metrics"):
        _decide(missing_metric_records)


def test_formal_gate_rejects_duplicate_method_seed_records():
    values = [_metric(0.50, 0.80, 0.20, 0.80)] * 5
    formal_records = _records(values, values, values)
    formal_records.append(dict(formal_records[0]))

    with pytest.raises(ValueError, match="exactly 15 unique runs"):
        _decide(formal_records)


@pytest.mark.parametrize(
    ("field", "bad_value", "message"),
    [
        ("config_sha256", "wrong-config", "config hash"),
        ("git_commit", "wrong-commit", "git commit"),
        ("curve", [{} for _ in range(49)], "50 iterations"),
        ("eg_gradient_cap_kappa", 0.05, "kappa=0.025"),
    ],
)
def test_formal_gate_rejects_nonfrozen_provenance(field, bad_value, message):
    values = [_metric(0.50, 0.80, 0.20, 0.80)] * 5
    formal_records = _records(values, values, values)
    eg_record = next(record for record in formal_records if record["method"] == "EG")
    eg_record[field] = bad_value

    with pytest.raises(ValueError, match=message):
        _decide(formal_records)
