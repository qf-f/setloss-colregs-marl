from scripts.pilot_gate import decide_pilot


def records(mappo, rs, eg):
    output = []
    for method, values in (("MAPPO", mappo), ("RS", rs), ("EG", eg)):
        for seed, metrics in zip((11, 12, 13), values):
            output.append({"method": method, "seed": seed, "metrics": metrics})
    return output


def metric(auc, collision, compliance):
    return {"auc": auc, "collision_rate": collision, "compliance_mean": compliance}


def test_consistent_eg_signal_advances_to_three_ship_branch():
    baseline = [metric(0.50, 0.40, 0.60)] * 3
    eg = [metric(0.60, 0.30, 0.70), metric(0.58, 0.35, 0.68), metric(0.62, 0.32, 0.72)]
    decision = decide_pilot(records(baseline, baseline, eg))
    assert decision["branch"] == "GO_3SHIP"


def test_eg_rs_tie_without_edge_advantage_downgrades_claim():
    baseline = [metric(0.50, 0.40, 0.60)] * 3
    rs = [metric(0.60, 0.30, 0.70)] * 3
    eg = [metric(0.61, 0.31, 0.69)] * 3
    decision = decide_pilot(records(baseline, rs, eg))
    assert decision["branch"] == "CONTROLLED_COMPARISON"


def test_no_consistent_signal_uses_only_preregistered_recovery_branch():
    baseline = [metric(0.50, 0.40, 0.60)] * 3
    eg = [metric(0.49, 0.41, 0.59)] * 3
    decision = decide_pilot(records(baseline, baseline, eg))
    assert decision["branch"] == "TRY_PREREGISTERED_KNOBS"
    assert decision["allowed_knobs"] == [
        "beta_cover_frac_0.4_or_0.7",
        "mask_head_on_crossing_only",
        "increase_difficulty",
    ]
