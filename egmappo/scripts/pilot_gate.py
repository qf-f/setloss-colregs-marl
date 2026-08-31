"""Pre-registered three-seed pilot decision.

Branches are frozen before pilot execution:
1. EG has consistent positive signal over MAPPO and at least one edge over RS:
   proceed to independent three-ship training.
2. EG and RS both improve over MAPPO but remain within frozen tie tolerances:
   downgrade to a controlled comparison/benchmark claim.
3. Otherwise use only the three listed recovery knobs, once each, then stop.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


TIE_TOLERANCES = {"auc": 0.02, "collision_rate": 0.05, "compliance_mean": 0.05}
ALLOWED_KNOBS = [
    "beta_cover_frac_0.4_or_0.7",
    "mask_head_on_crossing_only",
    "increase_difficulty",
]


def _by_method_seed(records: list[dict]) -> dict[str, dict[int, dict]]:
    grouped: dict[str, dict[int, dict]] = {}
    for record in records:
        grouped.setdefault(record["method"], {})[int(record["seed"])] = record["metrics"]
    required = {"MAPPO", "RS", "EG"}
    if set(grouped) != required:
        raise ValueError(f"pilot requires exactly methods {sorted(required)}")
    seeds = set(grouped["MAPPO"])
    if len(seeds) != 3 or any(set(grouped[method]) != seeds for method in required):
        raise ValueError("pilot requires the same exact three seeds for all methods")
    return grouped


def _improvements(candidate: dict[int, dict], baseline: dict[int, dict]) -> dict[str, list[float]]:
    seeds = sorted(baseline)
    return {
        "auc": [candidate[s]["auc"] - baseline[s]["auc"] for s in seeds],
        "collision_rate": [baseline[s]["collision_rate"] - candidate[s]["collision_rate"] for s in seeds],
        "compliance_mean": [candidate[s]["compliance_mean"] - baseline[s]["compliance_mean"] for s in seeds],
    }


def _consistent(deltas: dict[str, list[float]]) -> bool:
    return all(mean(values) > 0.0 and sum(value > 0.0 for value in values) >= 2 for values in deltas.values())


def decide_pilot(records: list[dict]) -> dict:
    grouped = _by_method_seed(records)
    eg_vs_mappo = _improvements(grouped["EG"], grouped["MAPPO"])
    rs_vs_mappo = _improvements(grouped["RS"], grouped["MAPPO"])
    eg_vs_rs = _improvements(grouped["EG"], grouped["RS"])
    means = {
        "eg_vs_mappo": {key: mean(values) for key, values in eg_vs_mappo.items()},
        "rs_vs_mappo": {key: mean(values) for key, values in rs_vs_mappo.items()},
        "eg_vs_rs": {key: mean(values) for key, values in eg_vs_rs.items()},
    }
    tied_with_rs = all(
        abs(means["eg_vs_rs"][metric]) <= tolerance
        for metric, tolerance in TIE_TOLERANCES.items()
    )
    both_improve = _consistent(eg_vs_mappo) and _consistent(rs_vs_mappo)
    eg_edge = any(
        means["eg_vs_rs"][metric] > tolerance
        for metric, tolerance in TIE_TOLERANCES.items()
    )
    if tied_with_rs and both_improve:
        branch = "CONTROLLED_COMPARISON"
    elif _consistent(eg_vs_mappo) and eg_edge:
        branch = "GO_3SHIP"
    else:
        branch = "TRY_PREREGISTERED_KNOBS"
    return {
        "branch": branch,
        "paired_deltas": {"eg_vs_mappo": eg_vs_mappo, "rs_vs_mappo": rs_vs_mappo, "eg_vs_rs": eg_vs_rs},
        "mean_deltas": means,
        "tie_tolerances": TIE_TOLERANCES,
        "allowed_knobs": ALLOWED_KNOBS if branch == "TRY_PREREGISTERED_KNOBS" else [],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/pilot_gate.json"))
    args = parser.parse_args()
    records = [json.loads(path.read_text(encoding="utf-8")) for path in args.results]
    decision = decide_pilot(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
