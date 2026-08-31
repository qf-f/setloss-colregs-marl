"""Offline risk-gate comparison using replayed states and straight labels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egmappo.env.colregs import EncounterType
from egmappo.env.hard_scenarios import generate_hard_scenario
from egmappo.expert.rule_expert import encounter_risk_gate
from scripts.diagnostic_reproduction import straight_from_state


def _stats(rows: list[dict[str, Any]], predicate: Callable[[dict[str, Any]], bool]) -> dict[str, float | int]:
    safe = [row for row in rows if row["straight_safe_from_here"]]
    dangerous = [row for row in rows if not row["straight_safe_from_here"]]
    active = [row for row in rows if predicate(row)]
    active_safe = [row for row in active if row["straight_safe_from_here"]]
    active_dangerous = [row for row in active if not row["straight_safe_from_here"]]
    return {
        "n_old_trigger_states": len(rows),
        "predicted_active": len(active),
        "false_fire_rate_p_active_given_safe": len(active_safe) / max(len(safe), 1),
        "miss_rate_p_abstain_given_dangerous": 1.0 - len(active_dangerous) / max(len(dangerous), 1),
        "precision": len(active_dangerous) / max(len(active), 1),
        "recall": len(active_dangerous) / max(len(dangerous), 1),
        "safe_active_rate_p_safe_given_active": len(active_safe) / max(len(active), 1),
    }


def _candidate(name: str) -> Callable[[dict[str, Any]], bool]:
    if name == "legacy":
        return lambda row: True
    if name == "global_cpa8":
        return lambda row: row["cpa"] < 8.0
    if name == "overtaking_cpa6":
        return lambda row: (
            row["encounter"] != "overtaking"
            or encounter_risk_gate(EncounterType.OVERTAKING, row["cpa"])
        )
    raise ValueError(f"unknown candidate {name}")


def _load_active_rows(cfg: dict[str, Any], seeds: list[int]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        replay_path = ROOT / f"results/diagnostic_reproduction/seed{seed}/c7_replay.json"
        episodes = json.loads(replay_path.read_text(encoding="utf-8"))
        for episode in episodes:
            scenario = generate_hard_scenario(
                episode["encounter"],
                episode["difficulty"],
                episode["scenario_id"],
                orientation=episode["orientation"],
            )
            for step in episode["replay"]:
                if not step["expert"]["agent_0"]["active"]:
                    continue
                abstain = straight_from_state(cfg, scenario, step["ship_states"])
                rows.append({
                    "seed": seed,
                    "scenario_id": step["scenario_id"],
                    "timestep": step["timestep"],
                    "encounter": step["encounter"],
                    "difficulty": step["difficulty"],
                    "orientation": step["orientation"],
                    "cpa": step["cpa"],
                    "tcpa": step["tcpa"],
                    "separation": step["separation"],
                    "relative_speed": step["relative_speed"],
                    "relative_bearing": step["relative_bearing"],
                    "straight_safe_from_here": abstain["safe_from_here"],
                })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[51, 52, 53])
    parser.add_argument("--output", type=Path, default=ROOT / "results/risk_gate_offline_analysis.json")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "configs/v3_formal_enc.yaml").read_text(encoding="utf-8"))
    rows = _load_active_rows(cfg, args.seeds)
    candidates = {}
    for name in ("legacy", "global_cpa8", "overtaking_cpa6"):
        predicate = _candidate(name)
        candidates[name] = {
            "overall": _stats(rows, predicate),
            "by_encounter": {
                kind: _stats([row for row in rows if row["encounter"] == kind], predicate)
                for kind in ("head_on", "crossing", "overtaking")
            },
        }
    report = {
        "label": "straight_from_current_state; no future outcome is a runtime input",
        "seeds": args.seeds,
        "source": "results/diagnostic_reproduction/seed*/c7_replay.json",
        "old_trigger_domain_only": True,
        "state_count": len(rows),
        "candidates": candidates,
        "selected_rule": {
            "name": "overtaking_cpa6",
            "head_on": "legacy trigger unchanged",
            "crossing": "legacy trigger unchanged",
            "overtaking": "legacy trigger AND CPA < 6.0 m",
            "reason": "simple encounter-conditioned gate; 6 m is the existing RuleAdherence safety margin",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
