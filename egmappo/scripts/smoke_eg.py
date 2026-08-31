"""Numerical smoke: selective CE moves the actual actor toward RuleExpert."""

from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from egmappo.algo.eg_loss import eg_auxiliary_loss
from egmappo.algo.mappo import MAPPO
from egmappo.env.multiship_env import MultiShipEnv
from egmappo.expert.rule_expert import RuleExpert


def run_smoke(seed: int = 20260816, updates: int = 50) -> dict:
    torch.manual_seed(seed)
    env = MultiShipEnv(n_ships=2, goal_radius=8.0, max_steps=150)
    observations, _ = env.reset(seed=1)
    observation = torch.as_tensor(observations["agent_0"], dtype=torch.float32).repeat(32, 1)
    expert = RuleExpert(n_neighbors=1)
    label = expert.act(observations["agent_0"])
    labels = torch.full((32,), label.action, dtype=torch.long)
    masks = torch.full((32,), float(label.mask))
    algo = MAPPO(obs_dim=15, n_agents=2)
    optimizer = torch.optim.Adam(algo.actor.parameters(), lr=0.01)

    def agreement() -> float:
        with torch.no_grad():
            return float((algo.actor(observation).argmax(dim=-1) == labels).float().mean())

    before = agreement()
    losses = []
    for _ in range(updates):
        optimizer.zero_grad()
        loss = eg_auxiliary_loss(algo.actor(observation), labels, masks, beta_t=0.5)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return {
        "seed": seed,
        "updates": updates,
        "expert_action": label.action,
        "coverage": float(masks.mean()),
        "agreement_before": before,
        "agreement_after": agreement(),
        "loss_before": losses[0],
        "loss_after": losses[-1],
    }


def main() -> None:
    parser_output = Path("results/eg_smoke.json")
    result = run_smoke()
    parser_output.parent.mkdir(parents=True, exist_ok=True)
    parser_output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
