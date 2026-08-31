from egmappo.expert.rule_expert import RuleExpert, matched_expert_labels
from egmappo.algo.mappo import MAPPO, collect_rollout
from egmappo.env.multiship_env import MultiShipEnv


def test_rs_and_eg_receive_same_expert_outputs_from_one_instance():
    expert = RuleExpert(n_neighbors=1)
    observations = {"agent_0": [0.5, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]}
    labels = matched_expert_labels(expert, observations)
    assert labels["agent_0"] == expert.act(observations["agent_0"])
    assert labels.expert_id == id(expert)


class CountingExpert(RuleExpert):
    def __init__(self, n_neighbors):
        super().__init__(n_neighbors)
        self.calls = 0

    def act(self, obs_i):
        self.calls += 1
        return super().act(obs_i)


def test_rollout_calls_one_shared_expert_once_per_agent_step_for_both_channels():
    env = MultiShipEnv(n_ships=2, max_steps=8)
    algo = MAPPO(obs_dim=15, n_agents=2, epochs=1, minibatches=1)
    expert = CountingExpert(n_neighbors=1)
    batch, summary = collect_rollout(
        env,
        algo,
        rollout_steps=4,
        seed_start=301,
        expert=expert,
        use_rs=True,
        use_eg=True,
        rs_lambda=0.2,
    )
    assert expert.calls == 8
    assert batch.expert_actions.shape == (4, 2)
    assert batch.expert_masks.shape == (4, 2)
    assert 0.0 <= summary["coverage"] <= 1.0
    assert 0.0 <= summary["agreement"] <= 1.0
