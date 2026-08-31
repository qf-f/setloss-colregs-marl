import numpy as np
import pytest

from egmappo.algo.rs_reward import rs_shaped_reward


def test_rs_reward_adds_match_bonus_only_when_masked_active():
    shaped = rs_shaped_reward(
        np.array([1.0, 2.0, 3.0]),
        np.array([3, 2, 4]),
        np.array([3, 3, 4]),
        np.array([1, 1, 0]),
        lam=0.25,
    )
    assert shaped.tolist() == pytest.approx([1.25, 2.0, 3.0])


def test_rs_reward_scalar_formula_is_exact():
    assert rs_shaped_reward(1.0, 3, 3, 1, lam=0.2) == pytest.approx(1.2)
    assert rs_shaped_reward(1.0, 4, 3, 1, lam=0.2) == pytest.approx(1.0)
    assert rs_shaped_reward(1.0, 3, 3, 0, lam=0.2) == pytest.approx(1.0)
