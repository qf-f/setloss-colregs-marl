"""Matched rule reward shaping using the shared label batch."""

from __future__ import annotations

import numpy as np


def rs_shaped_reward(r_base, action, a_expert, mask, lam: float):
    base = np.asarray(r_base, dtype=np.float32)
    matches = np.equal(np.asarray(action), np.asarray(a_expert)).astype(np.float32)
    shaped = base + float(lam) * np.asarray(mask, dtype=np.float32) * matches
    return float(shaped) if shaped.ndim == 0 else shaped
