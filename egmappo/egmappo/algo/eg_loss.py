"""Selective training-only policy supervision for EG-MAPPO."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def beta_schedule(step: int, total: int, cover_frac: float, beta0: float) -> float:
    if total <= 0:
        raise ValueError("total must be positive")
    if not 0.0 < cover_frac <= 1.0:
        raise ValueError("cover_frac must be in (0, 1]")
    if beta0 < 0.0:
        raise ValueError("beta0 must be non-negative")
    return float(beta0 * max(0.0, 1.0 - float(step) / (cover_frac * total)))


def eg_auxiliary_loss(
    logits: torch.Tensor,
    a_expert: torch.Tensor,
    mask: torch.Tensor,
    beta_t: float,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    if logits.ndim != 2 or logits.shape[-1] != 5:
        raise ValueError("logits must have shape [B, 5]")
    if a_expert.shape != logits.shape[:1] or mask.shape != logits.shape[:1]:
        raise ValueError("a_expert and mask must have shape [B]")
    active = mask.to(device=logits.device) > 0.5
    if not bool(active.any()):
        return logits.sum() * 0.0
    if sample_weight is None:
        weights = torch.ones_like(mask, device=logits.device, dtype=logits.dtype)
    else:
        if sample_weight.shape != logits.shape[:1]:
            raise ValueError("sample_weight must have shape [B]")
        weights = sample_weight.to(device=logits.device, dtype=logits.dtype)
        if not bool(torch.isfinite(weights).all()):
            raise ValueError("sample_weight must be finite")
        if bool((weights < 0.0).any()):
            raise ValueError("sample_weight must be non-negative")
    if not bool((weights[active] > 0.0).any()):
        return logits.sum() * 0.0
    labels = a_expert.detach().to(device=logits.device, dtype=torch.long)
    per_sample = F.cross_entropy(logits, labels, reduction="none")
    return float(beta_t) * (per_sample[active] * weights[active]).mean()


def set_auxiliary_loss(
    logits: torch.Tensor,
    allowed_actions: torch.Tensor,
    mask: torch.Tensor,
    beta_t: float,
) -> torch.Tensor:
    """Negative log probability mass assigned to each active allowed action set."""
    if logits.ndim != 2 or logits.shape[-1] != 5:
        raise ValueError("logits must have shape [B, 5]")
    if allowed_actions.shape != logits.shape:
        raise ValueError("allowed_actions must have shape [B, 5]")
    if mask.shape != logits.shape[:1]:
        raise ValueError("mask must have shape [B]")

    allowed_values = allowed_actions.to(device=logits.device)
    if allowed_values.dtype is not torch.bool:
        if not bool(torch.isfinite(allowed_values).all()):
            raise ValueError("allowed_actions must be finite binary values")
        if not bool(((allowed_values == 0) | (allowed_values == 1)).all()):
            raise ValueError("allowed_actions must contain only binary values")
    allowed = allowed_values.bool()
    active = mask.to(device=logits.device) > 0.5
    if bool((active & ~allowed.any(dim=-1)).any()):
        raise ValueError("every active allowed set must be nonempty")
    if not bool(active.any()):
        return logits.sum() * 0.0

    log_probs = F.log_softmax(logits, dim=-1)
    allowed_log_mass = torch.logsumexp(
        log_probs.masked_fill(~allowed, float("-inf")),
        dim=-1,
    )
    return float(beta_t) * (-allowed_log_mass[active]).mean()
