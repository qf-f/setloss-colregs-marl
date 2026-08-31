"""Pure gradient-vector operations for conflict-aware EG-v3 guidance."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch
from torch import nn


def annealed_kappa(step: int, total: int, cover_frac: float, kappa0: float) -> float:
    if step < 0:
        raise ValueError("step must be non-negative")
    if total <= 0:
        raise ValueError("total must be positive")
    if not 0.0 < cover_frac <= 1.0:
        raise ValueError("cover_frac must be in (0, 1]")
    if kappa0 < 0.0:
        raise ValueError("kappa0 must be non-negative")
    schedule = max(0.0, 1.0 - float(step) / (float(cover_frac) * float(total)))
    return float(kappa0) * schedule


def delayed_constant_kappa(
    step: int,
    total: int,
    warmup_frac: float,
    kappa: float,
) -> float:
    """Hold projected guidance off during critic warmup, then keep its trust budget."""
    if step < 0:
        raise ValueError("step must be non-negative")
    if total <= 0:
        raise ValueError("total must be positive")
    if not 0.0 <= warmup_frac < 1.0:
        raise ValueError("warmup_frac must be in [0, 1)")
    if kappa < 0.0:
        raise ValueError("kappa must be non-negative")
    return 0.0 if float(step) < float(warmup_frac) * float(total) else float(kappa)


def flatten_gradients(
    gradients: Sequence[torch.Tensor | None],
    parameters: Sequence[nn.Parameter],
) -> torch.Tensor:
    if len(gradients) != len(parameters):
        raise ValueError("gradients and parameters must have the same length")
    flattened = [
        torch.zeros_like(parameter).reshape(-1)
        if gradient is None
        else gradient.reshape(-1)
        for gradient, parameter in zip(gradients, parameters)
    ]
    if flattened:
        return torch.cat(flattened)
    return torch.empty(0)


def project_conflicting_gradient(
    expert_gradient: torch.Tensor,
    base_gradient: torch.Tensor,
    *,
    epsilon: float = 1e-12,
) -> tuple[torch.Tensor, bool]:
    if expert_gradient.shape != base_gradient.shape:
        raise ValueError("expert and base gradients must have the same shape")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")
    expert = expert_gradient.detach()
    base = base_gradient.detach()
    base_norm_sq = torch.dot(base, base)
    if float(base_norm_sq) <= epsilon:
        return expert.clone(), False
    dot = torch.dot(expert, base)
    if float(dot) >= 0.0:
        return expert.clone(), False
    projected = expert - dot / (base_norm_sq + epsilon) * base
    return projected.detach(), True


def capped_guidance(
    projected_expert_gradient: torch.Tensor,
    base_gradient: torch.Tensor,
    *,
    kappa_t: float,
    epsilon: float = 1e-12,
) -> torch.Tensor:
    if projected_expert_gradient.shape != base_gradient.shape:
        raise ValueError("projected expert and base gradients must have the same shape")
    if kappa_t < 0.0:
        raise ValueError("kappa_t must be non-negative")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")
    projected = projected_expert_gradient.detach()
    base = base_gradient.detach()
    base_norm = torch.linalg.vector_norm(base)
    projected_norm = torch.linalg.vector_norm(projected)
    if kappa_t == 0.0 or float(base_norm) <= epsilon or float(projected_norm) <= epsilon:
        return torch.zeros_like(projected)
    guidance = float(kappa_t) * base_norm * projected / (projected_norm + epsilon)
    return guidance.detach()


def add_vector_to_parameter_grads(
    parameters: Iterable[nn.Parameter],
    vector: torch.Tensor,
) -> None:
    parameter_list = list(parameters)
    expected_length = sum(parameter.numel() for parameter in parameter_list)
    if vector.numel() != expected_length:
        raise ValueError(
            f"vector length {vector.numel()} does not match parameter length {expected_length}"
        )
    offset = 0
    detached = vector.detach()
    for parameter in parameter_list:
        size = parameter.numel()
        addition = detached[offset : offset + size].reshape_as(parameter).to(
            device=parameter.device,
            dtype=parameter.dtype,
        )
        if parameter.grad is None:
            parameter.grad = addition.clone()
        else:
            parameter.grad.add_(addition)
        offset += size
