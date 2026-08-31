import math

import pytest
import torch

from egmappo.algo.eg_loss import beta_schedule, eg_auxiliary_loss, set_auxiliary_loss


def test_masked_ce_mean_divides_by_active_mask_count():
    logits = torch.zeros((3, 5), requires_grad=True)
    labels = torch.tensor([1, 2, 3])
    mask = torch.tensor([1.0, 0.0, 1.0])
    loss = eg_auxiliary_loss(logits, labels, mask, beta_t=0.5)
    assert loss.item() == pytest.approx(0.5 * math.log(5.0))


def test_all_zero_mask_returns_differentiable_zero_without_nan():
    logits = torch.randn((4, 5), requires_grad=True)
    loss = eg_auxiliary_loss(
        logits, torch.tensor([0, 1, 2, 3]), torch.zeros(4), beta_t=0.5
    )
    assert loss.item() == 0.0
    loss.backward()
    assert torch.equal(logits.grad, torch.zeros_like(logits))


def test_beta_schedule_reaches_zero_at_frozen_cover_fraction():
    assert beta_schedule(0, total=100, cover_frac=0.6, beta0=0.5) == pytest.approx(0.5)
    assert beta_schedule(30, total=100, cover_frac=0.6, beta0=0.5) == pytest.approx(0.25)
    assert beta_schedule(60, total=100, cover_frac=0.6, beta0=0.5) == 0.0
    assert beta_schedule(100, total=100, cover_frac=0.6, beta0=0.5) == 0.0


def test_auxiliary_training_increases_expert_agreement():
    torch.manual_seed(5)
    logits = torch.nn.Parameter(torch.zeros((16, 5)))
    optimizer = torch.optim.SGD([logits], lr=0.5)
    labels = torch.full((16,), 3, dtype=torch.long)
    mask = torch.ones(16)
    before = (logits.argmax(dim=-1) == labels).float().mean().item()
    for _ in range(8):
        optimizer.zero_grad()
        eg_auxiliary_loss(logits, labels, mask, beta_t=1.0).backward()
        optimizer.step()
    after = (logits.argmax(dim=-1) == labels).float().mean().item()
    assert before == 0.0
    assert after == 1.0


def test_weighted_auxiliary_loss_scales_gradient_without_weight_normalization():
    labels = torch.tensor([3, 3])
    mask = torch.ones(2)
    logits_unweighted = torch.zeros((2, 5), requires_grad=True)
    logits_weighted = torch.zeros((2, 5), requires_grad=True)

    eg_auxiliary_loss(logits_unweighted, labels, mask, beta_t=1.0).backward()
    eg_auxiliary_loss(
        logits_weighted,
        labels,
        mask,
        beta_t=1.0,
        sample_weight=torch.full((2,), 0.5),
    ).backward()

    ratio = torch.linalg.vector_norm(logits_weighted.grad) / torch.linalg.vector_norm(
        logits_unweighted.grad
    )
    assert ratio.item() == pytest.approx(0.5)


def test_zero_active_weights_return_differentiable_zero():
    logits = torch.randn((2, 5), requires_grad=True)
    loss = eg_auxiliary_loss(
        logits,
        torch.tensor([1, 2]),
        torch.ones(2),
        beta_t=1.0,
        sample_weight=torch.zeros(2),
    )
    assert loss.item() == 0.0
    loss.backward()
    assert torch.equal(logits.grad, torch.zeros_like(logits))


def test_set_loss_depends_only_on_total_allowed_probability_mass():
    allowed = torch.tensor([[0, 0, 0, 1, 1]], dtype=torch.bool)
    mask = torch.ones(1)
    first = torch.log(torch.tensor([[0.05, 0.05, 0.10, 0.79, 0.01]]))
    second = torch.log(torch.tensor([[0.05, 0.05, 0.10, 0.10, 0.70]]))

    first_loss = set_auxiliary_loss(first, allowed, mask, beta_t=1.0)
    second_loss = set_auxiliary_loss(second, allowed, mask, beta_t=1.0)

    assert first_loss.item() == pytest.approx(second_loss.item())
    assert first_loss.item() == pytest.approx(-math.log(0.8))


def test_set_loss_is_not_uniform_soft_label_cross_entropy():
    logits = torch.log(torch.tensor([[0.05, 0.05, 0.10, 0.79, 0.01]]))
    allowed = torch.tensor([[0, 0, 0, 1, 1]], dtype=torch.bool)

    set_loss = set_auxiliary_loss(logits, allowed, torch.ones(1), beta_t=1.0)
    log_probs = torch.log_softmax(logits, dim=-1)
    uniform_ce = -0.5 * (log_probs[0, 3] + log_probs[0, 4])

    assert set_loss.item() != pytest.approx(uniform_ce.item())


def test_set_loss_abstention_returns_differentiable_zero():
    logits = torch.randn((2, 5), requires_grad=True)
    loss = set_auxiliary_loss(
        logits,
        torch.zeros((2, 5), dtype=torch.bool),
        torch.zeros(2),
        beta_t=1.0,
    )

    assert loss.item() == 0.0
    loss.backward()
    assert torch.equal(logits.grad, torch.zeros_like(logits))


@pytest.mark.parametrize(
    ("allowed", "mask", "message"),
    [
        (torch.zeros((2, 4)), torch.zeros(2), "shape"),
        (torch.tensor([[0, 0, 0, 1, 2], [0, 0, 0, 1, 1]]), torch.ones(2), "binary"),
        (torch.zeros((2, 5)), torch.tensor([1.0, 0.0]), "nonempty"),
    ],
)
def test_set_loss_rejects_invalid_allowed_sets(allowed, mask, message):
    with pytest.raises(ValueError, match=message):
        set_auxiliary_loss(torch.zeros((2, 5)), allowed, mask, beta_t=1.0)
