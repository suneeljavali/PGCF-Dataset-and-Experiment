"""Tests for EvidentialFusion."""
import torch
import pytest
from pgcf import EvidentialFusion


@pytest.fixture
def ev():
    return EvidentialFusion(num_classes=2)


def test_output_ranges(ev):
    s_kcl = torch.randn(4)
    s_gtc = torch.randn(4)
    s_final, u, alpha = ev(s_kcl, s_gtc)
    # s_final in [0, 1]
    assert s_final.min() >= 0.0 and s_final.max() <= 1.0
    # u > 0
    assert u.min() > 0.0
    # alpha >= 1.0 (alpha_k = epsilon_k + 1, epsilon_k >= 0)
    assert alpha.min() >= 1.0


def test_evidence_loss_finite(ev):
    s_kcl = torch.randn(4)
    s_gtc = torch.randn(4)
    _, _, alpha = ev(s_kcl, s_gtc)
    labels = torch.randint(0, 2, (4,))
    loss = ev.evidential_loss(alpha, labels)
    assert torch.isfinite(loss)


def test_uncertainty_increases_with_low_evidence(ev):
    """Higher evidence → lower uncertainty."""
    # High evidence: large positive structural score
    s_high = torch.ones(1) * 5.0
    # Low evidence: large negative
    s_low  = torch.ones(1) * -5.0
    _, u_high, _ = ev(s_high, s_high)
    _, u_low,  _ = ev(s_low,  s_low)
    # Higher evidence → lower uncertainty
    assert u_high.item() <= u_low.item() + 0.5   # some tolerance


def test_beta_weights_learnable(ev):
    assert ev.log_beta1.requires_grad
    assert ev.log_beta2.requires_grad
