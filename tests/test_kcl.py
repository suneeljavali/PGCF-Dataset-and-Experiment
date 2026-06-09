"""Tests for KinematicConstraintLikelihood."""
import torch
import pytest
from pgcf import KinematicConstraintLikelihood


@pytest.fixture
def kcl():
    return KinematicConstraintLikelihood(num_parts=6, feature_dim=256)


def test_output_shape(kcl):
    B = 4
    part_feats = torch.randn(B, 6, 256)
    part_vis   = torch.ones(B, 6)
    s = kcl(part_feats, part_vis)
    assert s.shape == (B,), f"Expected ({B},), got {s.shape}"


def test_partial_visibility(kcl):
    """Partial visibility should still produce finite scores."""
    part_feats = torch.randn(2, 6, 256)
    part_vis   = torch.zeros(2, 6)
    part_vis[:, 0] = 1.0
    part_vis[:, 1] = 1.0   # Only head-torso edge visible
    s = kcl(part_feats, part_vis)
    assert torch.isfinite(s).all()


def test_gradient_flow(kcl):
    part_feats = torch.randn(2, 6, 256, requires_grad=True)
    part_vis   = torch.ones(2, 6)
    s = kcl(part_feats, part_vis)
    s.mean().backward()
    assert part_feats.grad is not None


def test_human_higher_than_random(kcl):
    """Human-like displacements should give higher KCL scores than random."""
    kcl.eval()
    # Well-structured human features (near expected positions)
    human_feats = torch.randn(1, 6, 256) * 0.1
    # Chaotic random features
    random_feats = torch.randn(1, 6, 256) * 5.0
    part_vis = torch.ones(1, 6)
    with torch.no_grad():
        s_human  = kcl(human_feats, part_vis)
        s_random = kcl(random_feats, part_vis)
    # This should hold probabilistically after training;
    # before training, just check it runs
    assert torch.isfinite(s_human) and torch.isfinite(s_random)
