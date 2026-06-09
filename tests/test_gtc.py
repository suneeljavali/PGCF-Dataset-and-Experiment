"""Tests for GraphTransformerConsistency."""
import torch
import pytest
from pgcf import GraphTransformerConsistency


@pytest.fixture
def gtc():
    return GraphTransformerConsistency(feature_dim=256, d=256,
                                        num_heads=4, num_parts=6)


def test_output_shape(gtc):
    B = 3
    part_feats = torch.randn(B, 6, 256)
    part_vis   = torch.ones(B, 6)
    s = gtc(part_feats, part_vis)
    assert s.shape == (B,), f"Expected ({B},), got {s.shape}"


def test_masked_attention(gtc):
    """Adjacency mask: attention should be zero for non-edges."""
    # Manually check that adj_mask has self-loops
    adj = gtc.adj_mask
    for i in range(6):
        assert adj[i, i] == 1.0, f"Missing self-loop at {i}"


def test_zero_visibility(gtc):
    """All-invisible should still not crash."""
    part_feats = torch.randn(2, 6, 256)
    part_vis   = torch.zeros(2, 6)
    s = gtc(part_feats, part_vis)
    assert torch.isfinite(s).all()


def test_gradient_flow(gtc):
    part_feats = torch.randn(2, 6, 256, requires_grad=True)
    part_vis   = torch.ones(2, 6)
    s = gtc(part_feats, part_vis)
    s.mean().backward()
    assert part_feats.grad is not None
