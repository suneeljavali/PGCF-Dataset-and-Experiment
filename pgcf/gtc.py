"""
Graph Transformer Consistency (GTC) module.
Paper Section 3.2, Equations (8)-(11).

h_i = W_p * f_i                                           (8)
h'_i = h_i + sum_{j in N_i} alpha_ij * (W_v * h_j)       (9)
alpha_ij = softmax_j( (W_q*h_i)^T (W_k*h_j) / sqrt(d) )  (10)
S_GTC = MLP(mean-pool({h'_i}))                            (11)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# Kinematic edges — defines which (i,j) pairs get attention
EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (1, 4),
    (4, 5),
]


def _build_adjacency(num_parts: int, edges) -> torch.Tensor:
    """Build adjacency matrix from edge list (symmetric, self-loops)."""
    adj = torch.zeros(num_parts, num_parts)
    for i, j in edges:
        adj[i, j] = 1.0
        adj[j, i] = 1.0
    adj.fill_diagonal_(1.0)   # self-loop
    return adj


class GraphTransformerConsistency(nn.Module):
    """
    Anatomically-constrained multi-head graph transformer.
    Attention restricted to valid kinematic edges only.
    Complexity: O(P * d) where P = num_parts, d = embed_dim.
    """

    def __init__(self, feature_dim: int, d: int = 256,
                 num_heads: int = 4, num_parts: int = 6):
        super().__init__()
        self.num_parts = num_parts
        self.d = d
        self.num_heads = num_heads
        self.d_head = d // num_heads

        # Part projection (Equation 8): W_p
        self.W_p = nn.Linear(feature_dim, d)

        # Multi-head attention projections (Equation 10)
        self.W_q = nn.Linear(d, d)
        self.W_k = nn.Linear(d, d)
        self.W_v = nn.Linear(d, d)

        # Output projection after attention
        self.out_proj = nn.Linear(d, d)

        # Graph-level score MLP (Equation 11)
        self.score_mlp = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.ReLU(inplace=True),
            nn.Linear(d // 2, 1),
        )

        # Fixed adjacency mask (anatomically valid edges only)
        adj = _build_adjacency(num_parts, EDGES)
        self.register_buffer("adj_mask", adj)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, N, d) → (B, heads, N, d_head)"""
        B, N, _ = x.shape
        return x.view(B, N, self.num_heads, self.d_head).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, heads, N, d_head) → (B, N, d)"""
        B, _, N, _ = x.shape
        return x.transpose(1, 2).contiguous().view(B, N, self.d)

    def forward(self, part_features: torch.Tensor,
                part_visibility: torch.Tensor) -> torch.Tensor:
        """
        part_features:   (B, num_parts, feature_dim)
        part_visibility: (B, num_parts)   1 = detected, 0 = missing

        Returns: S_GTC (B,) — graph relational consistency score
        """
        B = part_features.shape[0]

        # Equation 8: project to embedding space
        h = self.W_p(part_features)   # (B, P, d)

        # Equations 9-10: restricted multi-head self-attention
        Q = self._split_heads(self.W_q(h))   # (B, H, P, d_h)
        K = self._split_heads(self.W_k(h))
        V = self._split_heads(self.W_v(h))

        scale = math.sqrt(self.d_head)
        attn = torch.matmul(Q, K.transpose(-2, -1)) / scale  # (B, H, P, P)

        # Mask out anatomically invalid edges
        mask = self.adj_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, P, P)
        attn = attn.masked_fill(mask == 0, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)   # handle fully-masked rows

        # Visibility mask: zero-weight invisible parts
        vis = part_visibility.unsqueeze(1).unsqueeze(2).float()  # (B, 1, 1, P)
        attn = attn * vis

        # Aggregate (Equation 9)
        h_prime = torch.matmul(attn, V)   # (B, H, P, d_h)
        h_prime = self._merge_heads(h_prime)  # (B, P, d)
        h_prime = h + self.out_proj(h_prime)  # residual connection

        # Equation 11: mean-pool over visible parts, then MLP
        vis_count = part_visibility.float().sum(dim=1, keepdim=True).clamp(min=1)  # (B, 1)
        pooled = (h_prime * part_visibility.float().unsqueeze(-1)).sum(dim=1)      # (B, d)
        pooled = pooled / vis_count
        s_gtc = self.score_mlp(pooled).squeeze(-1)  # (B,)

        return s_gtc   # (B,)

    def loss(self, s_gtc: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """BCE loss for graph consistency scores."""
        return F.binary_cross_entropy_with_logits(s_gtc, labels.float())
