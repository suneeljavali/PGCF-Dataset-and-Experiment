"""
Kinematic Constraint Likelihood (KCL) module.
Paper Section 3.2, Equations (6)-(7).

For each valid kinematic edge (i,j) in E:
  p(d_ij | mu_ij, Sigma_ij) = N(d_ij; mu_ij, Sigma_ij)     (6)
  S_KCL = sum_{(i,j) in E_obs} log p(d_ij | mu_ij, Sigma_ij) (7)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple


# Kinematic edges (paper Section 4.1, anatomical connections)
EDGES = [
    (0, 1),   # head - torso
    (1, 2),   # torso - upper_arm
    (2, 3),   # upper_arm - lower_arm
    (1, 4),   # torso - upper_leg
    (4, 5),   # upper_leg - lower_leg
]


class KinematicConstraintLikelihood(nn.Module):
    """
    KCL models pairwise displacement distributions between anatomical parts.
    Learnable Gaussian parameters mu_ij and Sigma_ij per edge.
    Complexity: O(|E|) Mahalanobis evaluations per detection.
    """

    def __init__(self, num_parts: int = 6, feature_dim: int = 2048):
        super().__init__()
        self.num_parts = num_parts
        self.edges = EDGES
        self.num_edges = len(EDGES)

        # Learnable kinematic priors per edge
        # mu_ij: expected displacement vector (2D: dx, dy)
        self.register_parameter(
            "mu",
            nn.Parameter(torch.zeros(self.num_edges, 2))
        )
        # Sigma_ij: 2x2 covariance (parameterised as log-diagonal for PSD)
        self.register_parameter(
            "log_sigma",
            nn.Parameter(torch.zeros(self.num_edges, 2))
        )
        # Part feature → 2D position projection
        self.part_proj = nn.Linear(feature_dim, 2)

        self._init_weights()

    def _init_weights(self):
        """Initialise with human-body typical displacements (normalised units)."""
        # Rough normalised displacements for standing person
        init_mu = torch.tensor([
            [0.0, -0.3],   # head above torso
            [0.2, 0.0],    # arm extends sideways
            [0.2, 0.2],    # lower arm below upper arm
            [0.0, 0.3],    # leg below torso
            [0.0, 0.3],    # lower leg below upper leg
        ])
        with torch.no_grad():
            self.mu.copy_(init_mu)
            self.log_sigma.fill_(0.3)   # ~std=1.35 normalised units

    def _mahalanobis_logprob(self, d: torch.Tensor,
                              mu: torch.Tensor,
                              log_sigma: torch.Tensor) -> torch.Tensor:
        """
        Log probability under diagonal Gaussian.
        d:          (N_edges, 2)
        mu:         (N_edges, 2)
        log_sigma:  (N_edges, 2)   — log of standard deviation
        Returns:    (N_edges,)
        """
        sigma = torch.exp(log_sigma)
        diff = d - mu
        log_prob = -0.5 * ((diff / (sigma + 1e-6)) ** 2).sum(dim=-1)
        log_prob -= torch.log(sigma + 1e-6).sum(dim=-1)
        log_prob -= np.log(2 * np.pi)
        return log_prob

    def forward(self, part_features: torch.Tensor,
                part_visibility: torch.Tensor) -> torch.Tensor:
        """
        part_features:  (B, num_parts, D) — per-part feature vectors
        part_visibility: (B, num_parts)   — 1 if part detected, 0 otherwise

        Returns: S_KCL (B,) — log-space kinematic plausibility score
        """
        B = part_features.shape[0]
        # Project features to 2D positions
        positions = self.part_proj(
            part_features.view(B * self.num_parts, -1)
        ).view(B, self.num_parts, 2)

        s_kcl = torch.zeros(B, device=part_features.device)
        edge_count = torch.zeros(B, device=part_features.device)

        for k, (i, j) in enumerate(self.edges):
            # Only score edge if both parts are visible
            both_visible = part_visibility[:, i] * part_visibility[:, j]  # (B,)
            if both_visible.sum() == 0:
                continue

            d_ij = positions[:, i, :] - positions[:, j, :]  # (B, 2)
            log_p = self._mahalanobis_logprob(
                d_ij,
                self.mu[k].unsqueeze(0).expand(B, -1),
                self.log_sigma[k].unsqueeze(0).expand(B, -1),
            )   # (B,)
            s_kcl = s_kcl + both_visible * log_p
            edge_count = edge_count + both_visible

        # Normalise by number of observed edges
        s_kcl = s_kcl / (edge_count + 1e-6)
        return s_kcl   # (B,)

    def loss(self, s_kcl: torch.Tensor,
             labels: torch.Tensor) -> torch.Tensor:
        """
        L_KCL: encourage high S_KCL for true humans, low for negatives.
        labels: (B,) — 1 for human, 0 for non-human
        """
        target = labels.float() * 2.0 - 1.0   # {-1, +1}
        return F.margin_ranking_loss(
            s_kcl.unsqueeze(0),
            torch.zeros_like(s_kcl).unsqueeze(0),
            target.unsqueeze(0),
            margin=0.5,
        )
