"""
Evidential Fusion layer.
Paper Section 3.2, Equations (12)-(14).

S_struct = beta1 * S_KCL + beta2 * S_GTC               (12)
S_final = E[p_human] = alpha_human / S                  (13)
u = K / S,  K = 2                                       (14)

epsilon_k >= 0 (non-negative evidence)
alpha_k = epsilon_k + 1
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EvidentialFusion(nn.Module):
    """
    Combines KCL and GTC scores, converts to Dirichlet evidence,
    and returns final verification probability + uncertainty mass.

    Based on Sensoy et al. NeurIPS 2018 — evidential deep learning.
    Uncertainty mass u is a tractable heuristic indicator; not a strict
    aleatoric/epistemic decomposition (see paper note in Section 3.2).
    """

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.K = num_classes

        # Learnable fusion weights (beta1, beta2 in paper Eq. 12)
        self.log_beta1 = nn.Parameter(torch.tensor(0.0))   # init: beta1=1.0
        self.log_beta2 = nn.Parameter(torch.tensor(0.0))

        # Evidence head: maps S_struct scalar → K-dim non-negative evidence
        self.evidence_head = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_classes),
            nn.Softplus(),   # ensures epsilon_k >= 0
        )

    def forward(self, s_kcl: torch.Tensor,
                s_gtc: torch.Tensor):
        """
        s_kcl, s_gtc: (B,) scalar scores
        Returns:
          s_final: (B,)  — verification probability E[p_human]
          u:        (B,)  — uncertainty mass K/S
          alpha:    (B, K) — Dirichlet concentration parameters
        """
        beta1 = torch.exp(self.log_beta1)
        beta2 = torch.exp(self.log_beta2)

        # Equation 12: combine structural signals
        s_struct = beta1 * s_kcl + beta2 * s_gtc   # (B,)

        # Equation 13 path: s_struct → evidence → Dirichlet
        epsilon = self.evidence_head(
            s_struct.unsqueeze(-1)           # (B, 1)
        )                                    # (B, K), epsilon_k >= 0

        alpha = epsilon + 1.0                # (B, K), concentration params
        S = alpha.sum(dim=-1, keepdim=True)  # (B, 1), Dirichlet strength

        # Equation 13: final verification probability
        s_final = alpha[:, 1] / S.squeeze(-1)   # human class index = 1

        # Equation 14: uncertainty mass
        u = self.K / S.squeeze(-1)

        return s_final, u, alpha

    def evidential_loss(self, alpha: torch.Tensor,
                         labels: torch.Tensor) -> torch.Tensor:
        """
        Sensoy et al. (2018) evidential loss.
        Vacuous Dirichlet for wrong class, concentrated for correct class.

        alpha:  (B, K) — concentration parameters
        labels: (B,)   — integer class labels {0, 1}
        """
        B = alpha.shape[0]
        y_one_hot = F.one_hot(labels.long(), self.K).float()  # (B, K)

        # KL regularisation: push wrong-class alpha toward 1.0
        alpha_tilde = y_one_hot + (1 - y_one_hot) * alpha   # zero out evidence for correct class
        kl = self._dirichlet_kl(alpha_tilde)

        # MSE term
        S = alpha.sum(dim=-1, keepdim=True)
        p = alpha / S
        err = ((y_one_hot - p) ** 2 + p * (1 - p) / (S + 1)).sum(dim=-1)

        return (err + kl).mean()

    @staticmethod
    def _dirichlet_kl(alpha: torch.Tensor) -> torch.Tensor:
        """KL(Dir(alpha) || Dir(1,...,1))."""
        K = alpha.shape[-1]
        alpha0 = alpha.sum(dim=-1, keepdim=True)
        kl = (
            torch.lgamma(alpha0)
            - torch.lgamma(torch.tensor(float(K), device=alpha.device))
            - torch.lgamma(alpha).sum(dim=-1, keepdim=True)
            + ((alpha - 1) * (torch.digamma(alpha)
               - torch.digamma(alpha0))).sum(dim=-1, keepdim=True)
        )
        return kl.squeeze(-1)
