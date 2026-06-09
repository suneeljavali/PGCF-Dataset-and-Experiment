"""
Full PGCF Model.

Post-detection structural verification framework:
  1. Backbone extracts fused RGB-T feature hierarchy
  2. Part detector localises 6 anatomical parts per candidate
  3. KCL scores pairwise kinematic plausibility
  4. GTC scores global structural coherence
  5. Evidential fusion → S_final, uncertainty u

mAP@0.5 is computed on the UNFILTERED candidate list.
S_final is used for structural verification only (SVA, SFPRR, ECE, Brier).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import DualStreamBackbone
from .kcl import KinematicConstraintLikelihood
from .gtc import GraphTransformerConsistency
from .evidential import EvidentialFusion


class PartDetectionHead(nn.Module):
    """
    Lightweight part detection head on top of fused feature map.
    Outputs per-part feature vectors, positions, and confidence scores.
    """

    def __init__(self, in_channels: int = 2048, num_parts: int = 6,
                 d_embed: int = 256):
        super().__init__()
        self.num_parts = num_parts
        # Shared feature extractor
        self.shared = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(in_channels * 16, 1024),
            nn.ReLU(inplace=True),
        )
        # Per-part heads
        self.part_feat_heads = nn.ModuleList([
            nn.Linear(1024, d_embed) for _ in range(num_parts)
        ])
        self.part_conf_heads = nn.ModuleList([
            nn.Linear(1024, 1) for _ in range(num_parts)
        ])

    def forward(self, features: torch.Tensor):
        """
        features: (B, C, H, W) — top-level fused feature map
        Returns:
          part_features:  (B, num_parts, d_embed)
          part_conf:      (B, num_parts) in [0, 1]
          part_visibility:(B, num_parts) binary (conf >= threshold)
        """
        shared = self.shared(features)   # (B, 1024)

        part_feats = torch.stack([
            head(shared) for head in self.part_feat_heads
        ], dim=1)   # (B, num_parts, d_embed)

        part_conf = torch.cat([
            torch.sigmoid(head(shared)) for head in self.part_conf_heads
        ], dim=1)   # (B, num_parts)

        part_visibility = (part_conf >= 0.5).float()

        return part_feats, part_conf, part_visibility


class PGCF(nn.Module):
    """
    Part-Graph Consistency Framework — full pipeline.

    Usage:
      outputs = model(rgb, thermal)
      s_final = outputs["s_final"]  # verification confidence
      u       = outputs["u"]        # uncertainty mass
    """

    def __init__(self, num_parts: int = 6, d_embed: int = 256,
                 num_heads: int = 4, reduction_ratio: int = 16,
                 num_classes: int = 2, pretrained: bool = True):
        super().__init__()

        self.backbone = DualStreamBackbone(
            reduction_ratio=reduction_ratio, pretrained=pretrained
        )
        self.part_head = PartDetectionHead(
            in_channels=2048, num_parts=num_parts, d_embed=d_embed
        )
        self.kcl = KinematicConstraintLikelihood(
            num_parts=num_parts, feature_dim=d_embed
        )
        self.gtc = GraphTransformerConsistency(
            feature_dim=d_embed, d=d_embed,
            num_heads=num_heads, num_parts=num_parts
        )
        self.evidential = EvidentialFusion(num_classes=num_classes)

    def forward(self, rgb: torch.Tensor, thermal: torch.Tensor):
        """
        rgb:     (B, 3, H, W)
        thermal: (B, 1, H, W)
        Returns dict with all intermediate and final outputs.
        """
        # 1. Dual-stream feature extraction
        feature_levels = self.backbone(rgb, thermal)
        top_features = feature_levels[-1]   # level 4: (B, 2048, H/32, W/32)

        # 2. Part detection
        part_feats, part_conf, part_vis = self.part_head(top_features)

        # 3. KCL: kinematic plausibility
        s_kcl = self.kcl(part_feats, part_vis)

        # 4. GTC: global structural coherence
        s_gtc = self.gtc(part_feats, part_vis)

        # 5. Evidential fusion
        s_final, u, alpha = self.evidential(s_kcl, s_gtc)

        return {
            "s_final":    s_final,     # (B,) final verification confidence
            "u":          u,           # (B,) uncertainty mass
            "alpha":      alpha,       # (B, K) Dirichlet concentrations
            "s_kcl":      s_kcl,       # (B,) KCL score
            "s_gtc":      s_gtc,       # (B,) GTC score
            "part_conf":  part_conf,   # (B, num_parts) part confidence
            "part_vis":   part_vis,    # (B, num_parts) binary visibility
        }

    def compute_loss(self, outputs: dict, labels: torch.Tensor,
                     lw: dict) -> dict:
        """
        Multi-task loss (Equation 15):
          L_total = lw_det*L_det + lw_kcl*L_KCL + lw_gtc*L_GTC + lw_ev*L_ev
        lw: dict with keys det, kcl, gtc, ev
        labels: (B,) — 1 for human, 0 for background
        """
        l_ev  = self.evidential.evidential_loss(outputs["alpha"], labels)
        l_kcl = F.margin_ranking_loss(
            outputs["s_kcl"].unsqueeze(0),
            torch.zeros_like(outputs["s_kcl"]).unsqueeze(0),
            (labels.float() * 2 - 1).unsqueeze(0),
            margin=0.5,
        )
        l_gtc = F.binary_cross_entropy_with_logits(
            outputs["s_gtc"], labels.float()
        )
        # Detection loss: binary CE on s_final
        l_det = F.binary_cross_entropy(
            outputs["s_final"].clamp(1e-6, 1 - 1e-6), labels.float()
        )

        l_total = (lw["det"] * l_det
                   + lw["kcl"] * l_kcl
                   + lw["gtc"] * l_gtc
                   + lw["ev"]  * l_ev)

        return {
            "total": l_total,
            "det": l_det,
            "kcl": l_kcl,
            "gtc": l_gtc,
            "ev": l_ev,
        }

    @classmethod
    def from_pretrained(cls, path: str, device: str = "cpu") -> "PGCF":
        ckpt = torch.load(path, map_location=device)
        cfg = ckpt.get("config", {})
        model = cls(
            num_parts=cfg.get("num_parts", 6),
            d_embed=cfg.get("d_embed", 256),
            num_heads=cfg.get("num_heads", 4),
            reduction_ratio=cfg.get("reduction_ratio", 16),
            pretrained=False,
        )
        model.load_state_dict(ckpt["model"])
        model.eval()
        return model
