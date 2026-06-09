"""
Dual-stream ResNet-50 backbone with cross-modal channel attention fusion.
Architecture from paper Section 3.1, Equations (1)-(5).
"""

import torch
import torch.nn as nn
import torchvision.models as models


class CrossModalAttentionFusion(nn.Module):
    """
    Cross-modal channel attention (paper Equations 3-5):
      c^(l) = [GAP(F_rgb^l); GAP(F_therm^l)]        (3)
      [w_rgb, w_therm] = sigma(W2 * delta(W1 * c))    (4)
      F_fused = w_rgb ⊙ F_rgb + w_therm ⊙ F_therm    (5)
    """

    def __init__(self, channels: int, reduction_ratio: int = 16):
        super().__init__()
        mid = max(channels // reduction_ratio, 1)
        self.mlp = nn.Sequential(
            nn.Linear(channels * 2, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels * 2),
            nn.Sigmoid(),
        )

    def forward(self, f_rgb: torch.Tensor,
                f_therm: torch.Tensor) -> torch.Tensor:
        """
        f_rgb, f_therm: (B, C, H, W)
        Returns fused: (B, C, H, W)
        """
        B, C, H, W = f_rgb.shape
        gap_rgb   = f_rgb.mean(dim=[2, 3])    # (B, C)
        gap_therm = f_therm.mean(dim=[2, 3])  # (B, C)
        c = torch.cat([gap_rgb, gap_therm], dim=1)  # (B, 2C)
        w = self.mlp(c)                              # (B, 2C) in [0, 1]
        w_rgb, w_therm = w[:, :C], w[:, C:]         # each (B, C)
        w_rgb   = w_rgb.view(B, C, 1, 1)
        w_therm = w_therm.view(B, C, 1, 1)
        return w_rgb * f_rgb + w_therm * f_therm


class DualStreamBackbone(nn.Module):
    """
    Two ResNet-50 backbones sharing no weights.
    RGB stream: standard 3-channel input.
    Thermal stream: 1-channel input (first conv modified).
    Feature hierarchy: L=4 levels from ResNet layer1..layer4.
    """

    def __init__(self, reduction_ratio: int = 16, pretrained: bool = True):
        super().__init__()
        # RGB stream
        rgb_base = models.resnet50(weights="IMAGENET1K_V1" if pretrained else None)
        # Thermal stream (1-channel input)
        therm_base = models.resnet50(weights="IMAGENET1K_V1" if pretrained else None)
        # Modify thermal first conv to accept 1-channel input
        therm_base.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

        # Extract feature layers (skip avgpool+fc)
        self.rgb_stem   = nn.Sequential(rgb_base.conv1, rgb_base.bn1,
                                         rgb_base.relu, rgb_base.maxpool)
        self.rgb_layer1 = rgb_base.layer1   # 256 ch
        self.rgb_layer2 = rgb_base.layer2   # 512 ch
        self.rgb_layer3 = rgb_base.layer3   # 1024 ch
        self.rgb_layer4 = rgb_base.layer4   # 2048 ch

        self.therm_stem   = nn.Sequential(therm_base.conv1, therm_base.bn1,
                                           therm_base.relu, therm_base.maxpool)
        self.therm_layer1 = therm_base.layer1
        self.therm_layer2 = therm_base.layer2
        self.therm_layer3 = therm_base.layer3
        self.therm_layer4 = therm_base.layer4

        # Per-level fusion modules
        channel_sizes = [256, 512, 1024, 2048]
        self.fusion = nn.ModuleList([
            CrossModalAttentionFusion(c, reduction_ratio) for c in channel_sizes
        ])

    def forward(self, rgb: torch.Tensor, thermal: torch.Tensor):
        """
        rgb:     (B, 3, H, W)
        thermal: (B, 1, H, W)
        Returns: list of 4 fused feature maps (levels 1-4)
        """
        r = self.rgb_stem(rgb)
        t = self.therm_stem(thermal)

        fused = []
        for r_layer, t_layer, fuse_fn in zip(
            [self.rgb_layer1, self.rgb_layer2, self.rgb_layer3, self.rgb_layer4],
            [self.therm_layer1, self.therm_layer2, self.therm_layer3, self.therm_layer4],
            self.fusion,
        ):
            r = r_layer(r)
            t = t_layer(t)
            fused.append(fuse_fn(r, t))

        return fused   # [F^1, F^2, F^3, F^4]
