"""
UMFF — Unified Multi-scale Feature Fusion for Hybrid EM-DETR.

Implements EM-DETR's reverse (deep-to-shallow) feature fusion:
    S3*_enh → (upsample 2×) → fuse with S3 → S3_fused
    S3_fused → (upsample 2×) → fuse with S2 → S2_fused
    S2_fused → (upsample 2×) → fuse with S1 → S1_fused
    S3*_fused = S3*_enh (unchanged; passed through directly)

All outputs share the same hidden_dim (256) channel count.
"""
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class UMFF(nn.Module):
    """
    Unified Multi-scale Feature Fusion (reverse, deep-to-shallow).

    Each fusion step:
        1. Bilinear upsample the deeper feature by 2×
        2. Concatenate with the shallower feature (doubles channels)
        3. 1×1 conv to reduce back to hidden_dim

    Args:
        hidden_dim: channel dimension for all feature maps (default 256).
    """

    def __init__(self, hidden_dim: int = 256) -> None:
        super().__init__()
        # S3*_enh → S3 fusion: (hidden_dim×2) → hidden_dim
        self.fuse_s3 = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        # S3_fused → S2 fusion
        self.fuse_s2 = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        # S2_fused → S1 fusion
        self.fuse_s1 = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )

    @staticmethod
    def _upsample_to(src: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Bilinear upsample `src` to match the spatial size of `target`."""
        return F.interpolate(
            src,
            size=(target.shape[2], target.shape[3]),
            mode="bilinear",
            align_corners=False,
        )

    def forward(
        self,
        S1: torch.Tensor,          # (B, 256, 40, 40)
        S2: torch.Tensor,          # (B, 256, 20, 20)
        S3: torch.Tensor,          # (B, 256, 10, 10)
        S3_star_enh: torch.Tensor, # (B, 256,  5,  5) — LCNR-boosted S3*
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            S1, S2, S3: backbone feature maps (after 1×1 projection).
            S3_star_enh: LCNR-enhanced deepest feature (B, 256, 5, 5).

        Returns:
            dict:
              'S1':     (B, 256, 40, 40) — richest semantically fused feature
              'S2':     (B, 256, 20, 20)
              'S3':     (B, 256, 10, 10)
              'S3_star':(B, 256,  5,  5) — passed through unchanged
        """
        # S3*_enh → S3 level
        up_s3star = self._upsample_to(S3_star_enh, S3)      # (B,256,10,10)
        S3_fused  = self.fuse_s3(torch.cat([up_s3star, S3], dim=1))  # (B,256,10,10)

        # S3_fused → S2 level
        up_s3     = self._upsample_to(S3_fused, S2)          # (B,256,20,20)
        S2_fused  = self.fuse_s2(torch.cat([up_s3, S2], dim=1))      # (B,256,20,20)

        # S2_fused → S1 level
        up_s2     = self._upsample_to(S2_fused, S1)          # (B,256,40,40)
        S1_fused  = self.fuse_s1(torch.cat([up_s2, S1], dim=1))      # (B,256,40,40)

        return {
            "S1":     S1_fused,
            "S2":     S2_fused,
            "S3":     S3_fused,
            "S3_star": S3_star_enh,  # S3* passed through as-is
        }
