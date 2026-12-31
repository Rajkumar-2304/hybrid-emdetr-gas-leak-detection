"""
SCASM-Style Adaptive Channel Suppression — Novel hybrid module.

Adapts the SCASM (Spatial-Channel Adaptive Suppression Module) idea from
the reference paper, adding one key novelty: the channel retention ratio rho
is no longer a fixed constant (0.7 in the original) but is computed per-image
from the average predicted weak-signal score:

    rho = rho_min + (rho_max - rho_min) * avg_weak_score

Intuition:
  - Weak-signal image (high avg_weak_score) → keep more channels (rho closer to rho_max)
    to protect potentially informative but low-activation channels.
  - Strong-signal image (low avg_weak_score) → more aggressive suppression (rho closer to rho_min)
    is safe, and saves compute for easy detections.

Applied AFTER UMFF fusion, BEFORE the decoder.
"""
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class SCAsmSuppression(nn.Module):
    """
    Adaptive channel suppression with LCNR-driven retention ratio.

    Args:
        rho_min: minimum fraction of channels to retain (default 0.5).
        rho_max: maximum fraction of channels to retain (default 0.9).
    """

    def __init__(self, rho_min: float = 0.5, rho_max: float = 0.9) -> None:
        super().__init__()
        assert 0.0 < rho_min <= rho_max <= 1.0, "rho_min and rho_max must be in (0, 1]"
        self.rho_min = rho_min
        self.rho_max = rho_max

    def _compute_channel_importance(self, feature: torch.Tensor) -> torch.Tensor:
        """
        Compute per-channel importance as mean absolute activation over spatial dims.

        Args:
            feature: (B, C, H, W)

        Returns:
            importance: (B, C) — higher = more important channel.
        """
        return feature.abs().mean(dim=(2, 3))  # (B, C)

    def _adaptive_rho(self, avg_weak_score: torch.Tensor) -> torch.Tensor:
        """
        Compute the adaptive retention ratio from the average weak-signal score.

        Args:
            avg_weak_score: (B,) or scalar tensor, values in [0, 1].

        Returns:
            rho: (B,) or scalar, values in [rho_min, rho_max].
        """
        return self.rho_min + (self.rho_max - self.rho_min) * avg_weak_score

    def _suppress(
        self,
        feature: torch.Tensor,
        rho: torch.Tensor,
    ) -> torch.Tensor:
        """
        Soft-mask the bottom (1-rho) fraction of channels by importance score.

        Uses soft masking (multiply suppressed channels by 0.0) rather than
        hard removal, so gradient flow is maintained through the mask.

        Args:
            feature: (B, C, H, W)
            rho:     (B,) per-image retention fraction.

        Returns:
            (B, C, H, W) suppressed feature.
        """
        B, C, H, W = feature.shape
        importance = self._compute_channel_importance(feature)  # (B, C)

        # Build a binary mask: 1 = keep, 0 = suppress
        mask = torch.zeros(B, C, device=feature.device, dtype=feature.dtype)
        for b in range(B):
            k = max(1, round(float(rho[b].item()) * C))   # number of channels to keep
            # Top-k indices by importance (highest importance = keep)
            topk_indices = torch.topk(importance[b], k, dim=0).indices
            mask[b, topk_indices] = 1.0

        # Expand mask to spatial dims and apply
        mask = mask.view(B, C, 1, 1)
        return feature * mask

    def forward(
        self,
        features: Dict[str, torch.Tensor],
        weak_score_map: torch.Tensor,   # (B, 1, H_s, W_s) from LCNRHead at S3* resolution
    ) -> Dict[str, torch.Tensor]:
        """
        Apply adaptive channel suppression to all fused feature maps.

        Args:
            features:       dict from UMFF: {'S1': ..., 'S2': ..., 'S3': ..., 'S3_star': ...}
            weak_score_map: (B, 1, H, W) predicted weak-signal scores.

        Returns:
            Same-keyed dict with suppressed feature maps.
        """
        # Compute per-image average weak-signal score: (B,)
        avg_weak_score = weak_score_map.mean(dim=(1, 2, 3))   # scalar per image

        # Compute adaptive rho per image: (B,)
        rho = self._adaptive_rho(avg_weak_score)

        suppressed = {}
        for key, feat in features.items():
            suppressed[key] = self._suppress(feat, rho)

        return suppressed
