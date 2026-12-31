"""
LCNR-Guided Weak-Signal Head — Novel contribution of Hybrid EM-DETR.

Predicts a per-spatial-location weak-signal score from the encoder output.
This score drives:
  1. Feature boosting (FeatureBoosting)
  2. Adaptive channel retention ratio in SCASM suppression
  3. Foreground-aware query seeding

Loss: MSE against the precomputed LCNR target map.
    target = exp(-LCNR / tau)  → high = weak signal, low = strong signal
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LCNRHead(nn.Module):
    """
    Two-layer 1×1 conv head that maps (B, C, H, W) → (B, 1, H, W) weak-signal scores.

    Architecture:
        Conv1×1(256 → 64) + GELU + Conv1×1(64 → 1) + Sigmoid

    Args:
        hidden_dim: input channel count (default 256).
        mid_dim:    bottleneck dimension (default 64).
    """

    def __init__(self, hidden_dim: int = 256, mid_dim: int = 64) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(hidden_dim, mid_dim, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(mid_dim, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, hidden_dim, H, W) encoder output.

        Returns:
            weak_score_map: (B, 1, H, W) — values in (0, 1).
                High value = weak/diffuse gas signal at that location.
                Low value  = strong/high-contrast signal (or background).
        """
        return self.head(x)

    def compute_loss(
        self,
        pred_map: torch.Tensor,
        target_map: torch.Tensor,
    ) -> torch.Tensor:
        """
        MSE loss between predicted and target weak-signal maps.

        Args:
            pred_map:   (B, 1, H, W) — model prediction.
            target_map: (B, 1, H, W) — precomputed from LCNR values.

        Returns:
            Scalar MSE loss averaged over all cells and batch items.
        """
        return F.mse_loss(pred_map, target_map)


class FeatureBoosting(nn.Module):
    """
    Element-wise feature amplification guided by the LCNR weak-signal map.

    Formula:
        enhanced = feature × (1 + alpha × weak_score_map)

    Spatial locations with high weak-signal scores receive larger boosts,
    directing the model to attend more to potentially diffuse gas plume regions.

    Args:
        alpha: boost strength hyperparameter (default 1.0).
               alpha=0 → identity (no boosting).
               alpha=1 → 2× maximum boost at locations with score=1.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = alpha

    def forward(
        self,
        feature: torch.Tensor,
        weak_score_map: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            feature:        (B, C, H, W) encoder feature map.
            weak_score_map: (B, 1, H, W) weak-signal scores from LCNRHead.

        Returns:
            (B, C, H, W) boosted feature map.
        """
        # weak_score_map broadcasts over C dimension
        multiplier = 1.0 + self.alpha * weak_score_map  # (B, 1, H, W)
        return feature * multiplier
