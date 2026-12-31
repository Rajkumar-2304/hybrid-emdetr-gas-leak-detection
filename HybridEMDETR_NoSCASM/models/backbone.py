"""
ResNet-50 backbone with multi-scale feature extraction for Hybrid EM-DETR.

Outputs three feature maps after 1×1 projection to hidden_dim=256:
  S1: stride 8  → (B, 256, 40, 40)
  S2: stride 16 → (B, 256, 20, 20)
  S3: stride 32 → (B, 256, 10, 10)
"""
from typing import Dict, Iterator, List

import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights


class ResNetBackbone(nn.Module):
    """
    ResNet-50 feature extractor with projection heads.

    Args:
        hidden_dim:      Output channel dimension for all projected features (default 256).
        pretrained:      Use ImageNet-pretrained weights (default True).
        freeze_layers:   Number of ResNet stages to freeze (0=none, 1=stem+layer1,
                         2=+layer2, etc.). Default 2 is safe for fine-tuning.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        pretrained: bool = True,
        freeze_layers: int = 2,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim

        # Load pretrained ResNet-50
        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        resnet  = resnet50(weights=weights)

        # ── Backbone stages ────────────────────────────────────────────────
        self.stem    = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1  = resnet.layer1   # stride 4,  channels 256
        self.layer2  = resnet.layer2   # stride 8,  channels 512   → S1 source
        self.layer3  = resnet.layer3   # stride 16, channels 1024  → S2 source
        self.layer4  = resnet.layer4   # stride 32, channels 2048  → S3 source

        # ── 1×1 projection heads ───────────────────────────────────────────
        self.proj_s1 = nn.Sequential(
            nn.Conv2d(512,  hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.proj_s2 = nn.Sequential(
            nn.Conv2d(1024, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.proj_s3 = nn.Sequential(
            nn.Conv2d(2048, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )

        # ── S3* downsampling (stride-2 1×1 conv) ──────────────────────────
        # Reduces S3 from (256,10,10) → (256,5,5)
        self.s3_star_proj = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )

        # ── Freeze early backbone layers ───────────────────────────────────
        self._freeze(freeze_layers)

    def _freeze(self, n_stages: int) -> None:
        """Freeze the first n_stages stages of the backbone."""
        stages = [self.stem, self.layer1, self.layer2, self.layer3]
        for stage in stages[:n_stages]:
            for param in stage.parameters():
                param.requires_grad = False

    def backbone_parameters(self) -> List[nn.Parameter]:
        """Parameters belonging to the pretrained backbone (lower LR group)."""
        backbone_modules = [self.stem, self.layer1, self.layer2, self.layer3, self.layer4]
        return [p for m in backbone_modules for p in m.parameters() if p.requires_grad]

    def other_parameters(self) -> List[nn.Parameter]:
        """Parameters of the projection heads and S3* downsampler (full LR group)."""
        proj_modules = [self.proj_s1, self.proj_s2, self.proj_s3, self.s3_star_proj]
        return [p for m in proj_modules for p in m.parameters() if p.requires_grad]

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: (B, 3, 320, 320) normalized input tensor.

        Returns:
            dict with keys:
              'S1':     (B, 256, 40, 40) — stride 8 features
              'S2':     (B, 256, 20, 20) — stride 16 features
              'S3':     (B, 256, 10, 10) — stride 32 features
              'S3_star':(B, 256,  5,  5) — stride 64 (deepest)
        """
        x = self.stem(x)       # (B, 64,  80, 80)
        x = self.layer1(x)     # (B, 256, 80, 80)
        x = self.layer2(x)     # (B, 512, 40, 40)
        s1_raw = x

        x = self.layer3(x)     # (B, 1024, 20, 20)
        s2_raw = x

        x = self.layer4(x)     # (B, 2048, 10, 10)
        s3_raw = x

        S1     = self.proj_s1(s1_raw)      # (B, 256, 40, 40)
        S2     = self.proj_s2(s2_raw)      # (B, 256, 20, 20)
        S3     = self.proj_s3(s3_raw)      # (B, 256, 10, 10)
        S3star = self.s3_star_proj(S3)     # (B, 256,  5,  5)

        return {"S1": S1, "S2": S2, "S3": S3, "S3_star": S3star}
