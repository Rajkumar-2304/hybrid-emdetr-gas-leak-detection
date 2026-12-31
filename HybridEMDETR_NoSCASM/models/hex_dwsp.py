"""
Hex-DWSP Module — Hybrid receptive-field expansion for S3*.

Combines:
  1. Depthwise-separable convolution (local pattern capture)
  2. Hex-Shift (6 hexagonal directional offsets → widen spatial context cheaply)
  3. DWSP pooling (3×3, 5×5, 7×7 multi-scale average pools)
  4. Residual connection

Input / Output: (B, hidden_dim, 5, 5)  — same spatial shape as S3*
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class HexDWSP(nn.Module):
    """
    Hex-Shift + DWSP pooling module applied to the deepest feature map S3*.

    Architecture:
        input → DW-sep conv → Hex-Shift (×6) → low-rank fusion (1536→128→256)
              → DWSP pool (3,5,7 kernels) → merge → residual add → output

    Args:
        channels: feature channel count (default 256).
        rank:     intermediate bottleneck dimension for low-rank fusion (default 128).
    """

    def __init__(self, channels: int = 256, rank: int = 128) -> None:
        super().__init__()
        self.channels = channels

        # ── Step 1: Depthwise-separable 3×3 conv ──────────────────────────
        self.dw_conv = nn.Conv2d(
            channels, channels,
            kernel_size=3, padding=1, groups=channels, bias=False,
        )
        self.pw_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.dw_bn   = nn.BatchNorm2d(channels)
        self.dw_act  = nn.GELU()

        # ── Step 2: Low-rank fusion after Hex-Shift ────────────────────────
        # 6 shifted copies → (B, 256*6, H, W)
        self.hex_fuse = nn.Sequential(
            nn.Conv2d(channels * 6, rank, kernel_size=1, bias=False),
            nn.BatchNorm2d(rank),
            nn.GELU(),
            nn.Conv2d(rank, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )

        # ── Step 3: DWSP multi-scale average pooling ───────────────────────
        # Three branches; each outputs (B, channels, H, W) via padding
        self.pool3 = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.pool5 = nn.AvgPool2d(kernel_size=5, stride=1, padding=2)
        self.pool7 = nn.AvgPool2d(kernel_size=7, stride=1, padding=3)

        # Merge 3 pooling outputs: (B, channels*3, H, W) → (B, channels, H, W)
        self.pool_merge = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )

        # Final output norm
        self.out_norm = nn.BatchNorm2d(channels)

    def _hex_shift(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply 6 hexagonal directional shifts to feature map x.

        Shifts used (row_offset, col_offset):
            right:       ( 0, +1)
            upper-right: (-1, +1)
            lower-right: (+1, +1)
            left:        ( 0, -1)
            upper-left:  (-1, -1)
            lower-left:  (+1, -1)

        Boundary pixels are zero-padded (via F.pad then slice).

        Args:
            x: (B, C, H, W)

        Returns:
            (B, C*6, H, W) — all 6 shifted feature maps concatenated.
        """
        shifts = [
            ( 0, +1),   # right
            (-1, +1),   # upper-right
            (+1, +1),   # lower-right
            ( 0, -1),   # left
            (-1, -1),   # upper-left
            (+1, -1),   # lower-left
        ]
        shifted_list = []
        for (dr, dc) in shifts:
            # Pad: (left, right, top, bottom)
            pad_l = max( dc, 0);  pad_r = max(-dc, 0)
            pad_t = max( dr, 0);  pad_b = max(-dr, 0)
            xp = F.pad(x, (pad_l, pad_r, pad_t, pad_b))
            # Slice to original size
            H, W = x.shape[2], x.shape[3]
            shifted = xp[:, :, pad_b:pad_b + H, pad_r:pad_r + W]
            shifted_list.append(shifted)

        return torch.cat(shifted_list, dim=1)  # (B, C*6, H, W)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, channels, H, W)  — S3* input (typically H=W=5)

        Returns:
            (B, channels, H, W) — enriched feature with wider receptive field.
        """
        identity = x

        # Step 1: DW-sep conv
        out = self.dw_act(self.dw_bn(self.pw_conv(self.dw_conv(x))))   # (B, C, H, W)

        # Step 2: Hex-Shift + low-rank fusion
        shifted   = self._hex_shift(out)      # (B, C*6, H, W)
        hex_out   = self.hex_fuse(shifted)    # (B, C, H, W)

        # Step 3: DWSP multi-scale pooling on hex_out
        p3 = self.pool3(hex_out)
        p5 = self.pool5(hex_out)
        p7 = self.pool7(hex_out)
        pool_out = self.pool_merge(torch.cat([p3, p5, p7], dim=1))  # (B, C, H, W)

        # Residual connection from original input
        out = self.out_norm(pool_out + identity)

        return out
