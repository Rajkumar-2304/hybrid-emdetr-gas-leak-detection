"""
Single-layer self-attention encoder for Hybrid EM-DETR.

EM-DETR uses a single transformer encoder layer (not a stack) for efficiency.
Applied to S3* after Hex-DWSP: (B, 256, 5, 5) → flatten → attend → reshape.

Includes 2D sinusoidal positional encoding over the (H, W) spatial grid.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SingleLayerEncoder(nn.Module):
    """
    One transformer encoder layer with 2D sinusoidal positional encoding.

    Args:
        hidden_dim: token/feature dimension (default 256).
        num_heads:  number of attention heads (default 8, 32-dim per head).
        ffn_dim:    feed-forward inner dimension (default 1024).
        dropout:    dropout rate (default 0.1).
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 8,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim

        # ── Multi-head self-attention ──────────────────────────────────────
        self.self_attn  = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,   # input/output: (B, seq_len, dim)
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.drop1 = nn.Dropout(dropout)

        # ── Feed-forward network ───────────────────────────────────────────
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop2 = nn.Dropout(dropout)

    def _build_pos_encoding(self, H: int, W: int, device: torch.device) -> torch.Tensor:
        """
        Build 2D sinusoidal positional encoding for a H×W grid.

        Strategy: split hidden_dim in half; first half encodes row (y),
        second half encodes column (x), using standard sinusoidal frequencies.

        Returns:
            (H*W, hidden_dim) positional encoding tensor.
        """
        dim_half  = self.hidden_dim // 2
        # Frequency bands
        div_term = torch.exp(
            torch.arange(0, dim_half, 2, dtype=torch.float32, device=device)
            * (-math.log(10000.0) / dim_half)
        )  # (dim_half//2,)

        y_pos = torch.arange(H, dtype=torch.float32, device=device).unsqueeze(1)  # (H,1)
        x_pos = torch.arange(W, dtype=torch.float32, device=device).unsqueeze(1)  # (W,1)

        # Row encoding: shape (H, dim_half)
        pe_y = torch.zeros(H, dim_half, device=device)
        pe_y[:, 0::2] = torch.sin(y_pos * div_term)
        pe_y[:, 1::2] = torch.cos(y_pos * div_term)

        # Col encoding: shape (W, dim_half)
        pe_x = torch.zeros(W, dim_half, device=device)
        pe_x[:, 0::2] = torch.sin(x_pos * div_term)
        pe_x[:, 1::2] = torch.cos(x_pos * div_term)

        # Expand and combine: (H, W, hidden_dim)
        pe_y_exp = pe_y.unsqueeze(1).expand(H, W, dim_half)   # (H, W, dim_half)
        pe_x_exp = pe_x.unsqueeze(0).expand(H, W, dim_half)   # (H, W, dim_half)
        pe = torch.cat([pe_y_exp, pe_x_exp], dim=-1)           # (H, W, hidden_dim)

        return pe.view(H * W, self.hidden_dim)                  # (H*W, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, hidden_dim, H, W)

        Returns:
            (B, hidden_dim, H, W) — globally contextualized features.
        """
        B, C, H, W = x.shape

        # Flatten to sequence: (B, H*W, C)
        seq = x.flatten(2).permute(0, 2, 1)  # (B, HW, C)

        # Add positional encoding (broadcast over batch)
        pe  = self._build_pos_encoding(H, W, x.device)  # (HW, C)
        seq = seq + pe.unsqueeze(0)                      # (B, HW, C)

        # ── Self-attention block ───────────────────────────────────────────
        attn_out, _ = self.self_attn(seq, seq, seq)
        seq = self.norm1(seq + self.drop1(attn_out))

        # ── FFN block ──────────────────────────────────────────────────────
        ffn_out = self.ffn(seq)
        seq = self.norm2(seq + self.drop2(ffn_out))

        # Reshape back to spatial: (B, C, H, W)
        out = seq.permute(0, 2, 1).view(B, C, H, W)
        return out
