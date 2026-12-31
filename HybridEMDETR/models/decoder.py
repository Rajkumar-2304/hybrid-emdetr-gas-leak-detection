"""
4-Layer Cross-Attention Decoder for Hybrid EM-DETR.

Each decoder layer cross-attends queries to one feature scale:
  Layer 0 → S1  (40×40 = 1600 tokens)  — finest spatial detail
  Layer 1 → S2  (20×20 =  400 tokens)
  Layer 2 → S3  (10×10 =  100 tokens)
  Layer 3 → S3* ( 5× 5 =   25 tokens)  — deepest semantic content

This one-scale-per-layer design follows EM-DETR's efficiency principle:
each layer can specialize at its scale without attending to redundant tokens.
"""
import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── 2D sinusoidal PE helper ────────────────────────────────────────────────────

def build_2d_sinusoidal_pe(H: int, W: int, dim: int, device: torch.device) -> torch.Tensor:
    """
    Build a 2D sinusoidal positional encoding for a H×W grid.

    Returns: (H*W, dim) tensor.
    """
    dim_half = dim // 2
    div_term = torch.exp(
        torch.arange(0, dim_half, 2, dtype=torch.float32, device=device)
        * (-math.log(10000.0) / dim_half)
    )
    y_pos = torch.arange(H, dtype=torch.float32, device=device).unsqueeze(1)
    x_pos = torch.arange(W, dtype=torch.float32, device=device).unsqueeze(1)

    pe_y = torch.zeros(H, dim_half, device=device)
    pe_y[:, 0::2] = torch.sin(y_pos * div_term)
    pe_y[:, 1::2] = torch.cos(y_pos * div_term)

    pe_x = torch.zeros(W, dim_half, device=device)
    pe_x[:, 0::2] = torch.sin(x_pos * div_term)
    pe_x[:, 1::2] = torch.cos(x_pos * div_term)

    pe = torch.cat(
        [pe_y.unsqueeze(1).expand(H, W, dim_half),
         pe_x.unsqueeze(0).expand(H, W, dim_half)],
        dim=-1
    )  # (H, W, dim)
    return pe.view(H * W, dim)


# ── Single decoder layer ───────────────────────────────────────────────────────

class DecoderLayer(nn.Module):
    """
    One DETR-style decoder layer:
        self-attention (queries) → cross-attention (queries ← memory) → FFN

    Args:
        hidden_dim: query and memory feature dimension.
        num_heads:  attention heads.
        ffn_dim:    FFN inner dimension.
        dropout:    dropout rate.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 8,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        # Self-attention on queries
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads,
            dropout=dropout, batch_first=True,
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.drop1 = nn.Dropout(dropout)

        # Cross-attention: queries attend to memory (feature map)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads,
            dropout=dropout, batch_first=True,
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop2 = nn.Dropout(dropout)

        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
        )
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.drop3 = nn.Dropout(dropout)

    def forward(
        self,
        queries: torch.Tensor,       # (B, N_q, hidden_dim)
        memory: torch.Tensor,        # (B, H*W, hidden_dim) — flattened feature map
        query_pos: torch.Tensor,     # (B, N_q, hidden_dim) — query positional encoding
        memory_pos: torch.Tensor,    # (B, H*W, hidden_dim) — memory positional encoding
    ) -> torch.Tensor:
        """Returns refined queries: (B, N_q, hidden_dim)."""

        # Inject positional encodings as additive bias
        q_with_pos = queries + query_pos
        m_with_pos = memory + memory_pos

        # ── Self-attention ────────────────────────────────────────────────
        sa_out, _ = self.self_attn(q_with_pos, q_with_pos, queries)
        queries = self.norm1(queries + self.drop1(sa_out))

        # ── Cross-attention ───────────────────────────────────────────────
        ca_out, _ = self.cross_attn(
            query=queries + query_pos,
            key=m_with_pos,
            value=memory,
        )
        queries = self.norm2(queries + self.drop2(ca_out))

        # ── FFN ───────────────────────────────────────────────────────────
        ffn_out = self.ffn(queries)
        queries = self.norm3(queries + self.drop3(ffn_out))

        return queries


# ── Full 4-layer decoder ───────────────────────────────────────────────────────

class HybridDecoder(nn.Module):
    """
    4-layer cross-attention decoder. Each layer attends to one feature scale.

    Scale assignment:
        Layer 0 → S1  (finest, 40×40)
        Layer 1 → S2  (20×20)
        Layer 2 → S3  (10×10)
        Layer 3 → S3* (deepest, 5×5)

    Args:
        num_layers: number of decoder layers (must equal len(scale_keys)).
        hidden_dim: feature and query dimension.
        num_heads:  attention heads.
        ffn_dim:    FFN inner dimension.
        dropout:    dropout rate.
    """

    # Keys into the fused-features dict, one per decoder layer
    SCALE_KEYS = ["S1", "S2", "S3", "S3_star"]

    def __init__(
        self,
        num_layers: int = 4,
        hidden_dim: int = 256,
        num_heads: int = 8,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert num_layers == len(self.SCALE_KEYS), \
            f"num_layers must be {len(self.SCALE_KEYS)} to match scale keys"

        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleList([
            DecoderLayer(hidden_dim, num_heads, ffn_dim, dropout)
            for _ in range(num_layers)
        ])

        # Query positional encoding (learned, shared across all layers)
        # Represents the positional encoding for each of the N_q queries
        # Will be set when query_seeding provides reference_points

    def _build_query_pos(
        self,
        reference_points: torch.Tensor,  # (B, N_q, 2) normalized xy in [0,1]
        hidden_dim: int,
    ) -> torch.Tensor:
        """
        Convert normalized reference point coordinates to sinusoidal positional encodings.

        Returns:
            (B, N_q, hidden_dim)
        """
        B, N, _ = reference_points.shape
        x = reference_points[:, :, 0]  # (B, N)
        y = reference_points[:, :, 1]  # (B, N)

        dim_half = hidden_dim // 2
        div_term = torch.exp(
            torch.arange(0, dim_half, 2, dtype=torch.float32, device=reference_points.device)
            * (-math.log(10000.0) / dim_half)
        )  # (dim_half//2,)

        pe = torch.zeros(B, N, hidden_dim, device=reference_points.device)
        # x encoding in first half
        pe[:, :, 0:dim_half:2] = torch.sin(x.unsqueeze(-1) * div_term)
        pe[:, :, 1:dim_half:2] = torch.cos(x.unsqueeze(-1) * div_term)
        # y encoding in second half
        pe[:, :, dim_half::2]  = torch.sin(y.unsqueeze(-1) * div_term)
        pe[:, :, dim_half+1::2] = torch.cos(y.unsqueeze(-1) * div_term)

        return pe

    def forward(
        self,
        queries: torch.Tensor,                      # (B, N_q, hidden_dim)
        fused_features: Dict[str, torch.Tensor],    # from UMFF + suppression
        reference_points: torch.Tensor,             # (B, N_q, 2) from query seeding
    ) -> torch.Tensor:
        """
        Args:
            queries:         initial query embeddings (B, N_q, hidden_dim).
            fused_features:  dict of 4 feature maps after UMFF and SCASM.
            reference_points:(B, N_q, 2) normalized spatial reference coordinates.

        Returns:
            refined_queries: (B, N_q, hidden_dim) after all 4 decoder layers.
        """
        # Build query positional encoding from reference points
        query_pos = self._build_query_pos(reference_points, self.hidden_dim)  # (B, N_q, hidden_dim)

        for layer, scale_key in zip(self.layers, self.SCALE_KEYS):
            feat = fused_features[scale_key]          # (B, C, H, W)
            B, C, H, W = feat.shape

            # Flatten feature map to sequence
            memory = feat.flatten(2).permute(0, 2, 1)          # (B, H*W, C)

            # Build 2D sinusoidal PE for this scale's memory
            mem_pe = build_2d_sinusoidal_pe(H, W, self.hidden_dim, feat.device)  # (H*W, C)
            mem_pe = mem_pe.unsqueeze(0).expand(B, -1, -1)                        # (B, H*W, C)

            queries = layer(queries, memory, query_pos, mem_pe)

        return queries
