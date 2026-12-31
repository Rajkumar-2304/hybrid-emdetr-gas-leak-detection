"""
Foreground-Aware Query Seeding — Novel contribution of Hybrid EM-DETR.

Standard DETR initializes all N object queries with purely random / learned
positional embeddings. Here, the top-M highest weak-signal locations are used
to seed the reference points of M queries so they start already pointing
at candidate gas plume regions.

The remaining (N - M) queries keep their standard learned embeddings.
"""
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ForegroundAwareQuerySeeding(nn.Module):
    """
    Seeds M out of N object query reference points from the LCNR weak-signal map.

    Args:
        num_queries:  total number of object queries (default 100).
        num_seeded:   number of queries to seed from the weak-signal map (default 30).
        hidden_dim:   query embedding dimension (default 256).
        image_size:   spatial size of the finest feature map (default 40, for S1=40×40).
    """

    def __init__(
        self,
        num_queries: int = 100,
        num_seeded: int = 30,
        hidden_dim: int = 256,
        finest_feat_size: int = 40,
    ) -> None:
        super().__init__()
        assert num_seeded <= num_queries, "num_seeded must be <= num_queries"
        self.num_queries     = num_queries
        self.num_seeded      = num_seeded
        self.num_learned     = num_queries - num_seeded
        self.hidden_dim      = hidden_dim
        self.finest_feat_size = finest_feat_size

        # Learnable query content embeddings for ALL queries
        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        # Learnable reference points for the (N - M) non-seeded queries
        # These are in normalized [0,1] xy space
        self.learned_ref_points = nn.Parameter(
            torch.rand(self.num_learned, 2)  # (N-M, 2) random init in [0,1]
        )

    def forward(
        self,
        weak_score_map: torch.Tensor,  # (B, 1, H_s, W_s) — at S3* resolution (5×5)
        batch_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            weak_score_map: (B, 1, H_s, W_s) from LCNRHead.
            batch_size:     B (can differ from weak_score_map.shape[0] for safety).

        Returns:
            query_embeds:    (B, N, hidden_dim) — content embeddings for all N queries.
            reference_points:(B, N, 2)          — normalized (x, y) in [0,1],
                                                   seeded for first M, learned for rest.
        """
        B = batch_size
        device = weak_score_map.device
        F_size = self.finest_feat_size  # finest resolution (e.g., 40)

        # ── Upsample weak_score_map to finest resolution ───────────────────
        score_fine = F.interpolate(
            weak_score_map,
            size=(F_size, F_size),
            mode="bilinear",
            align_corners=False,
        )  # (B, 1, F_size, F_size)

        # Flatten spatial dims: (B, F_size*F_size)
        score_flat = score_fine.view(B, -1)

        # ── Top-M indices per batch item ───────────────────────────────────
        topk_vals, topk_idx = torch.topk(score_flat, self.num_seeded, dim=1)
        # topk_idx: (B, M) — flat indices into the F_size×F_size grid

        # Convert flat index → (row, col) → normalized (x, y)
        rows = (topk_idx // F_size).float()                # (B, M)
        cols = (topk_idx  % F_size).float()                # (B, M)

        # Cell-center normalized coords: (col + 0.5) / F_size
        x_norm = (cols + 0.5) / F_size   # (B, M) in (0,1)
        y_norm = (rows + 0.5) / F_size   # (B, M) in (0,1)

        # Seeded reference points: (B, M, 2)
        seeded_ref = torch.stack([x_norm, y_norm], dim=-1)

        # Learned reference points: (N-M, 2) → broadcast over batch → (B, N-M, 2)
        learned_ref = self.learned_ref_points.sigmoid()          # ensure [0,1]
        learned_ref = learned_ref.unsqueeze(0).expand(B, -1, -1) # (B, N-M, 2)

        # Concatenate: seeded queries first, learned queries second
        reference_points = torch.cat([seeded_ref, learned_ref], dim=1)  # (B, N, 2)

        # ── Query content embeddings ───────────────────────────────────────
        # Same learnable embedding for all queries, broadcast over batch
        query_embeds = self.query_embed.weight                        # (N, hidden_dim)
        query_embeds = query_embeds.unsqueeze(0).expand(B, -1, -1)   # (B, N, hidden_dim)

        return query_embeds, reference_points
