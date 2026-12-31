"""
HybridEMDETR_NoSCASM — Full model assembly WITHOUT SCASM suppression module.

Architectural Flow:
  1. ResNetBackbone → S1, S2, S3, S3*
  2. HexDWSP on S3* (conditional on config)
  3. SingleLayerEncoder on S3*
  4. LCNRHead → weak_score_map (conditional)
  5. FeatureBoosting on S3* (conditional)
  6. UMFF reverse fusion → fused features (S1, S2, S3, S3*)
  7. DIRECT PASS: Data from UMFF is directly passed to the Decoder (NO SCASM)
  8. ForegroundAwareQuerySeeding → query_embeds, reference_points
  9. Pre-auxiliary prediction heads (conditional)
  10. HybridDecoder (4 layers, scale-dedicated to S1, S2, S3, S3*)
  11. Final class + box prediction heads
"""
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone      import ResNetBackbone
from .hex_dwsp      import HexDWSP
from .encoder       import SingleLayerEncoder
from .lcnr_head     import LCNRHead, FeatureBoosting
from .umff          import UMFF
from .query_seeding import ForegroundAwareQuerySeeding
from .decoder       import HybridDecoder


# ── Helper: MLP for box prediction ────────────────────────────────────────────

class MLP(nn.Module):
    """Simple fully-connected multi-layer perceptron (used for box regression head)."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
    ) -> None:
        super().__init__()
        dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
        self.layers = nn.ModuleList([
            nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < len(self.layers) - 1 else layer(x)
        return x


# ── Main model without SCASM ──────────────────────────────────────────────────

class HybridEMDETR_NoSCASM(nn.Module):
    """
    Hybrid EM-DETR without SCASM.

    Multi-scale features output by UMFF are fed directly into the Scale-Dedicated
    Decoder, preserving 100% of spatial and channel representations without
    adaptive suppression.
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.cfg = cfg

        m_cfg = cfg.get("model", {})
        a_cfg = cfg.get("ablation", {})

        hidden_dim     = m_cfg.get("hidden_dim", 256)
        num_queries    = m_cfg.get("num_queries", 100)
        num_seeded     = m_cfg.get("num_seeded_queries", 30)
        num_dec_layers = m_cfg.get("num_decoder_layers", 4)
        num_heads      = m_cfg.get("num_heads", 8)
        ffn_dim        = m_cfg.get("ffn_dim", 1024)
        dropout        = m_cfg.get("dropout", 0.1)
        num_classes    = cfg.get("dataset", {}).get("num_classes", 1)

        # Ablation flags
        self.use_hex_dwsp          = a_cfg.get("use_hex_dwsp", True)
        self.use_lcnr_head         = a_cfg.get("use_lcnr_head", True)
        self.use_feature_boosting  = a_cfg.get("use_feature_boosting", True)
        self.use_query_seeding     = a_cfg.get("use_query_seeding", True)
        self.use_preaux_loss       = a_cfg.get("use_preaux_loss", True)

        # ── Core modules ───────────────────────────────────────────────────
        self.backbone = ResNetBackbone(
            hidden_dim=hidden_dim,
            pretrained=m_cfg.get("pretrained_backbone", True),
            freeze_layers=m_cfg.get("freeze_backbone_layers", 2),
        )

        if self.use_hex_dwsp:
            self.hex_dwsp = HexDWSP(
                channels=hidden_dim,
                rank=m_cfg.get("hex_dwsp_rank", 128),
            )

        self.encoder = SingleLayerEncoder(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            dropout=dropout,
        )

        if self.use_lcnr_head:
            self.lcnr_head = LCNRHead(hidden_dim=hidden_dim)
        if self.use_feature_boosting:
            self.feature_boosting = FeatureBoosting(alpha=m_cfg.get("alpha", 1.0))

        # UMFF reverse fusion
        self.umff = UMFF(hidden_dim=hidden_dim)

        # Direct Query Seeding
        self.query_seeding = ForegroundAwareQuerySeeding(
            num_queries=num_queries,
            num_seeded=num_seeded if self.use_query_seeding else 0,
            hidden_dim=hidden_dim,
            finest_feat_size=40,   # S1 spatial size for 320x320 input
        )

        # Scale-Dedicated Decoder (Direct input from UMFF)
        self.decoder = HybridDecoder(
            num_layers=num_dec_layers,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            dropout=dropout,
        )

        # ── Prediction heads ───────────────────────────────────────────────
        self.class_head = nn.Linear(hidden_dim, num_classes + 1)
        self.box_head   = MLP(hidden_dim, hidden_dim, 4, num_layers=3)

        if self.use_preaux_loss:
            self.preaux_class_head = nn.Linear(hidden_dim, num_classes + 1)
            self.preaux_box_head   = MLP(hidden_dim, hidden_dim, 4, num_layers=3)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize prediction head weights."""
        nn.init.constant_(self.class_head.bias, 0.0)
        nn.init.xavier_uniform_(self.class_head.weight)
        nn.init.constant_(self.box_head.layers[-1].bias, 0.5)

    def backbone_parameters(self):
        return self.backbone.backbone_parameters()

    def other_parameters(self):
        backbone_ids = set(id(p) for p in self.backbone.backbone_parameters())
        return [p for p in self.parameters() if id(p) not in backbone_ids]

    def forward(
        self,
        images: torch.Tensor,
        lcnr_target_map: Optional[torch.Tensor] = None,
    ) -> Dict:
        """
        Forward pass with direct UMFF -> Decoder connection (No SCASM).
        """
        B = images.shape[0]

        # 1. Backbone
        feats = self.backbone(images)
        S1, S2, S3, S3star = feats["S1"], feats["S2"], feats["S3"], feats["S3_star"]

        # 2. Hex-DWSP on S3*
        if self.use_hex_dwsp:
            S3star = self.hex_dwsp(S3star)

        # 3. Single-layer transformer encoder
        S3star_enc = self.encoder(S3star)

        # 4. LCNR auxiliary head
        weak_score_map = None
        lcnr_loss      = torch.tensor(0.0, device=images.device)

        if self.use_lcnr_head:
            weak_score_map = self.lcnr_head(S3star_enc)
            if lcnr_target_map is not None:
                lcnr_loss = self.lcnr_head.compute_loss(weak_score_map, lcnr_target_map)
        else:
            weak_score_map = torch.full(
                (B, 1, S3star_enc.shape[2], S3star_enc.shape[3]),
                0.5, device=images.device,
            )

        # 5. Feature boosting
        if self.use_feature_boosting and self.use_lcnr_head:
            S3star_enh = self.feature_boosting(S3star_enc, weak_score_map)
        else:
            S3star_enh = S3star_enc

        # 6. UMFF reverse fusion (S3* -> S3 -> S2 -> S1)
        fused = self.umff(S1, S2, S3, S3star_enh)

        # 7. DIRECT TO DECODER (SCASM bypassed/removed completely)
        # Query seeding from weak score map
        query_embeds, reference_points = self.query_seeding(weak_score_map, B)

        # 8. Pre-auxiliary predictions
        preaux_logits = None
        preaux_boxes  = None
        if self.use_preaux_loss:
            preaux_logits = self.preaux_class_head(query_embeds)
            preaux_boxes  = torch.sigmoid(self.preaux_box_head(query_embeds))

        # 9. Decoder directly receives fused features from UMFF
        refined_queries = self.decoder(query_embeds, fused, reference_points)

        # 10. Final predictions
        pred_logits = self.class_head(refined_queries)
        pred_boxes  = torch.sigmoid(self.box_head(refined_queries))

        return {
            "pred_logits":    pred_logits,
            "pred_boxes":     pred_boxes,
            "weak_score_map": weak_score_map,
            "preaux_logits":  preaux_logits,
            "preaux_boxes":   preaux_boxes,
            "lcnr_loss":      lcnr_loss,
        }
