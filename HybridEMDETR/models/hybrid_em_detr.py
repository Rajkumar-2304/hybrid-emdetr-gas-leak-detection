"""
HybridEMDETR — Full model assembly.

Wires together all modules in the correct forward-pass order:
  1. ResNetBackbone → S1, S2, S3, S3*
  2. HexDWSP on S3* (conditional on config)
  3. SingleLayerEncoder on S3*
  4. LCNRHead → weak_score_map (conditional)
  5. FeatureBoosting on S3* (conditional)
  6. UMFF reverse fusion
  7. SCAsmSuppression (conditional)
  8. ForegroundAwareQuerySeeding → query_embeds, reference_points (conditional)
  9. Pre-auxiliary prediction heads (conditional)
  10. HybridDecoder (4 layers, one scale each)
  11. Final class + box prediction heads
"""
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone          import ResNetBackbone
from .hex_dwsp          import HexDWSP
from .encoder           import SingleLayerEncoder
from .lcnr_head         import LCNRHead, FeatureBoosting
from .umff              import UMFF
from .scasm_suppression import SCAsmSuppression
from .query_seeding     import ForegroundAwareQuerySeeding
from .decoder           import HybridDecoder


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


# ── Main model ─────────────────────────────────────────────────────────────────

class HybridEMDETR(nn.Module):
    """
    Hybrid EM-DETR model for infrared gas leak detection.

    Ablation flags in config['ablation'] control which novel modules are active:
      use_hex_dwsp:           Hex-DWSP receptive-field expansion
      use_lcnr_head:          LCNR-guided weak-signal head
      use_feature_boosting:   Feature boosting by weak-signal map
      use_adaptive_suppression: SCASM-style adaptive channel suppression
      use_query_seeding:      Foreground-aware query seeding
      use_preaux_loss:        Pre-auxiliary loss head

    Args:
        config: merged config dict (from YAML loader in train.py).
    """

    def __init__(self, config: Dict) -> None:
        super().__init__()

        m_cfg  = config["model"]
        a_cfg  = config.get("ablation", {})

        hidden_dim     = m_cfg["hidden_dim"]
        num_queries    = m_cfg["num_queries"]
        num_seeded     = m_cfg["num_seeded_queries"]
        num_dec_layers = m_cfg["num_decoder_layers"]
        num_heads      = m_cfg["num_heads"]
        ffn_dim        = m_cfg["ffn_dim"]
        dropout        = m_cfg["dropout"]
        num_classes    = config["dataset"]["num_classes"]

        # ── Ablation flags ─────────────────────────────────────────────────
        self.use_hex_dwsp          = a_cfg.get("use_hex_dwsp", True)
        self.use_lcnr_head         = a_cfg.get("use_lcnr_head", True)
        self.use_feature_boosting  = a_cfg.get("use_feature_boosting", True)
        self.use_adaptive_suppression = a_cfg.get("use_adaptive_suppression", True)
        self.use_query_seeding     = a_cfg.get("use_query_seeding", True)
        self.use_preaux_loss       = a_cfg.get("use_preaux_loss", True)

        # ── Module instantiation ───────────────────────────────────────────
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

        self.umff = UMFF(hidden_dim=hidden_dim)

        if self.use_adaptive_suppression:
            self.scasm = SCAsmSuppression(
                rho_min=m_cfg.get("rho_min", 0.5),
                rho_max=m_cfg.get("rho_max", 0.9),
            )

        self.query_seeding = ForegroundAwareQuerySeeding(
            num_queries=num_queries,
            num_seeded=num_seeded if self.use_query_seeding else 0,
            hidden_dim=hidden_dim,
            finest_feat_size=40,   # S1 spatial size for 320×320 input
        )

        self.decoder = HybridDecoder(
            num_layers=num_dec_layers,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            dropout=dropout,
        )

        # ── Prediction heads ───────────────────────────────────────────────
        # +1 for the "no object" background class
        self.class_head = nn.Linear(hidden_dim, num_classes + 1)
        self.box_head   = MLP(hidden_dim, hidden_dim, 4, num_layers=3)

        # Pre-auxiliary heads (before decoder) — same architecture
        if self.use_preaux_loss:
            self.preaux_class_head = nn.Linear(hidden_dim, num_classes + 1)
            self.preaux_box_head   = MLP(hidden_dim, hidden_dim, 4, num_layers=3)

        # ── Weight initialization ──────────────────────────────────────────
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize prediction head weights."""
        nn.init.constant_(self.class_head.bias, 0.0)
        nn.init.xavier_uniform_(self.class_head.weight)
        # Box head: final layer bias → 0.5 (predict center-ish boxes initially)
        nn.init.constant_(self.box_head.layers[-1].bias, 0.5)

    def backbone_parameters(self):
        return self.backbone.backbone_parameters()

    def other_parameters(self):
        """All non-backbone parameters for the main learning rate group."""
        backbone_ids = set(id(p) for p in self.backbone.backbone_parameters())
        return [p for p in self.parameters() if id(p) not in backbone_ids]

    def forward(
        self,
        images: torch.Tensor,
        lcnr_target_map: Optional[torch.Tensor] = None,
    ) -> Dict:
        """
        Full forward pass.

        Args:
            images:          (B, 3, 320, 320) normalized input.
            lcnr_target_map: (B, 1, 5, 5) precomputed LCNR targets (None at inference).

        Returns:
            dict with keys:
              'pred_logits':   (B, N_q, num_classes+1)
              'pred_boxes':    (B, N_q, 4) — sigmoid-normalized cxcywh
              'weak_score_map':(B, 1, 5, 5) — None if LCNR head disabled
              'preaux_logits': (B, N_q, num_classes+1) — None if preaux disabled
              'preaux_boxes':  (B, N_q, 4) — None if preaux disabled
              'lcnr_loss':     scalar tensor
        """
        B = images.shape[0]

        # ── 1. Backbone ────────────────────────────────────────────────────
        feats = self.backbone(images)   # {'S1':…, 'S2':…, 'S3':…, 'S3_star':…}
        S1, S2, S3, S3star = feats["S1"], feats["S2"], feats["S3"], feats["S3_star"]

        # ── 2. Hex-DWSP on S3* ────────────────────────────────────────────
        if self.use_hex_dwsp:
            S3star = self.hex_dwsp(S3star)

        # ── 3. Single-layer self-attention encoder ────────────────────────
        S3star_enc = self.encoder(S3star)   # (B, 256, 5, 5)

        # ── 4. LCNR-guided head ────────────────────────────────────────────
        weak_score_map = None
        lcnr_loss      = torch.tensor(0.0, device=images.device)

        if self.use_lcnr_head:
            weak_score_map = self.lcnr_head(S3star_enc)   # (B, 1, 5, 5)
            if lcnr_target_map is not None:
                lcnr_loss = self.lcnr_head.compute_loss(weak_score_map, lcnr_target_map)
        else:
            # Fallback: uniform score map of 0.5 (no boosting effect)
            weak_score_map = torch.full(
                (B, 1, S3star_enc.shape[2], S3star_enc.shape[3]),
                0.5, device=images.device,
            )

        # ── 5. Feature boosting ────────────────────────────────────────────
        if self.use_feature_boosting and self.use_lcnr_head:
            S3star_enh = self.feature_boosting(S3star_enc, weak_score_map)
        else:
            S3star_enh = S3star_enc

        # ── 6. UMFF reverse fusion ─────────────────────────────────────────
        fused = self.umff(S1, S2, S3, S3star_enh)

        # ── 7. SCASM adaptive suppression ─────────────────────────────────
        if self.use_adaptive_suppression:
            fused = self.scasm(fused, weak_score_map)

        # ── 8. Query seeding ───────────────────────────────────────────────
        query_embeds, reference_points = self.query_seeding(weak_score_map, B)
        # query_embeds:     (B, N_q, hidden_dim)
        # reference_points: (B, N_q, 2)

        # ── 9. Pre-auxiliary predictions (before decoder) ──────────────────
        preaux_logits = None
        preaux_boxes  = None
        if self.use_preaux_loss:
            preaux_logits = self.preaux_class_head(query_embeds)
            preaux_boxes  = torch.sigmoid(self.preaux_box_head(query_embeds))

        # ── 10. Decoder ────────────────────────────────────────────────────
        refined_queries = self.decoder(query_embeds, fused, reference_points)
        # refined_queries: (B, N_q, hidden_dim)

        # ── 11. Final prediction heads ─────────────────────────────────────
        pred_logits = self.class_head(refined_queries)              # (B, N_q, C+1)
        pred_boxes  = torch.sigmoid(self.box_head(refined_queries)) # (B, N_q, 4) in (0,1)

        return {
            "pred_logits":    pred_logits,
            "pred_boxes":     pred_boxes,
            "weak_score_map": weak_score_map,
            "preaux_logits":  preaux_logits,
            "preaux_boxes":   preaux_boxes,
            "lcnr_loss":      lcnr_loss,
        }


# ── Factory function ───────────────────────────────────────────────────────────

def build_model(config: Dict) -> HybridEMDETR:
    """Construct a HybridEMDETR model from a config dict."""
    return HybridEMDETR(config)
