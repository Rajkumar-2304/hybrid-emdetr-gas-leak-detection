"""models package — Hybrid EM-DETR architecture without SCASM module."""
from .hybrid_em_detr import HybridEMDETR_NoSCASM

# Alias for drop-in compatibility
HybridEMDETR = HybridEMDETR_NoSCASM

def build_model(cfg: dict):
    return HybridEMDETR_NoSCASM(cfg)
