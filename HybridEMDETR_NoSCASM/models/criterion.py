import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.box_ops import box_cxcywh_to_xyxy, generalized_box_iou


class SetCriterion(nn.Module):
    """
    Computes loss for Hybrid EM-DETR:
      1. Classification loss (Cross-Entropy with eos_coef=0.1 on background class)
      2. Bounding Box loss (L1 loss + GIoU loss)
      3. Preauxiliary loss (applied to initial object queries)
      4. Novel LCNR auxiliary loss (MSE between predicted weak-score map and physical LCNR target)
    """
    def __init__(
        self,
        matcher,
        num_classes: int = 1,
        loss_cls: float = 1.0,
        loss_bbox: float = 5.0,
        loss_giou: float = 2.0,
        loss_preaux: float = 1.0,
        lambda_lcnr: float = 0.5,
        eos_coef: float = 0.1
    ):
        super().__init__()
        self.matcher = matcher
        self.num_classes = num_classes
        self.weight_cls = loss_cls
        self.weight_bbox = loss_bbox
        self.weight_giou = loss_giou
        self.weight_preaux = loss_preaux
        self.weight_lcnr = lambda_lcnr

        # Weight vector for cross-entropy with background class
        empty_weight = torch.ones(num_classes + 1)
        empty_weight[-1] = eos_coef  # 0.1 suppresses background domination
        self.register_buffer("empty_weight", empty_weight)

    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def get_loss_labels(self, outputs, targets, indices, num_boxes):
        src_logits = outputs["pred_logits"]
        idx = self._get_src_permutation_idx(indices)

        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(
            src_logits.shape[:2], self.num_classes, dtype=torch.int64, device=src_logits.device
        )
        target_classes[idx] = target_classes_o

        loss_ce = F.cross_entropy(
            src_logits.transpose(1, 2), target_classes, weight=self.empty_weight
        )
        return {"loss_ce": loss_ce}

    def get_loss_boxes(self, outputs, targets, indices, num_boxes):
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs["pred_boxes"][idx]
        target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)

        if len(src_boxes) == 0:
            return {
                "loss_bbox": src_boxes.sum() * 0.0,
                "loss_giou": src_boxes.sum() * 0.0
            }

        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction="none")
        loss_bbox = loss_bbox.sum() / max(num_boxes, 1)

        loss_giou = 1.0 - torch.diag(generalized_box_iou(
            box_cxcywh_to_xyxy(src_boxes),
            box_cxcywh_to_xyxy(target_boxes)
        ))
        loss_giou = loss_giou.sum() / max(num_boxes, 1)

        return {"loss_bbox": loss_bbox, "loss_giou": loss_giou}

    def get_loss_preaux(self, outputs, targets, indices, num_boxes):
        idx = self._get_src_permutation_idx(indices)
        src_logits = outputs["preaux_logits"]
        src_boxes = outputs["preaux_boxes"][idx]
        target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)

        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(
            src_logits.shape[:2], self.num_classes, dtype=torch.int64, device=src_logits.device
        )
        target_classes[idx] = target_classes_o

        loss_preaux_ce = F.cross_entropy(
            src_logits.transpose(1, 2), target_classes, weight=self.empty_weight
        )

        if len(src_boxes) == 0:
            loss_preaux_box = src_boxes.sum() * 0.0
        else:
            loss_giou = 1.0 - torch.diag(generalized_box_iou(
                box_cxcywh_to_xyxy(src_boxes),
                box_cxcywh_to_xyxy(target_boxes)
            ))
            loss_preaux_box = loss_giou.sum() / max(num_boxes, 1)

        return {"loss_preaux": loss_preaux_ce + loss_preaux_box}

    def get_loss_lcnr(self, outputs, targets):
        pred_map = outputs["weak_score_map"]  # [B, 1, H, W]
        target_maps = torch.stack([t["lcnr_target"] for t in targets], dim=0).to(pred_map.device)
        return {"loss_lcnr": F.mse_loss(pred_map, target_maps)}

    def forward(self, outputs, targets):
        indices = self.matcher(outputs, targets)

        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = max(num_boxes, 1)

        losses = {}
        losses.update(self.get_loss_labels(outputs, targets, indices, num_boxes))
        losses.update(self.get_loss_boxes(outputs, targets, indices, num_boxes))
        losses.update(self.get_loss_preaux(outputs, targets, indices, num_boxes))
        losses.update(self.get_loss_lcnr(outputs, targets))

        # Total weighted loss
        total_loss = (
            self.weight_cls * losses["loss_ce"]
            + self.weight_bbox * losses["loss_bbox"]
            + self.weight_giou * losses["loss_giou"]
            + self.weight_preaux * losses["loss_preaux"]
            + self.weight_lcnr * losses["loss_lcnr"]
        )
        losses["total_loss"] = total_loss
        return losses
