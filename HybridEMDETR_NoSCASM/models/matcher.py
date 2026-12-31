import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment
from utils.box_ops import box_cxcywh_to_xyxy, generalized_box_iou


class HungarianMatcher(nn.Module):
    """
    Hungarian Bipartite Matcher:
    Solves optimal 1-to-1 assignment between predictions and ground-truth objects:
        C_match = -cost_class * p(c_i) + cost_bbox * L1(b_i, b^_j) - cost_giou * GIoU(b_i, b^_j)
    """
    def __init__(self, cost_class: float = 1.0, cost_bbox: float = 5.0, cost_giou: float = 2.0):
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou

    @torch.no_grad()
    def forward(self, outputs: dict, targets: list):
        """
        outputs: dict with:
            - "pred_logits": [batch_size, num_queries, num_classes + 1]
            - "pred_boxes":  [batch_size, num_queries, 4]
        targets: list of dicts with:
            - "boxes":  [num_targets, 4]
            - "labels": [num_targets]
        Returns list of (index_i, index_j) matching tuples per batch item.
        """
        bs, num_queries = outputs["pred_logits"].shape[:2]

        out_prob = outputs["pred_logits"].softmax(-1)  # [bs, num_queries, num_classes + 1]
        out_bbox = outputs["pred_boxes"]               # [bs, num_queries, 4]

        indices = []
        for b in range(bs):
            tgt_boxes = targets[b]["boxes"]
            tgt_labels = targets[b]["labels"]

            if len(tgt_boxes) == 0:
                indices.append((
                    torch.as_tensor([], dtype=torch.int64),
                    torch.as_tensor([], dtype=torch.int64)
                ))
                continue

            # Class cost: -p(c_i)
            cost_class = -out_prob[b, :, tgt_labels]  # [num_queries, num_targets]

            # L1 box cost
            cost_bbox = torch.cdist(out_bbox[b], tgt_boxes, p=1)  # [num_queries, num_targets]

            # GIoU cost
            cost_giou = -generalized_box_iou(
                box_cxcywh_to_xyxy(out_bbox[b]),
                box_cxcywh_to_xyxy(tgt_boxes)
            )

            # Combined cost
            C = self.cost_bbox * cost_bbox + self.cost_class * cost_class + self.cost_giou * cost_giou
            C = C.cpu()

            # Hungarian linear sum assignment
            i, j = linear_sum_assignment(C.numpy())
            indices.append((
                torch.as_tensor(i, dtype=torch.int64),
                torch.as_tensor(j, dtype=torch.int64)
            ))

        return [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices]
