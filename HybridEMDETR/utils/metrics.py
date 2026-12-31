import json
import torch
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


class COCOEvaluator:
    """
    Evaluates predictions against COCO ground truth using pycocotools:
    - Automatically un-pads letterboxed bounding boxes back to native 320x240 image space.
    - Computes AP, AP50, AP75, AP_small, AP_medium, AP_large.
    """
    def __init__(self, coco_gt_path: str):
        self.coco_gt = COCO(coco_gt_path)
        self.results = []

    def update(self, predictions: dict, targets: list, img_size: int = 320):
        """
        predictions:
            - 'pred_logits': [B, 100, num_classes + 1]
            - 'pred_boxes':  [B, 100, 4] normalized (cx, cy, w, h)
        targets: list of dicts with 'image_id' and 'orig_size'
        """
        pred_logits = predictions["pred_logits"].softmax(-1)
        pred_boxes = predictions["pred_boxes"]

        for b in range(len(targets)):
            img_id = int(targets[b]["image_id"].item())
            orig_h, orig_w = targets[b]["orig_size"].tolist()

            pad_top = (img_size - orig_h) // 2
            pad_left = (img_size - orig_w) // 2

            # Foreground scores: class 0
            scores = pred_logits[b, :, 0]
            boxes = pred_boxes[b]

            for score, box in zip(scores, boxes):
                score_val = float(score.item())
                if score_val < 0.05:  # Evaluation threshold
                    continue

                cx, cy, w, h = box.tolist()
                # Denormalize to 320x320
                cx_px, cy_px = cx * img_size, cy * img_size
                w_px, h_px = w * img_size, h * img_size

                # Top-left corner on padded image
                x1_pad = cx_px - w_px / 2.0
                y1_pad = cy_px - h_px / 2.0

                # Un-pad to original image coordinates
                x1_orig = max(0.0, x1_pad - pad_left)
                y1_orig = max(0.0, y1_pad - pad_top)
                w_orig = min(float(orig_w) - x1_orig, w_px)
                h_orig = min(float(orig_h) - y1_orig, h_px)

                if w_orig <= 0 or h_orig <= 0:
                    continue

                self.results.append({
                    "image_id": img_id,
                    "category_id": 0,
                    "bbox": [round(x1_orig, 2), round(y1_orig, 2), round(w_orig, 2), round(h_orig, 2)],
                    "score": round(score_val, 4)
                })

    def evaluate(self):
        if len(self.results) == 0:
            return {
                "AP": 0.0, "AP50": 0.0, "AP75": 0.0,
                "AP_s": 0.0, "AP_m": 0.0, "AP_l": 0.0
            }

        coco_dt = self.coco_gt.loadRes(self.results)
        coco_eval = COCOeval(self.coco_gt, coco_dt, "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        stats = coco_eval.stats
        return {
            "AP": round(float(stats[0]), 4),
            "AP50": round(float(stats[1]), 4),
            "AP75": round(float(stats[2]), 4),
            "AP_s": round(float(stats[3]), 4),
            "AP_m": round(float(stats[4]), 4),
            "AP_l": round(float(stats[5]), 4)
        }
