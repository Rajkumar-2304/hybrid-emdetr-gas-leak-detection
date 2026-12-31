"""
Unified COCO Evaluator for all comparative models.
All models produce predictions in a standard format,
and this evaluator computes AP, AP50, AP75 using pycocotools.

Results are saved as JSON for later analysis.
"""

import os
import json
import time
import torch
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


class UnifiedCOCOEvaluator:
    """
    Evaluates predictions against COCO ground truth.

    All models must produce predictions in the format:
      List of dicts with keys:
        - image_id: int
        - category_id: int (0 for smoke)
        - bbox: [x, y, w, h] in original image coordinates
        - score: float
    """

    def __init__(self, coco_gt_path):
        self.coco_gt = COCO(coco_gt_path)
        self.results = []

    def add_predictions(self, predictions):
        """Add a batch of predictions."""
        self.results.extend(predictions)

    def add_torchvision_predictions(self, outputs, targets, img_size=640):
        """
        Convert torchvision detection output to COCO format.
        outputs: list of dicts with 'boxes' (xyxy), 'labels', 'scores'
        targets: list of dicts with 'image_id', 'orig_size'
        """
        for out, tgt in zip(outputs, targets):
            img_id = int(tgt["image_id"]) if isinstance(tgt["image_id"], (int, np.integer)) else int(tgt["image_id"].item())
            orig_h, orig_w = tgt["orig_size"]

            # Compute padding and scale used during preprocessing
            square_size = max(orig_h, orig_w)
            pad_top = (square_size - orig_h) // 2
            pad_left = (square_size - orig_w) // 2
            scale = img_size / square_size

            boxes = out["boxes"].cpu()
            scores = out["scores"].cpu()
            labels = out["labels"].cpu()

            for box, score, label in zip(boxes, scores, labels):
                if score.item() < 0.05:
                    continue

                x1, y1, x2, y2 = box.tolist()

                # Undo resize
                x1 /= scale
                y1 /= scale
                x2 /= scale
                y2 /= scale

                # Undo padding
                x1 -= pad_left
                y1 -= pad_top
                x2 -= pad_left
                y2 -= pad_top

                # Clip to original image
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(float(orig_w), x2)
                y2 = min(float(orig_h), y2)

                w = x2 - x1
                h = y2 - y1
                if w <= 0 or h <= 0:
                    continue

                self.results.append({
                    "image_id": img_id,
                    "category_id": 0,  # smoke
                    "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                    "score": round(score.item(), 4)
                })

    def add_detr_predictions(self, pred_logits, pred_boxes, targets, img_size=640):
        """
        Convert DETR-style output to COCO format.
        pred_logits: [B, N, num_classes+1] (softmax NOT applied)
        pred_boxes: [B, N, 4] normalized cxcywh
        """
        probs = pred_logits.softmax(-1)

        for b in range(len(targets)):
            img_id = int(targets[b]["image_id"]) if isinstance(targets[b]["image_id"], (int, np.integer)) else int(targets[b]["image_id"].item())
            orig_h, orig_w = targets[b]["orig_size"]

            square_size = max(orig_h, orig_w)
            pad_top = (square_size - orig_h) // 2
            pad_left = (square_size - orig_w) // 2
            scale = img_size / square_size

            # Class 0 = smoke (foreground)
            scores = probs[b, :, 0]
            boxes = pred_boxes[b]

            for score, box in zip(scores, boxes):
                score_val = float(score.item())
                if score_val < 0.05:
                    continue

                cx, cy, w, h = box.tolist()
                # Denormalize to img_size
                cx_px, cy_px = cx * img_size, cy * img_size
                w_px, h_px = w * img_size, h * img_size

                x1 = cx_px - w_px / 2.0
                y1 = cy_px - h_px / 2.0

                # Undo resize
                x1 /= scale
                y1 /= scale
                w_px /= scale
                h_px /= scale

                # Undo padding
                x1 -= pad_left
                y1 -= pad_top

                x1 = max(0, x1)
                y1 = max(0, y1)
                w_out = min(float(orig_w) - x1, w_px)
                h_out = min(float(orig_h) - y1, h_px)

                if w_out <= 0 or h_out <= 0:
                    continue

                self.results.append({
                    "image_id": img_id,
                    "category_id": 0,
                    "bbox": [round(x1, 2), round(y1, 2), round(w_out, 2), round(h_out, 2)],
                    "score": round(score_val, 4)
                })

    def evaluate(self):
        """Run COCO evaluation and return metrics dict."""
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


def save_model_results(model_name, metrics, params_M, gflops, latency_ms, output_dir, extra=None):
    """Save evaluation results in standardized JSON format."""
    os.makedirs(output_dir, exist_ok=True)
    result = {
        "model": model_name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "metrics": metrics,
        "efficiency": {
            "params_M": round(params_M, 2),
            "GFLOPs": round(gflops, 2) if gflops else None,
            "latency_ms": round(latency_ms, 2) if latency_ms else None
        }
    }
    if extra:
        result.update(extra)

    path = os.path.join(output_dir, f"{model_name}_results.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[✓] Results saved to {path}")
    return path


def count_parameters(model):
    """Count trainable parameters in millions."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6


def measure_latency(model, input_tensor, device, n_runs=100, warmup=10):
    """Measure average inference latency in ms."""
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(input_tensor)
        torch.cuda.synchronize()

        start = time.time()
        for _ in range(n_runs):
            _ = model(input_tensor)
            torch.cuda.synchronize()
        elapsed = (time.time() - start) / n_runs * 1000  # ms

    return elapsed
