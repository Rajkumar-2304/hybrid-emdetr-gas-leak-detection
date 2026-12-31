import os
import json
import argparse
import yaml
import torch
import numpy as np
from tqdm import tqdm
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader

from data.dataset import IIGDataset, collate_fn
from models.hybrid_em_detr import HybridEMDETR_NoSCASM

def evaluate_no_scasm(checkpoint_path: str = None, config_path: str = None):
    root_dir = os.path.dirname(os.path.abspath(__file__))
    if config_path is None:
        config_path = os.path.join(root_dir, "configs", "config.yaml")
    if checkpoint_path is None:
        checkpoint_path = os.path.join(root_dir, "checkpoints", "checkpoint_best.pth")

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation Platform: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Model Architecture: HybridEMDETR_NoSCASM (UMFF -> Decoder Direct Pass)")
    print(f"Loading weights: {checkpoint_path}")

    # Build model without SCASM
    cfg["model"]["pretrained_backbone"] = False
    model = HybridEMDETR_NoSCASM(cfg).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    msg = model.load_state_dict(state_dict, strict=True)
    print(f"Model weights loaded successfully: {msg}")
    model.eval()

    # Load test dataset
    test_dataset = IIGDataset(
        coco_root=cfg["data"]["coco_root"],
        ann_file=cfg["data"]["test_ann"],
        lcnr_cache_file=cfg["data"]["lcnr_cache"],
        img_size=cfg["data"]["img_size"],
        tau=cfg["data"]["tau"],
        grid_size=cfg["data"]["lcnr_grid_size"],
        is_train=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True
    )

    full_coco = COCO(cfg["data"]["test_ann"])
    img_size = cfg["data"]["img_size"]
    all_results = []

    print(f"Running inference across {len(test_dataset)} test infrared images...")
    with torch.no_grad():
        for images, targets in tqdm(test_loader, desc="Inference (No SCASM)"):
            images = images.to(device)
            with torch.amp.autocast("cuda"):
                outputs = model(images)

            pred_logits = outputs["pred_logits"].softmax(-1)
            pred_boxes = outputs["pred_boxes"]

            for b in range(len(targets)):
                img_id = int(targets[b]["image_id"].item())
                orig_h, orig_w = targets[b]["orig_size"].tolist()

                pad_top = (img_size - orig_h) // 2
                pad_left = (img_size - orig_w) // 2

                scores = pred_logits[b, :, 0]
                boxes = pred_boxes[b]

                for score, box in zip(scores, boxes):
                    score_val = float(score.item())
                    if score_val < 0.05:
                        continue

                    cx, cy, w, h = box.tolist()
                    cx_px, cy_px = cx * img_size, cy * img_size
                    w_px, h_px = w * img_size, h * img_size

                    x1_pad = cx_px - w_px / 2.0
                    y1_pad = cy_px - h_px / 2.0

                    x1_orig = max(0.0, x1_pad - pad_left)
                    y1_orig = max(0.0, y1_pad - pad_top)
                    w_orig = min(float(orig_w) - x1_orig, w_px)
                    h_orig = min(float(orig_h) - y1_orig, h_px)

                    if w_orig <= 0 or h_orig <= 0:
                        continue

                    all_results.append({
                        "image_id": img_id,
                        "category_id": 0,
                        "bbox": [round(x1_orig, 2), round(y1_orig, 2), round(w_orig, 2), round(h_orig, 2)],
                        "score": round(score_val, 4)
                    })

    # 1. Overall Evaluation
    coco_dt = full_coco.loadRes(all_results)
    coco_eval = COCOeval(full_coco, coco_dt, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    overall_metrics = {
        "AP": round(float(coco_eval.stats[0]), 4),
        "AP50": round(float(coco_eval.stats[1]), 4),
        "AP75": round(float(coco_eval.stats[2]), 4),
        "AP_s": round(float(coco_eval.stats[3]), 4),
        "AP_m": round(float(coco_eval.stats[4]), 4),
        "AP_l": round(float(coco_eval.stats[5]), 4)
    }

    # 2. Physics-guided LCNR Tertiles
    with open(cfg["data"]["lcnr_cache"], "r") as f:
        lcnr_cache = json.load(f)

    ann_dict = {a['id']: a for a in full_coco.dataset['annotations']}
    weak_ids = [aid for aid, a in ann_dict.items() if lcnr_cache.get(str(aid), 0.5) < 0.112]
    mod_ids = [aid for aid, a in ann_dict.items() if 0.112 <= lcnr_cache.get(str(aid), 0.5) <= 0.263]
    strong_ids = [aid for aid, a in ann_dict.items() if lcnr_cache.get(str(aid), 0.5) > 0.263]

    def eval_subset(ann_ids):
        sub_gt = COCO()
        ann_ids_set = set(ann_ids)
        sub_anns = [a for a in full_coco.dataset['annotations'] if a['id'] in ann_ids_set]
        img_ids_set = set(a['image_id'] for a in sub_anns)
        sub_imgs = [img for img in full_coco.dataset['images'] if img['id'] in img_ids_set]
        sub_gt.dataset = {
            'images': sub_imgs,
            'annotations': sub_anns,
            'categories': full_coco.dataset['categories']
        }
        sub_gt.createIndex()
        sub_results = [r for r in all_results if r['image_id'] in img_ids_set]
        if len(sub_results) == 0:
            return {'AP': 0.0, 'AP50': 0.0, 'AP75': 0.0}
        dt = sub_gt.loadRes(sub_results)
        ev = COCOeval(sub_gt, dt, 'bbox')
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        return {
            'AP': round(float(ev.stats[0]), 4),
            'AP50': round(float(ev.stats[1]), 4),
            'AP75': round(float(ev.stats[2]), 4)
        }

    weak_metrics = eval_subset(weak_ids)
    mod_metrics = eval_subset(mod_ids)
    strong_metrics = eval_subset(strong_ids)

    summary = {
        "model": "HybridEMDETR_NoSCASM",
        "description": "UMFF features directly fed into Scale-Dedicated Decoder (without SCASM suppression)",
        "overall": overall_metrics,
        "tertiles": {
            "weak_plumes": weak_metrics,
            "moderate_plumes": mod_metrics,
            "strong_plumes": strong_metrics
        }
    }

    out_file = os.path.join(cfg["train"]["output_dir"], "evaluation_results_no_scasm.json")
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "="*55)
    print("HYBRID EM-DETR (WITHOUT SCASM) EVALUATION REPORT")
    print("="*55)
    print(f"Overall AP50:         {overall_metrics['AP50']*100:.2f}%")
    print(f"Overall AP:           {overall_metrics['AP']*100:.2f}%")
    print(f"Overall AP75:         {overall_metrics['AP75']*100:.2f}%")
    print(f"Overall AP_Large:     {overall_metrics['AP_l']*100:.2f}%")
    print("-" * 55)
    print(f"Weak Plumes (<0.112): {weak_metrics['AP50']*100:.2f}% AP50  (AP: {weak_metrics['AP']*100:.2f}%)")
    print(f"Moderate Plumes:      {mod_metrics['AP50']*100:.2f}% AP50  (AP: {mod_metrics['AP']*100:.2f}%)")
    print(f"Strong Plumes (>0.263): {strong_metrics['AP50']*100:.2f}% AP50  (AP: {strong_metrics['AP']*100:.2f}%)")
    print("="*55)
    print(f"Results saved to: {out_file}")
    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()
    evaluate_no_scasm(args.checkpoint, args.config)
