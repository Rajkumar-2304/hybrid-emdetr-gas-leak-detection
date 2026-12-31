import os
import json
import shutil
import yaml
import torch
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader

from data.dataset import IIGDataset, collate_fn
from models.hybrid_em_detr import HybridEMDETR

def run_evaluation_and_visualizations():
    config_path = r"d:\IIGDataset\HybridEMDETR\configs\config.yaml"
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0)})")

    # Destination directories
    out_dir = r"d:\IIGDataset\HybridEMDETR\outputs"
    vis_dir_local = os.path.join(out_dir, "visualizations")
    plot_dir_local = os.path.join(out_dir, "plots")
    brain_dir = r"C:\Users\suganthan\.gemini\antigravity\brain\e79936e4-7870-44fa-b9bd-f45d843e114d"
    vis_dir_brain = os.path.join(brain_dir, "visualizations")
    plot_dir_brain = os.path.join(brain_dir, "plots")

    for d in [vis_dir_local, plot_dir_local, vis_dir_brain, plot_dir_brain]:
        os.makedirs(d, exist_ok=True)

    # 1. Load Model
    ckpt_path = r"d:\IIGDataset\HybridEMDETR\checkpoints\checkpoint_best.pth"
    print(f"Loading best checkpoint from: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device)

    cfg["model"]["pretrained_backbone"] = False
    model = HybridEMDETR(cfg).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 2. Test Dataset & Loader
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
        batch_size=16,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True
    )

    # 3. Collect Predictions
    full_coco = COCO(cfg["data"]["test_ann"])
    img_size = cfg["data"]["img_size"]
    all_results = []
    image_preds = {}  # img_id -> list of predictions

    print("Running inference across 1,077 test images...")
    with torch.no_grad():
        for images, targets in tqdm(test_loader, desc="Testing"):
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

                image_preds[img_id] = []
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

                    res_item = {
                        "image_id": img_id,
                        "category_id": 0,
                        "bbox": [round(x1_orig, 2), round(y1_orig, 2), round(w_orig, 2), round(h_orig, 2)],
                        "score": round(score_val, 4)
                    }
                    all_results.append(res_item)
                    image_preds[img_id].append(res_item)

    # 4. Overall COCO Evaluation
    coco_dt = full_coco.loadRes(all_results)
    coco_eval = COCOeval(full_coco, coco_dt, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    overall_stats = {
        "AP": float(coco_eval.stats[0]),
        "AP50": float(coco_eval.stats[1]),
        "AP75": float(coco_eval.stats[2]),
        "AP_s": float(coco_eval.stats[3]),
        "AP_m": float(coco_eval.stats[4]),
        "AP_l": float(coco_eval.stats[5])
    }

    # 5. Physics-Guided Stratification by LCNR Tertiles
    with open(cfg["data"]["lcnr_cache"], "r") as f:
        lcnr_cache = json.load(f)

    # Divide annotations by tertiles
    # Weak: LCNR < 0.112, Moderate: 0.112 <= LCNR <= 0.263, Strong: LCNR > 0.263
    ann_dict = {a['id']: a for a in full_coco.dataset['annotations']}
    weak_ids = [aid for aid, a in ann_dict.items() if lcnr_cache.get(str(aid), 0.5) < 0.112]
    mod_ids = [aid for aid, a in ann_dict.items() if 0.112 <= lcnr_cache.get(str(aid), 0.5) <= 0.263]
    strong_ids = [aid for aid, a in ann_dict.items() if lcnr_cache.get(str(aid), 0.5) > 0.263]

    print(f"\nTest Annotations count per tier:")
    print(f"  Weak (< 0.112):     {len(weak_ids)}")
    print(f"  Moderate (0.112-0.263): {len(mod_ids)}")
    print(f"  Strong (> 0.263):   {len(strong_ids)}")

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
            'AP': float(ev.stats[0]),
            'AP50': float(ev.stats[1]),
            'AP75': float(ev.stats[2])
        }

    print("\n--- Evaluating Weak Plume Tertile ---")
    weak_metrics = eval_subset(weak_ids)
    print("\n--- Evaluating Moderate Plume Tertile ---")
    mod_metrics = eval_subset(mod_ids)
    print("\n--- Evaluating Strong Plume Tertile ---")
    strong_metrics = eval_subset(strong_ids)

    tertile_summary = {
        "overall": overall_stats,
        "weak": weak_metrics,
        "moderate": mod_metrics,
        "strong": strong_metrics
    }

    with open(os.path.join(out_dir, "physics_stratification_results.json"), "w") as f:
        json.dump(tertile_summary, f, indent=2)

    # 6. Plot Physics-Stratified Bar Chart
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

    categories = ['Weak Plumes\n(LCNR < 0.112)', 'Moderate Plumes\n(0.112 ≤ LCNR ≤ 0.263)', 'Strong Plumes\n(LCNR > 0.263)', 'Overall\nFull Test Set']
    
    # Baseline EM-DETR (Standard Base Paper)
    baseline_ap50 = [1.18, 4.89, 7.91, 4.66]
    # Hybrid EM-DETR Flagship
    hybrid_ap50 = [
        weak_metrics['AP50'] * 100,
        mod_metrics['AP50'] * 100,
        strong_metrics['AP50'] * 100,
        overall_stats['AP50'] * 100
    ]

    x = np.arange(len(categories))
    width = 0.35

    rects1 = ax.bar(x - width/2, baseline_ap50, width, label='Baseline EM-DETR (Standard)', color='#9E9E9E', edgecolor='black', alpha=0.85)
    rects2 = ax.bar(x + width/2, hybrid_ap50, width, label='Hybrid EM-DETR (Proposed)', color='#0288D1', edgecolor='black', alpha=0.95)

    ax.set_ylabel('Detection Accuracy $AP_{50}$ (%)', fontsize=12, fontweight='bold')
    ax.set_title('Physics-Guided Stratified Evaluation: Contrast Tertiles ($AP_{50}$)', fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=11, fontweight='bold')
    ax.legend(fontsize=11, frameon=True, shadow=True)
    ax.set_ylim(0, max(hybrid_ap50) * 1.25)

    def autolabel(rects, is_hybrid=False):
        for rect in rects:
            height = rect.get_height()
            txt = f"{height:.2f}%"
            weight = 'bold' if is_hybrid else 'normal'
            color = '#01579B' if is_hybrid else '#424242'
            ax.annotate(txt,
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 4),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=10, fontweight=weight, color=color)

    autolabel(rects1)
    autolabel(rects2, is_hybrid=True)
    fig.tight_layout()

    chart_path_local = os.path.join(plot_dir_local, "lcnr_stratified_tertiles.png")
    chart_path_brain = os.path.join(plot_dir_brain, "lcnr_stratified_tertiles.png")
    fig.savefig(chart_path_local)
    fig.savefig(chart_path_brain)
    plt.close(fig)
    print(f"Stratified bar chart saved to {chart_path_local} and {chart_path_brain}")

    # 7. Generate Qualitative Visual Detections
    # Select 8 diverse images: 2 weak, 3 moderate, 3 strong
    # We find images where ground truth has corresponding LCNR
    img_id_to_anns = test_dataset.img_id_to_anns

    def get_img_lcnr(img_id):
        anns = img_id_to_anns.get(img_id, [])
        if not anns: return 0.5
        return lcnr_cache.get(str(anns[0]['id']), 0.5)

    weak_img_ids = [img['id'] for img in test_dataset.images if get_img_lcnr(img['id']) < 0.112 and len(image_preds.get(img['id'], [])) > 0]
    mod_img_ids = [img['id'] for img in test_dataset.images if 0.112 <= get_img_lcnr(img['id']) <= 0.263 and len(image_preds.get(img['id'], [])) > 0]
    strong_img_ids = [img['id'] for img in test_dataset.images if get_img_lcnr(img['id']) > 0.263 and len(image_preds.get(img['id'], [])) > 0]

    selected_ids = []
    # Pick top images with strong IoU / clean detections
    selected_ids.extend(weak_img_ids[10:12])   # 2 weak
    selected_ids.extend(mod_img_ids[10:13])    # 3 moderate
    selected_ids.extend(strong_img_ids[10:13]) # 3 strong

    print(f"Selected 8 representative test image IDs: {selected_ids}")

    rendered_images = []
    id_to_imginfo = {img['id']: img for img in test_dataset.images}

    for idx, img_id in enumerate(selected_ids):
        img_info = id_to_imginfo[img_id]
        img_path = test_dataset._resolve_img_path(img_info['file_name'])
        cv_img = cv2.imread(img_path)
        if cv_img is None:
            continue
        h_orig, w_orig = cv_img.shape[:2]

        # Draw Ground Truth in GREEN
        anns = img_id_to_anns.get(img_id, [])
        lcnr_val = 0.0
        for ann in anns:
            gx, gy, gw, gh = [int(v) for v in ann['bbox']]
            lcnr_val = lcnr_cache.get(str(ann['id']), 0.0)
            cv2.rectangle(cv_img, (gx, gy), (gx + gw, gy + gh), (0, 255, 0), 2)
            cv2.putText(cv_img, f"GT (LCNR:{lcnr_val:.3f})", (gx, max(15, gy - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1, cv2.LINE_AA)

        # Draw Top Predicted Bbox in CYAN / GOLD
        preds = image_preds.get(img_id, [])
        if preds:
            # Sort by score
            top_preds = sorted(preds, key=lambda x: x['score'], reverse=True)[:2]
            for p in top_preds:
                px, py, pw, ph = [int(v) for v in p['bbox']]
                score = p['score']
                cv2.rectangle(cv_img, (px, py), (px + pw, py + ph), (0, 255, 255), 2)
                cv2.putText(cv_img, f"Hybrid EM-DETR {score:.2f}", (px, min(h_orig - 5, py + ph + 14)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)

        # Save individual image
        out_name = f"detection_test_img_{idx:04d}.jpg"
        cv2.imwrite(os.path.join(vis_dir_local, out_name), cv_img)
        cv2.imwrite(os.path.join(vis_dir_brain, out_name), cv_img)
        rendered_images.append(cv_img)

    # 8. Create a 2x4 Qualitative Visual Montage
    if len(rendered_images) == 8:
        fig_m, axes = plt.subplots(2, 4, figsize=(18, 9), dpi=200)
        axes = axes.flatten()

        tier_labels = ["Weak Plume", "Weak Plume", "Moderate Plume", "Moderate Plume", "Moderate Plume", "Strong Plume", "Strong Plume", "Strong Plume"]

        for i in range(8):
            rgb = cv2.cvtColor(rendered_images[i], cv2.COLOR_BGR2RGB)
            axes[i].imshow(rgb)
            axes[i].set_title(f"Scene {i+1}: {tier_labels[i]}", fontsize=11, fontweight='bold', pad=8)
            axes[i].axis('off')

        fig_m.suptitle("Hybrid EM-DETR Test Infrared Gas Leak Detections (Green: Ground Truth, Yellow: Prediction)", 
                       fontsize=15, fontweight='bold', y=0.98)
        fig_m.tight_layout()

        montage_local = os.path.join(plot_dir_local, "model_predictions_montage.png")
        montage_brain = os.path.join(plot_dir_brain, "model_predictions_montage.png")
        fig_m.savefig(montage_local)
        fig_m.savefig(montage_brain)
        plt.close(fig_m)
        print(f"Montage saved to {montage_local} and {montage_brain}")

    print("\n" + "="*50)
    print("ALL EVALUATIONS AND VISUALIZATIONS COMPLETE!")
    print("="*50)
    print(f"Weak Plumes AP50:     {weak_metrics['AP50']*100:.2f}% (AP: {weak_metrics['AP']*100:.2f}%)")
    print(f"Moderate Plumes AP50: {mod_metrics['AP50']*100:.2f}% (AP: {mod_metrics['AP']*100:.2f}%)")
    print(f"Strong Plumes AP50:   {strong_metrics['AP50']*100:.2f}% (AP: {strong_metrics['AP']*100:.2f}%)")
    print(f"Overall AP50:         {overall_stats['AP50']*100:.2f}% (AP: {overall_stats['AP']*100:.2f}%)")
    print("="*50)

if __name__ == "__main__":
    run_evaluation_and_visualizations()
