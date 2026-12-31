"""
Train Faster R-CNN (ResNet-50 + FPN) on IIG Dataset.
Reference: [1] Ren et al., "Faster R-CNN", IEEE TPAMI 2017
Two-stage detector — region proposal + classification.

Run:
  cd d:/IIGDataset(old)/comparative_models
  python scripts/train_faster_rcnn.py
"""

import os
import sys
import json
import time
import yaml
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from datasets.iig_dataset import IIGDatasetTV, collate_fn_tv
from utils.coco_evaluator import UnifiedCOCOEvaluator, save_model_results, count_parameters, measure_latency

MODEL_NAME = "Faster_RCNN_ResNet50_FPN"


def build_model(num_classes=2):
    """Build Faster R-CNN with ResNet-50-FPN backbone, 2 classes (bg + smoke)."""
    model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
    # Replace the classification head
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def main():
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "base_config.yaml")
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device(cfg["experiment"]["device"] if torch.cuda.is_available() else "cpu")
    print(f"[{MODEL_NAME}] Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    img_size = cfg["input"]["img_size"]
    epochs = cfg["train"]["epochs"]
    batch_size = cfg["train"]["batch_size"]

    # Datasets
    train_dataset = IIGDatasetTV(
        coco_root=cfg["data"]["coco_root"],
        ann_file=cfg["data"]["train_ann"],
        img_size=img_size, is_train=True
    )
    test_dataset = IIGDatasetTV(
        coco_root=cfg["data"]["coco_root"],
        ann_file=cfg["data"]["test_ann"],
        img_size=img_size, is_train=False
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=cfg["train"]["num_workers"], collate_fn=collate_fn_tv, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=cfg["train"]["num_workers"], collate_fn=collate_fn_tv, pin_memory=True)

    print(f"Loaded {len(train_dataset)} train / {len(test_dataset)} test images")

    # Model
    model = build_model(num_classes=2).to(device)
    params_M = count_parameters(model)
    print(f"Model params: {params_M:.2f}M")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"],
                                  weight_decay=cfg["train"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-7)
    scaler = torch.amp.GradScaler("cuda")

    ckpt_dir = os.path.join(cfg["output"]["checkpoint_dir"], MODEL_NAME)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(cfg["output"]["results_dir"], exist_ok=True)

    best_ap50 = 0.0
    history = []

    # Resume checkpoint if exists
    last_ckpt = os.path.join(ckpt_dir, "checkpoint_last.pth")
    start_epoch = 1
    if os.path.exists(last_ckpt):
        print(f"Resuming from {last_ckpt}")
        ckpt = torch.load(last_ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_ap50 = ckpt.get("best_ap50", 0.0)
        history = ckpt.get("history", [])
        for _ in range(1, start_epoch):
            scheduler.step()
        print(f"Resumed at epoch {start_epoch}, best AP50={best_ap50:.4f}")

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running_loss = 0.0
        start_time = time.time()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d}/{epochs}")
        for images, targets in pbar:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in targets]

            optimizer.zero_grad()
            # Faster R-CNN returns losses when targets provided
            with torch.amp.autocast("cuda"):
                loss_dict = model(images, targets)
                total_loss = sum(loss for loss in loss_dict.values())

            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg["train"]["grad_clip"])
            scaler.step(optimizer)
            scaler.update()

            running_loss += total_loss.item()
            pbar.set_postfix({"loss": f"{total_loss.item():.3f}"})

        scheduler.step()
        epoch_time = time.time() - start_time
        avg_loss = running_loss / len(train_loader)

        epoch_stats = {"epoch": epoch, "loss": round(avg_loss, 4), "time_sec": round(epoch_time, 1)}
        print(f"Epoch {epoch:03d} | Loss: {avg_loss:.4f} | Time: {epoch_time:.1f}s")

        # Evaluation
        if epoch % cfg["train"]["eval_interval"] == 0 or epoch == epochs:
            print(f"Evaluating on {len(test_dataset)} test images...")
            model.eval()
            evaluator = UnifiedCOCOEvaluator(cfg["data"]["test_ann"])

            with torch.no_grad():
                for images, targets in tqdm(test_loader, desc="Evaluating"):
                    images = [img.to(device) for img in images]
                    with torch.amp.autocast("cuda"):
                        outputs = model(images)  # inference returns predictions
                    evaluator.add_torchvision_predictions(outputs, targets, img_size=img_size)

            metrics = evaluator.evaluate()
            epoch_stats.update(metrics)
            print(f"  → AP: {metrics['AP']:.4f} | AP50: {metrics['AP50']:.4f} | AP75: {metrics['AP75']:.4f}")

            if metrics["AP50"] > best_ap50:
                best_ap50 = metrics["AP50"]
                torch.save({
                    "epoch": epoch, "model_state_dict": model.state_dict(),
                    "metrics": metrics, "best_ap50": best_ap50
                }, os.path.join(ckpt_dir, "checkpoint_best.pth"))
                print(f"  [+] NEW BEST! AP50={best_ap50:.4f}")

        # Save last checkpoint
        history.append(epoch_stats)
        torch.save({
            "epoch": epoch, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_ap50": best_ap50, "history": history
        }, last_ckpt)

        with open(os.path.join(cfg["output"]["results_dir"], f"{MODEL_NAME}_history.json"), "w") as f:
            json.dump(history, f, indent=2)

    # Final: measure latency and save results
    print("\nMeasuring inference latency...")
    model.eval()
    dummy = [torch.randn(3, img_size, img_size).to(device)]
    latency = measure_latency(model, dummy, device)

    best_ckpt = torch.load(os.path.join(ckpt_dir, "checkpoint_best.pth"), map_location="cpu")
    save_model_results(
        MODEL_NAME, best_ckpt["metrics"], params_M, gflops=None,
        latency_ms=latency, output_dir=cfg["output"]["results_dir"]
    )
    print(f"\n{'='*50}")
    print(f"DONE: {MODEL_NAME}")
    print(f"Best AP50: {best_ap50:.4f}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
