"""
Train Baseline EM-DETR on IIG Dataset.
Reference: [9] Wang et al., "EM-DETR: Efficient multiscale DETR for gas leak detection using infrared imaging", IEEE Sensors J., 2025.
Base paper architecture without the proposed SCASM and LCNR-guided seeding contributions.

Run:
  cd d:/IIGDataset(old)/comparative_models
  python scripts/train_baseline_em_detr.py
"""

import os
import sys
import json
import time
import yaml
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "HybridEMDETR"))

from data.dataset import IIGDataset, collate_fn
from models.hybrid_em_detr import HybridEMDETR
from models.matcher import HungarianMatcher
from models.criterion import SetCriterion
from utils.coco_evaluator import UnifiedCOCOEvaluator, save_model_results, count_parameters, measure_latency

MODEL_NAME = "Baseline_EM_DETR"


def get_baseline_config(base_cfg):
    """Derive baseline EM-DETR configuration (all ablation enhancements disabled)."""
    cfg = {
        "dataset": {"num_classes": 1},
        "data": {
            "coco_root": base_cfg["data"]["coco_root"],
            "train_ann": base_cfg["data"]["train_ann"],
            "test_ann": base_cfg["data"]["test_ann"],
            "lcnr_cache": os.path.join(os.path.dirname(__file__), "..", "..", "HybridEMDETR", "data", "lcnr_cache.json"),
            "img_size": base_cfg["input"]["img_size"],
            "tau": 0.3,
            "lcnr_grid_size": 5
        },
        "model": {
            "hidden_dim": 256,
            "num_queries": 100,
            "num_seeded_queries": 0,    # 0 seeded queries -> purely learnable queries
            "num_decoder_layers": 4,
            "num_heads": 8,
            "ffn_dim": 1024,
            "dropout": 0.1,
            "pretrained_backbone": True,
            "freeze_backbone_layers": 2,
            "hex_dwsp_rank": 128,
            "alpha": 1.0,
            "rho_min": 0.5,
            "rho_max": 0.9
        },
        "ablation": {
            # ALL PROPOSED NOVEL EXTENSIONS TURNED OFF -> BASELINE EM-DETR
            "use_hex_dwsp": False,
            "use_lcnr_head": False,
            "use_feature_boosting": False,
            "use_adaptive_suppression": False,
            "use_query_seeding": False,
            "use_preaux_loss": False
        },
        "loss": {
            "cost_class": 1.0,
            "cost_bbox": 5.0,
            "cost_giou": 2.0,
            "loss_cls": 1.0,
            "loss_bbox": 5.0,
            "loss_giou": 2.0,
            "loss_preaux": 0.0,
            "lambda_lcnr": 0.0,
            "eos_coef": 0.1
        },
        "train": base_cfg["train"]
    }
    return cfg


def main():
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "base_config.yaml")
    with open(config_path, "r") as f:
        base_cfg = yaml.safe_load(f)

    cfg = get_baseline_config(base_cfg)
    device = torch.device(base_cfg["experiment"]["device"] if torch.cuda.is_available() else "cpu")
    print(f"[{MODEL_NAME}] Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    img_size = cfg["data"]["img_size"]
    epochs = cfg["train"]["epochs"]
    batch_size = cfg["train"]["batch_size"]

    train_dataset = IIGDataset(
        coco_root=cfg["data"]["coco_root"],
        ann_file=cfg["data"]["train_ann"],
        lcnr_cache_file=cfg["data"]["lcnr_cache"],
        img_size=img_size,
        tau=cfg["data"]["tau"],
        grid_size=cfg["data"]["lcnr_grid_size"],
        is_train=True
    )
    test_dataset = IIGDataset(
        coco_root=cfg["data"]["coco_root"],
        ann_file=cfg["data"]["test_ann"],
        lcnr_cache_file=cfg["data"]["lcnr_cache"],
        img_size=img_size,
        tau=cfg["data"]["tau"],
        grid_size=cfg["data"]["lcnr_grid_size"],
        is_train=False
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=cfg["train"]["num_workers"], collate_fn=collate_fn, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=cfg["train"]["num_workers"], collate_fn=collate_fn, pin_memory=True
    )

    print(f"Loaded {len(train_dataset)} train / {len(test_dataset)} test images")

    # Build Baseline EM-DETR model
    model = HybridEMDETR(cfg).to(device)
    params_M = count_parameters(model)
    print(f"Model params: {params_M:.2f}M")

    matcher = HungarianMatcher(
        cost_class=cfg["loss"]["cost_class"],
        cost_bbox=cfg["loss"]["cost_bbox"],
        cost_giou=cfg["loss"]["cost_giou"]
    )
    criterion = SetCriterion(
        matcher=matcher,
        num_classes=cfg["dataset"]["num_classes"],
        loss_cls=cfg["loss"]["loss_cls"],
        loss_bbox=cfg["loss"]["loss_bbox"],
        loss_giou=cfg["loss"]["loss_giou"],
        loss_preaux=cfg["loss"]["loss_preaux"],
        lambda_lcnr=cfg["loss"]["lambda_lcnr"],
        eos_coef=cfg["loss"]["eos_coef"]
    ).to(device)

    optimizer = torch.optim.AdamW([
        {"params": model.backbone_parameters(), "lr": cfg["train"]["lr_backbone"]},
        {"params": model.other_parameters(), "lr": cfg["train"]["lr"]}
    ], weight_decay=cfg["train"]["weight_decay"])

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-7)
    scaler = torch.amp.GradScaler("cuda")

    ckpt_dir = os.path.join(base_cfg["output"]["checkpoint_dir"], MODEL_NAME)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(base_cfg["output"]["results_dir"], exist_ok=True)

    best_ap50 = 0.0
    history = []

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
        criterion.train()
        running_loss = 0.0
        start_time = time.time()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d}/{epochs}")
        for images, targets in pbar:
            images = images.to(device)
            targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in targets]

            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss_dict = criterion(outputs, targets)
                total_loss = loss_dict["total_loss"]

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

        if epoch % cfg["train"]["eval_interval"] == 0 or epoch == epochs:
            print(f"Evaluating Baseline EM-DETR on {len(test_dataset)} test images...")
            model.eval()
            evaluator = UnifiedCOCOEvaluator(cfg["data"]["test_ann"])

            with torch.no_grad():
                for images, targets in tqdm(test_loader, desc="Evaluating"):
                    images = images.to(device)
                    with torch.amp.autocast("cuda"):
                        outputs = model(images)
                    evaluator.add_detr_predictions(
                        outputs["pred_logits"], outputs["pred_boxes"], targets, img_size=img_size
                    )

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

        history.append(epoch_stats)
        torch.save({
            "epoch": epoch, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_ap50": best_ap50, "history": history
        }, last_ckpt)

        with open(os.path.join(base_cfg["output"]["results_dir"], f"{MODEL_NAME}_history.json"), "w") as f:
            json.dump(history, f, indent=2)

    model.eval()
    dummy = torch.randn(1, 3, img_size, img_size).to(device)
    latency = measure_latency(model, dummy, device)

    best_ckpt = torch.load(os.path.join(ckpt_dir, "checkpoint_best.pth"), map_location="cpu")
    save_model_results(
        MODEL_NAME, best_ckpt["metrics"], params_M, gflops=None,
        latency_ms=latency, output_dir=base_cfg["output"]["results_dir"]
    )
    print(f"\nDONE: {MODEL_NAME} | Best AP50: {best_ap50:.4f}")


if __name__ == "__main__":
    main()
