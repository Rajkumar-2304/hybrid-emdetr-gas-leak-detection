import os
import sys
import json
import time
import yaml
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import IIGDataset, collate_fn
from models.hybrid_em_detr import HybridEMDETR
from models.matcher import HungarianMatcher
from models.criterion import SetCriterion
from utils.metrics import COCOEvaluator


def main():
    config_path = os.path.join(os.path.dirname(__file__), "configs", "config.yaml")
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # 1. Datasets & Loaders
    print("Initializing IIG Dataset...")
    train_dataset = IIGDataset(
        coco_root=cfg["data"]["coco_root"],
        ann_file=cfg["data"]["train_ann"],
        lcnr_cache_file=cfg["data"]["lcnr_cache"],
        img_size=cfg["data"]["img_size"],
        tau=cfg["data"]["tau"],
        grid_size=cfg["data"]["lcnr_grid_size"],
        is_train=True
    )

    test_dataset = IIGDataset(
        coco_root=cfg["data"]["coco_root"],
        ann_file=cfg["data"]["test_ann"],
        lcnr_cache_file=cfg["data"]["lcnr_cache"],
        img_size=cfg["data"]["img_size"],
        tau=cfg["data"]["tau"],
        grid_size=cfg["data"]["lcnr_grid_size"],
        is_train=False
    )

    batch_size = cfg["train"]["batch_size"]
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=cfg["train"]["num_workers"],
        collate_fn=collate_fn,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=cfg["train"]["num_workers"],
        collate_fn=collate_fn,
        pin_memory=True
    )

    print(f"Loaded {len(train_dataset)} training images and {len(test_dataset)} test images.")

    # 2. Model Initialization (From exact 2050rtx architecture)
    print("Building Hybrid EM-DETR Flagship Model...")
    model = HybridEMDETR(cfg).to(device)

    # 3. Matcher & Criterion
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

    # 4. Optimizer & Learning Rate Schedule
    optimizer = torch.optim.AdamW([
        {"params": model.backbone_parameters(), "lr": cfg["train"]["lr_backbone"]},
        {"params": model.other_parameters(), "lr": cfg["train"]["lr"]}
    ], weight_decay=cfg["train"]["weight_decay"])

    epochs = cfg["train"]["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-7)
    scaler = torch.amp.GradScaler("cuda")

    os.makedirs(cfg["train"]["checkpoint_dir"], exist_ok=True)
    os.makedirs(cfg["train"]["output_dir"], exist_ok=True)

    start_epoch = 1
    best_ap50 = 0.0
    history = []

    # Check for existing history
    history_file = os.path.join(cfg["train"]["output_dir"], "training_history.json")
    if os.path.exists(history_file):
        try:
            with open(history_file, "r") as f:
                history = json.load(f)
        except Exception:
            history = []

    # Check for resume checkpoint
    last_ckpt_path = os.path.join(cfg["train"]["checkpoint_dir"], "checkpoint_last.pth")
    best_ckpt_path = os.path.join(cfg["train"]["checkpoint_dir"], "checkpoint_best.pth")

    ckpt_to_resume = None
    if os.path.exists(last_ckpt_path):
        ckpt_to_resume = last_ckpt_path
    elif os.path.exists(best_ckpt_path):
        ckpt_to_resume = best_ckpt_path

    if ckpt_to_resume is not None:
        print(f"Resuming training from checkpoint: {ckpt_to_resume}")
        checkpoint = torch.load(ckpt_to_resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint.get("epoch", 0) + 1

        if os.path.exists(best_ckpt_path):
            best_ckpt = torch.load(best_ckpt_path, map_location="cpu")
            best_ap50 = best_ckpt.get("metrics", {}).get("AP50", 0.0)

        # Fast-forward learning rate scheduler to current epoch
        for _ in range(1, start_epoch):
            scheduler.step()

        print(f"Successfully resumed at Epoch {start_epoch:03d}/{epochs} (Current Best AP50: {best_ap50:.4f})")
    else:
        print(f"Starting fresh training for {epochs} epochs on {torch.cuda.get_device_name(0)}...")

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        criterion.train()
        start_time = time.time()

        running_loss = 0.0
        running_ce = 0.0
        running_box = 0.0
        running_giou = 0.0
        running_lcnr = 0.0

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
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
            scaler.step(optimizer)
            scaler.update()

            running_loss += total_loss.item()
            running_ce += loss_dict["loss_ce"].item()
            running_box += loss_dict["loss_bbox"].item()
            running_giou += loss_dict["loss_giou"].item()
            running_lcnr += loss_dict["loss_lcnr"].item()

            pbar.set_postfix({
                "loss": f"{total_loss.item():.3f}",
                "ce": f"{loss_dict['loss_ce'].item():.3f}",
                "lcnr": f"{loss_dict['loss_lcnr'].item():.4f}"
            })

        scheduler.step()
        epoch_time = time.time() - start_time
        num_batches = len(train_loader)

        epoch_stats = {
            "epoch": epoch,
            "time_sec": round(epoch_time, 1),
            "lr": optimizer.param_groups[1]["lr"],
            "total_loss": round(running_loss / num_batches, 4),
            "loss_ce": round(running_ce / num_batches, 4),
            "loss_bbox": round(running_box / num_batches, 4),
            "loss_giou": round(running_giou / num_batches, 4),
            "loss_lcnr": round(running_lcnr / num_batches, 5)
        }

        print(f"Epoch {epoch:03d} Completed in {epoch_time:.1f}s | Loss: {epoch_stats['total_loss']:.4f} (CE: {epoch_stats['loss_ce']:.4f}, LCNR: {epoch_stats['loss_lcnr']:.5f})")

        # Validation evaluation
        if epoch % cfg["train"]["eval_interval"] == 0 or epoch == epochs:
            print(f"Running evaluation on {len(test_dataset)} test images...")
            model.eval()
            evaluator = COCOEvaluator(cfg["data"]["test_ann"])

            with torch.no_grad():
                for images, targets in tqdm(test_loader, desc="Evaluating"):
                    images = images.to(device)
                    with torch.amp.autocast("cuda"):
                        outputs = model(images)
                    evaluator.update(outputs, targets, img_size=cfg["data"]["img_size"])

            metrics = evaluator.evaluate()
            print(f"--> [Epoch {epoch:03d} Eval] AP: {metrics['AP']:.4f} | AP50: {metrics['AP50']:.4f} | AP75: {metrics['AP75']:.4f}")
            epoch_stats.update(metrics)

            if metrics["AP50"] > best_ap50:
                best_ap50 = metrics["AP50"]
                best_path = os.path.join(cfg["train"]["checkpoint_dir"], "checkpoint_best.pth")
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "metrics": metrics,
                    "config": cfg
                }, best_path)
                print(f"[+] NEW BEST MODEL SAVED! (AP50: {best_ap50:.4f}) -> {best_path}")

        # Always save last checkpoint
        last_path = os.path.join(cfg["train"]["checkpoint_dir"], "checkpoint_last.pth")
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "stats": epoch_stats,
            "config": cfg
        }, last_path)

        history.append(epoch_stats)
        with open(os.path.join(cfg["train"]["output_dir"], "training_history.json"), "w") as f:
            json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
