"""
Train YOLOv8 (Small) on IIG Dataset using Ultralytics.
Reference: [2] Redmon et al., YOLO lineage
One-stage anchor-free modern detector.

Run:
  cd d:/IIGDataset(old)/comparative_models
  python scripts/train_yolo.py
"""

import os
import sys
import json
import time
import yaml
from ultralytics import YOLO

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.coco_evaluator import save_model_results

MODEL_NAME = "YOLOv8s"


def main():
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "base_config.yaml")
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    yolo_data_yaml = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs", "data_yolo.yaml"))
    results_dir = os.path.abspath(cfg["output"]["results_dir"])
    ckpt_dir = os.path.abspath(os.path.join(cfg["output"]["checkpoint_dir"], MODEL_NAME))
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    img_size = cfg["input"]["img_size"]
    epochs = cfg["train"]["epochs"]
    batch_size = cfg["train"]["batch_size"]

    print(f"[{MODEL_NAME}] Initializing YOLOv8s...")
    model = YOLO("yolov8s.pt")  # Pretrained weights

    # Train
    print(f"[{MODEL_NAME}] Starting training for {epochs} epochs at {img_size}x{img_size} (batch={batch_size})...")
    train_results = model.train(
        data=yolo_data_yaml,
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        project=ckpt_dir,
        name="run",
        exist_ok=True,
        optimizer="AdamW",
        lr0=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
        workers=cfg["train"]["num_workers"],
        device=0 if cfg["experiment"]["device"] == "cuda" else "cpu",
        save=True,
        save_period=cfg["train"]["eval_interval"],
        plots=True
    )

    # Validation
    print(f"[{MODEL_NAME}] Running final validation on test/val set...")
    val_results = model.val(
        data=yolo_data_yaml,
        imgsz=img_size,
        batch=batch_size,
        split="val",
        device=0 if cfg["experiment"]["device"] == "cuda" else "cpu"
    )

    # Extract metrics
    # val_results.box.map: AP (0.50:0.95), map50: AP50, map75: AP75
    ap = float(val_results.box.map)
    ap50 = float(val_results.box.map50)
    ap75 = float(val_results.box.map75)

    metrics = {
        "AP": round(ap, 4),
        "AP50": round(ap50, 4),
        "AP75": round(ap75, 4),
        "precision": round(float(val_results.box.mp), 4) if hasattr(val_results.box, "mp") else None,
        "recall": round(float(val_results.box.mr), 4) if hasattr(val_results.box, "mr") else None,
    }

    # Speed metrics
    speed = val_results.speed
    latency_ms = speed.get("inference", 0.0) + speed.get("postprocess", 0.0)

    # Model parameters count
    import torch
    params_M = sum(p.numel() for p in model.model.parameters()) / 1e6

    print("\n" + "="*50)
    print(f"{MODEL_NAME} EVALUATION SUMMARY")
    print("="*50)
    print(f"  AP (0.50:0.95) : {metrics['AP'] * 100:.2f}%")
    print(f"  AP50           : {metrics['AP50'] * 100:.2f}%")
    print(f"  AP75           : {metrics['AP75'] * 100:.2f}%")
    print(f"  Params (M)     : {params_M:.2f} M")
    print(f"  Latency        : {latency_ms:.2f} ms")
    print("="*50)

    save_model_results(
        model_name=MODEL_NAME,
        metrics=metrics,
        params_M=params_M,
        gflops=None,
        latency_ms=latency_ms,
        output_dir=results_dir,
        extra={"checkpoint_path": os.path.join(ckpt_dir, "run", "weights", "best.pt")}
    )


if __name__ == "__main__":
    main()
