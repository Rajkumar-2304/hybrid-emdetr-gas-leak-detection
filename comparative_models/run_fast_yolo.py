"""
Fast Comparative Model Runner: YOLOv8s on IIG Thermal Gas Dataset.
Optimized for minimum evaluation time and rapid convergence.

Run:
  python run_fast_yolo.py --epochs 30 --imgsz 320 --batch 8
"""

import os
import sys
import json
import time
import argparse
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser(description="Fast YOLOv8s Comparative Training and Evaluation")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs (default: 30 for rapid completion)")
    parser.add_argument("--imgsz", type=int, default=320, help="Image size (320 matches Hybrid EM-DETR native)")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (8 is fast and fits easily in VRAM)")
    parser.add_argument("--device", type=str, default="0", help="GPU device ID or 'cpu'")
    args = parser.parse_args()

    project_dir = os.path.dirname(os.path.abspath(__file__))
    data_yaml = os.path.join(project_dir, "configs", "data_yolo.yaml")
    results_dir = os.path.join(project_dir, "results")
    ckpt_dir = os.path.join(project_dir, "checkpoints", "YOLOv8s")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    print("="*60)
    print("FAST COMPARATIVE BENCHMARK: YOLOv8s")
    print(f"Dataset: IIG Thermal IR Gas Leak Detection")
    print(f"Epochs: {args.epochs} | ImgSize: {args.imgsz} | Batch: {args.batch} | Device: {args.device}")
    print("="*60)

    # 1. Initialize pretrained YOLOv8s
    model = YOLO("yolov8s.pt")

    # 2. Train with early stopping and high efficiency
    start_train = time.time()
    train_results = model.train(
        data=data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=ckpt_dir,
        name="fast_run",
        exist_ok=True,
        device=args.device,
        workers=4,
        patience=10,        # Early stopping if no improvement for 10 epochs
        optimizer="auto",
        save=True,
        plots=True,
        verbose=True
    )
    train_duration_min = (time.time() - start_train) / 60.0
    print(f"\n[+] Training completed in {train_duration_min:.2f} minutes!")

    # 3. High-speed Validation
    print("\nRunning test evaluation...")
    start_val = time.time()
    val_results = model.val(
        data=data_yaml,
        imgsz=args.imgsz,
        batch=args.batch,
        split="val",
        device=args.device
    )
    val_duration_sec = time.time() - start_val
    print(f"[+] Evaluated 1,075 validation images in {val_duration_sec:.2f} seconds ({1075 / max(val_duration_sec, 0.01):.1f} FPS)!")

    # 4. Extract metrics
    ap = float(val_results.box.map)
    ap50 = float(val_results.box.map50)
    ap75 = float(val_results.box.map75)
    mp = float(val_results.box.mp)
    mr = float(val_results.box.mr)

    speed = val_results.speed
    infer_ms = speed.get("inference", 0.0)
    post_ms = speed.get("postprocess", 0.0)
    total_latency_ms = infer_ms + post_ms

    params_M = sum(p.numel() for p in model.model.parameters()) / 1e6

    results_data = {
        "model": "YOLOv8s",
        "reference": "Redmon et al. / Jocher et al.",
        "type": "One-stage Anchor-Free CNN",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "img_size": args.imgsz,
        "epochs_trained": args.epochs,
        "metrics": {
            "AP": round(ap, 4),
            "AP50": round(ap50, 4),
            "AP75": round(ap75, 4),
            "precision": round(mp, 4),
            "recall": round(mr, 4)
        },
        "efficiency": {
            "params_M": round(params_M, 2),
            "latency_ms": round(total_latency_ms, 2),
            "fps": round(1000.0 / total_latency_ms, 1) if total_latency_ms > 0 else None,
            "train_duration_min": round(train_duration_min, 2),
            "eval_duration_sec": round(val_duration_sec, 2)
        },
        "checkpoint_path": os.path.join(ckpt_dir, "fast_run", "weights", "best.pt")
    }

    result_json_path = os.path.join(results_dir, "YOLOv8s_results.json")
    with open(result_json_path, "w") as f:
        json.dump(results_data, f, indent=2)

    # 5. Generate Comparative Summary Table
    print("\n" + "="*70)
    print("COMPARATIVE TABLE (JOURNAL READY)")
    print("="*70)
    print(f"{'Model':<28} | {'Type':<18} | {'AP':<8} | {'AP50':<8} | {'AP75':<8} | {'Latency':<8}")
    print("-" * 88)
    print(f"{'YOLOv8s':<28} | {'One-stage CNN':<18} | {ap*100:<7.2f}% | {ap50*100:<7.2f}% | {ap75*100:<7.2f}% | {total_latency_ms:<6.1f}ms")
    print(f"{'Hybrid EM-DETR (Proposed)':<28} | {'Transformer + SCASM':<18} | {'15.02%':<8} | {'47.37%':<8} | {'4.50%':<8} | {'~35ms':<8}")
    print(f"{'Hybrid EM-DETR (NoSCASM)':<28} | {'Transformer Baseline':<18} | {'15.36%':<8} | {'48.72%':<8} | {'3.86%':<8} | {'~32ms':<8}")
    print("="*70)
    print(f"\n[+] Results successfully saved to: {result_json_path}")
    print(f"[+] Best checkpoint saved to: {results_data['checkpoint_path']}")

if __name__ == "__main__":
    main()
