import os
import argparse
import yaml
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import IIGDataset, collate_fn
from models.hybrid_em_detr import HybridEMDETR
from utils.metrics import COCOEvaluator


def evaluate(checkpoint_path: str, config_path: str = None):
    if config_path is None:
        config_path = os.path.join(os.path.dirname(__file__), "configs", "config.yaml")

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Disable pretrained download on evaluation
    cfg["model"]["pretrained_backbone"] = False
    model = HybridEMDETR(cfg).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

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
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=cfg["train"]["num_workers"],
        collate_fn=collate_fn,
        pin_memory=True
    )

    evaluator = COCOEvaluator(cfg["data"]["test_ann"])

    with torch.no_grad():
        for images, targets in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            with torch.amp.autocast("cuda"):
                outputs = model(images)
            evaluator.update(outputs, targets, img_size=cfg["data"]["img_size"])

    metrics = evaluator.evaluate()
    print("\n" + "="*40)
    print("HYBRID EM-DETR EVALUATION RESULTS")
    print("="*40)
    for k, v in metrics.items():
        print(f"  {k:8s}: {v * 100:.2f}%" if "AP" in k else f"  {k}: {v}")
    print("="*40)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="d:/IIGDataset/HybridEMDETR/checkpoints/checkpoint_best.pth")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.config)
