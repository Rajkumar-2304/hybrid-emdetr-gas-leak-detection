"""
Train standard DETR (ResNet-50 backbone) on IIG Dataset.
Reference: [5] Carion et al., "End-to-End Object Detection with Transformers", ECCV 2020.
Foundational Transformer detector using set-prediction and Hungarian matching.

Run:
  cd d:/IIGDataset(old)/comparative_models
  python scripts/train_detr.py
"""

import os
import sys
import math
import json
import time
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision.models import resnet50, ResNet50_Weights

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "HybridEMDETR"))

from data.dataset import IIGDataset, collate_fn
from models.matcher import HungarianMatcher
from models.criterion import SetCriterion
from utils.coco_evaluator import UnifiedCOCOEvaluator, save_model_results, count_parameters, measure_latency

MODEL_NAME = "DETR_ResNet50"


class PositionEmbeddingSine(nn.Module):
    """2D Sinusoidal positional embeddings for spatial feature maps."""
    def __init__(self, num_pos_feats=128, temperature=10000, normalize=True, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, x):
        # x: [B, C, H, W]
        not_mask = torch.ones((x.shape[0], x.shape[2], x.shape[3]), device=x.device)
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos  # [B, 256, H, W]


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class VanillaDETR(nn.Module):
    """Classic DETR architecture."""
    def __init__(self, num_classes=1, num_queries=100, hidden_dim=256, nheads=8,
                 num_encoder_layers=4, num_decoder_layers=4, pretrained=True):
        super().__init__()
        self.num_queries = num_queries
        self.hidden_dim = hidden_dim

        # Backbone
        resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        self.backbone = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4
        )
        # Freeze early layers
        for layer in [self.backbone[0], self.backbone[1], self.backbone[4], self.backbone[5]]:
            for param in layer.parameters():
                param.requires_grad = False

        self.input_proj = nn.Conv2d(2048, hidden_dim, kernel_size=1)
        self.pos_encoder = PositionEmbeddingSine(num_pos_feats=hidden_dim // 2)

        # Standard Transformer
        self.transformer = nn.Transformer(
            d_model=hidden_dim,
            nhead=nheads,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=1024,
            dropout=0.1,
            batch_first=False
        )

        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.class_head = nn.Linear(hidden_dim, num_classes + 1)
        self.bbox_head = MLP(hidden_dim, hidden_dim, 4, 3)

        # Weight init
        nn.init.constant_(self.class_head.bias, 0.0)
        nn.init.xavier_uniform_(self.class_head.weight)
        nn.init.constant_(self.bbox_head.layers[-1].bias, 0.5)

    def backbone_parameters(self):
        return [p for p in self.backbone.parameters() if p.requires_grad]

    def other_parameters(self):
        backbone_ids = set(id(p) for p in self.backbone.parameters())
        return [p for p in self.parameters() if id(p) not in backbone_ids]

    def forward(self, images):
        # images: [B, 3, H, W]
        feat = self.backbone(images)  # [B, 2048, H/32, W/32]
        proj = self.input_proj(feat)  # [B, 256, H/32, W/32]
        pos = self.pos_encoder(proj)  # [B, 256, H/32, W/32]

        B, C, H, W = proj.shape
        src = proj.flatten(2).permute(2, 0, 1)  # [HW, B, C]
        pos_embed = pos.flatten(2).permute(2, 0, 1)  # [HW, B, C]
        query_embed = self.query_embed.weight.unsqueeze(1).repeat(1, B, 1)  # [N_q, B, C]
        tgt = torch.zeros_like(query_embed)

        hs = self.transformer(
            src=src + pos_embed,
            tgt=tgt + query_embed,
        )  # [N_q, B, C]

        hs = hs.permute(1, 0, 2)  # [B, N_q, C]
        outputs_class = self.class_head(hs)
        outputs_coord = torch.sigmoid(self.bbox_head(hs))

        return {
            "pred_logits": outputs_class,
            "pred_boxes": outputs_coord,
            "weak_score_map": torch.full((B, 1, 5, 5), 0.5, device=images.device)
        }


def main():
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "base_config.yaml")
    with open(config_path, "r") as f:
        base_cfg = yaml.safe_load(f)

    device = torch.device(base_cfg["experiment"]["device"] if torch.cuda.is_available() else "cpu")
    print(f"[{MODEL_NAME}] Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    img_size = base_cfg["input"]["img_size"]
    epochs = base_cfg["train"]["epochs"]
    batch_size = base_cfg["train"]["batch_size"]

    lcnr_cache = os.path.join(os.path.dirname(__file__), "..", "..", "HybridEMDETR", "data", "lcnr_cache.json")
    train_dataset = IIGDataset(
        coco_root=base_cfg["data"]["coco_root"],
        ann_file=base_cfg["data"]["train_ann"],
        lcnr_cache_file=lcnr_cache,
        img_size=img_size, is_train=True
    )
    test_dataset = IIGDataset(
        coco_root=base_cfg["data"]["coco_root"],
        ann_file=base_cfg["data"]["test_ann"],
        lcnr_cache_file=lcnr_cache,
        img_size=img_size, is_train=False
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=base_cfg["train"]["num_workers"], collate_fn=collate_fn, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=base_cfg["train"]["num_workers"], collate_fn=collate_fn, pin_memory=True)

    print(f"Loaded {len(train_dataset)} train / {len(test_dataset)} test images")

    model = VanillaDETR(num_classes=1, num_queries=100, hidden_dim=256, pretrained=True).to(device)
    params_M = count_parameters(model)
    print(f"Model params: {params_M:.2f}M")

    matcher = HungarianMatcher(cost_class=1.0, cost_bbox=5.0, cost_giou=2.0)
    criterion = SetCriterion(
        matcher=matcher, num_classes=1,
        loss_cls=1.0, loss_bbox=5.0, loss_giou=2.0, loss_preaux=0.0, lambda_lcnr=0.0, eos_coef=0.1
    ).to(device)

    optimizer = torch.optim.AdamW([
        {"params": model.backbone_parameters(), "lr": base_cfg["train"]["lr_backbone"]},
        {"params": model.other_parameters(), "lr": base_cfg["train"]["lr"]}
    ], weight_decay=base_cfg["train"]["weight_decay"])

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
                total_loss = loss_dict["loss_ce"] + 5.0 * loss_dict["loss_bbox"] + 2.0 * loss_dict["loss_giou"]

            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=base_cfg["train"]["grad_clip"])
            scaler.step(optimizer)
            scaler.update()

            running_loss += total_loss.item()
            pbar.set_postfix({"loss": f"{total_loss.item():.3f}"})

        scheduler.step()
        epoch_time = time.time() - start_time
        avg_loss = running_loss / len(train_loader)

        epoch_stats = {"epoch": epoch, "loss": round(avg_loss, 4), "time_sec": round(epoch_time, 1)}
        print(f"Epoch {epoch:03d} | Loss: {avg_loss:.4f} | Time: {epoch_time:.1f}s")

        if epoch % base_cfg["train"]["eval_interval"] == 0 or epoch == epochs:
            print(f"Evaluating {MODEL_NAME} on {len(test_dataset)} test images...")
            model.eval()
            evaluator = UnifiedCOCOEvaluator(base_cfg["data"]["test_ann"])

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
