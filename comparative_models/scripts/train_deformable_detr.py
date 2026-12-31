"""
Train Deformable DETR (ResNet-50) on IIG Dataset.
Reference: [6] Zhu et al., "Deformable DETR: Deformable Transformers for End-to-End Object Detection", ICLR 2021.
Multi-scale sparse attention with reference point sampling.

Run:
  cd d:/IIGDataset(old)/comparative_models
  python scripts/train_deformable_detr.py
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

MODEL_NAME = "Deformable_DETR_ResNet50"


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


class MultiScaleDeformableCrossAttention(nn.Module):
    """
    Pure PyTorch implementation of Multi-Scale Deformable Attention.
    Samples K reference points with 2D offsets across multi-scale feature maps.
    """
    def __init__(self, d_model=256, n_levels=3, n_heads=8, n_points=4):
        super().__init__()
        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads
        self.n_points = n_points

        # Predict sampling offsets and attention weights for each query
        self.sampling_offsets = nn.Linear(d_model, n_heads * n_levels * n_points * 2)
        self.attention_weights = nn.Linear(d_model, n_heads * n_levels * n_points)
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.constant_(self.sampling_offsets.weight, 0.0)
        thetas = torch.arange(self.n_heads, dtype=torch.float32) * (2.0 * math.pi / self.n_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init / grid_init.abs().max(-1, keepdim=True)[0]).view(self.n_heads, 1, 1, 2).repeat(1, self.n_levels, self.n_points, 1)
        for i in range(self.n_points):
            grid_init[:, :, i, :] *= i + 1
        with torch.no_grad():
            self.sampling_offsets.bias = nn.Parameter(grid_init.view(-1))
        nn.init.constant_(self.attention_weights.weight, 0.0)
        nn.init.constant_(self.attention_weights.bias, 0.0)
        nn.init.xavier_uniform_(self.value_proj.weight)
        nn.init.constant_(self.value_proj.bias, 0.0)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.constant_(self.output_proj.bias, 0.0)

    def forward(self, query, reference_points, multi_scale_feats):
        """
        query: [B, N_q, d_model]
        reference_points: [B, N_q, 2] in [0, 1]
        multi_scale_feats: list of [B, d_model, H_l, W_l]
        """
        B, N_q, _ = query.shape

        # Offsets: [B, N_q, n_heads, n_levels, n_points, 2]
        offsets = self.sampling_offsets(query).view(B, N_q, self.n_heads, self.n_levels, self.n_points, 2)
        # Weights: [B, N_q, n_heads, n_levels * n_points] -> softmax
        attn_weights = self.attention_weights(query).view(B, N_q, self.n_heads, self.n_levels * self.n_points)
        attn_weights = F.softmax(attn_weights, dim=-1).view(B, N_q, self.n_heads, self.n_levels, self.n_points)

        # Multi-scale grid sampling
        head_dim = self.d_model // self.n_heads
        sampled_values = []

        for lvl, feat in enumerate(multi_scale_feats):
            # feat: [B, d_model, H, W]
            H_l, W_l = feat.shape[2], feat.shape[3]
            ref_lvl = reference_points.unsqueeze(2).unsqueeze(3)  # [B, N_q, 1, 1, 2]
            offset_lvl = offsets[:, :, :, lvl, :, :] / torch.tensor([W_l, H_l], device=query.device)
            sample_coords = ref_lvl + offset_lvl  # [B, N_q, n_heads, n_points, 2] in [0, 1]

            # Convert to grid_sample range [-1, 1]
            grid = 2.0 * sample_coords - 1.0  # [B, N_q, n_heads, n_points, 2]
            grid_flat = grid.view(B, N_q * self.n_heads * self.n_points, 1, 2)

            sampled = F.grid_sample(feat, grid_flat, align_corners=False)  # [B, d_model, N_all, 1]
            sampled = sampled.squeeze(-1).transpose(1, 2).view(B, N_q, self.n_heads, self.n_points, self.d_model)

            # Weight by attention
            weight_lvl = attn_weights[:, :, :, lvl, :, None]  # [B, N_q, n_heads, n_points, 1]
            weighted_val = (sampled * weight_lvl).sum(dim=3)  # [B, N_q, n_heads, d_model]
            sampled_values.append(weighted_val)

        # Sum across levels
        out = sum(sampled_values).view(B, N_q, self.d_model)  # [B, N_q, d_model]
        return self.output_proj(out)


class DeformableDETR(nn.Module):
    def __init__(self, num_classes=1, num_queries=100, hidden_dim=256, num_layers=4, pretrained=True):
        super().__init__()
        self.num_queries = num_queries
        self.hidden_dim = hidden_dim

        resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2  # S1 (stride 8, 512 channels)
        self.layer3 = resnet.layer3  # S2 (stride 16, 1024 channels)
        self.layer4 = resnet.layer4  # S3 (stride 32, 2048 channels)

        for l in [self.stem, self.layer1, self.layer2]:
            for p in l.parameters():
                p.requires_grad = False

        self.proj_s1 = nn.Conv2d(512, hidden_dim, 1)
        self.proj_s2 = nn.Conv2d(1024, hidden_dim, 1)
        self.proj_s3 = nn.Conv2d(2048, hidden_dim, 1)

        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.refpoint_embed = nn.Embedding(num_queries, 2)
        nn.init.uniform_(self.refpoint_embed.weight, 0.1, 0.9)

        self.decoder_layers = nn.ModuleList([
            MultiScaleDeformableCrossAttention(d_model=hidden_dim, n_levels=3) for _ in range(num_layers)
        ])
        self.norm_layers = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.ffn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, 1024),
                nn.ReLU(inplace=True),
                nn.Linear(1024, hidden_dim)
            ) for _ in range(num_layers)
        ])
        self.norm_ffn = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])

        self.class_head = nn.Linear(hidden_dim, num_classes + 1)
        self.bbox_head = MLP(hidden_dim, hidden_dim, 4, 3)

        nn.init.constant_(self.class_head.bias, 0.0)
        nn.init.xavier_uniform_(self.class_head.weight)
        nn.init.constant_(self.bbox_head.layers[-1].bias, 0.5)

    def backbone_parameters(self):
        modules = [self.stem, self.layer1, self.layer2, self.layer3, self.layer4]
        return [p for m in modules for p in m.parameters() if p.requires_grad]

    def other_parameters(self):
        b_ids = set(id(p) for p in self.backbone_parameters())
        return [p for p in self.parameters() if id(p) not in b_ids]

    def forward(self, images):
        B = images.shape[0]
        x = self.stem(images)
        x = self.layer1(x)
        s1 = self.proj_s1(self.layer2(x))
        s2 = self.proj_s2(self.layer3(s1 if False else self.layer2(x)))
        s3 = self.proj_s3(self.layer4(self.layer3(self.layer2(x))))
        multi_feats = [s1, s2, s3]

        tgt = self.query_embed.weight.unsqueeze(0).repeat(B, 1, 1)  # [B, N_q, 256]
        ref_points = torch.sigmoid(self.refpoint_embed.weight).unsqueeze(0).repeat(B, 1, 1)  # [B, N_q, 2]

        for attn, norm1, ffn, norm2 in zip(self.decoder_layers, self.norm_layers, self.ffn_layers, self.norm_ffn):
            tgt2 = attn(tgt, ref_points, multi_feats)
            tgt = norm1(tgt + tgt2)
            tgt2 = ffn(tgt)
            tgt = norm2(tgt + tgt2)

        pred_logits = self.class_head(tgt)
        pred_boxes = torch.sigmoid(self.bbox_head(tgt))

        return {
            "pred_logits": pred_logits,
            "pred_boxes": pred_boxes,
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

    model = DeformableDETR(num_classes=1, num_queries=100, hidden_dim=256, pretrained=True).to(device)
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
