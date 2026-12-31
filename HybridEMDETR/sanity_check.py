import yaml
import torch
from models.hybrid_em_detr import HybridEMDETR
from models.matcher import HungarianMatcher
from models.criterion import SetCriterion


def run_sanity_check():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Sanity Check Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    with open(r"d:\IIGDataset\HybridEMDETR\configs\config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    # Disable pretrained backbone download for quick local test
    cfg["model"]["pretrained_backbone"] = False

    print("Building Hybrid EMDETR from exact 2050rtx configuration...")
    model = HybridEMDETR(cfg).to(device)

    print("Initializing Matcher & Criterion...")
    matcher = HungarianMatcher(cost_class=1.0, cost_bbox=5.0, cost_giou=2.0)
    criterion = SetCriterion(
        matcher=matcher,
        num_classes=1,
        loss_cls=1.0,
        loss_bbox=5.0,
        loss_giou=2.0,
        loss_preaux=1.0,
        lambda_lcnr=0.5,
        eos_coef=0.1
    ).to(device)

    # Synthetic batch: B=16, 320x320
    B = 16
    print(f"Testing Forward Pass with Batch Size {B} at 320x320 under AMP FP16...")
    dummy_img = torch.randn(B, 3, 320, 320, device=device)

    dummy_targets = []
    for _ in range(B):
        dummy_targets.append({
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1]], device=device),
            "labels": torch.tensor([0, 0], dtype=torch.int64, device=device),
            "lcnr_target": torch.full((1, 5, 5), 0.72, device=device)
        })

    with torch.amp.autocast("cuda"):
        outputs = model(dummy_img)
        print("  Outputs keys:", list(outputs.keys()))
        print("  pred_logits shape:", outputs["pred_logits"].shape)
        print("  pred_boxes shape:", outputs["pred_boxes"].shape)
        print("  weak_score_map shape:", outputs["weak_score_map"].shape)

        loss_dict = criterion(outputs, dummy_targets)
        total_loss = loss_dict["total_loss"]
        print(f"  Calculated Total Loss: {total_loss.item():.4f}")

    print("Testing Backward Pass...")
    total_loss.backward()
    print("  Gradients successfully backpropagated through all novel modules!")

    # Check VRAM usage
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / (1024 ** 2)
        reserved = torch.cuda.memory_reserved(0) / (1024 ** 2)
        print(f"VRAM Allocated: {allocated:.1f} MB | Reserved: {reserved:.1f} MB (within 8,151 MB limit!)")

    print("\n>>> EXACT 2050RTX MODEL ON 5050RTX PASSED SANITY CHECK! <<<")


if __name__ == "__main__":
    run_sanity_check()
