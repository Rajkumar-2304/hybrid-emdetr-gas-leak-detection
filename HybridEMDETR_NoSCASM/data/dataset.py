import os
import json
import torch
import numpy as np
import cv2
from torch.utils.data import Dataset


class IIGDataset(Dataset):
    """
    Invisible Infrared Gas (IIG) Dataset:
    - Loads grayscale IR images (320x240 native).
    - Applies letterbox padding to 320x320 (top/bottom pad = 40 px each).
    - Replicates 1-channel to 3-channels for standard ResNet-50 backbone.
    - Constructs ground-truth LCNR weak-signal target grid of shape [1, 5, 5] matching S3*.
    """
    def __init__(
        self,
        coco_root: str,
        ann_file: str,
        lcnr_cache_file: str,
        img_size: int = 320,
        tau: float = 0.3,
        grid_size: int = 5,
        is_train: bool = True
    ):
        self.coco_root = coco_root
        self.img_size = img_size
        self.tau = tau
        self.grid_size = grid_size
        self.is_train = is_train

        with open(ann_file, "r") as f:
            data = json.load(f)

        self.images = data["images"]
        self.img_id_to_anns = {}
        for ann in data["annotations"]:
            self.img_id_to_anns.setdefault(ann["image_id"], []).append(ann)

        self.lcnr_cache = {}
        if os.path.exists(lcnr_cache_file):
            with open(lcnr_cache_file, "r") as f:
                self.lcnr_cache = json.load(f)

    def __len__(self):
        return len(self.images)

    def _resolve_img_path(self, file_name: str) -> str:
        rel_path = file_name.replace("hongwai/", "").replace("hongwai\\", "")
        full_path = os.path.join(self.coco_root, rel_path)
        if os.path.exists(full_path):
            return full_path
        full_path_direct = os.path.join(self.coco_root, file_name)
        if os.path.exists(full_path_direct):
            return full_path_direct
        return full_path

    def __getitem__(self, idx):
        img_info = self.images[idx]
        img_path = self._resolve_img_path(img_info["file_name"])

        # Load grayscale
        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            gray = np.zeros((240, 320), dtype=np.uint8)

        orig_h, orig_w = gray.shape  # 240, 320

        # Letterbox pad: 320x240 -> 320x320 (pad top/bottom by (320 - 240)/2 = 40)
        pad_top = (self.img_size - orig_h) // 2
        pad_bottom = self.img_size - orig_h - pad_top
        pad_left = (self.img_size - orig_w) // 2
        pad_right = self.img_size - orig_w - pad_left

        padded_gray = cv2.copyMakeBorder(
            gray, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT, value=128
        )

        # Horizontal flip augmentation during training
        do_flip = self.is_train and (np.random.rand() > 0.5)
        if do_flip:
            padded_gray = cv2.flip(padded_gray, 1)

        # Convert to 3-channel normalized tensor
        img_norm = padded_gray.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img_3c = np.stack([img_norm, img_norm, img_norm], axis=-1)
        img_3c = (img_3c - mean) / std
        img_tensor = torch.from_numpy(img_3c).permute(2, 0, 1).float()  # [3, 320, 320]

        # Parse annotations
        anns = self.img_id_to_anns.get(img_info["id"], [])
        boxes = []
        labels = []

        # Target grid for LCNR head at S3* resolution (5x5)
        lcnr_grid = np.zeros((1, self.grid_size, self.grid_size), dtype=np.float32)

        for ann in anns:
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0:
                continue

            # Adjust for letterbox padding
            x_pad = x + pad_left
            y_pad = y + pad_top

            if do_flip:
                x_pad = self.img_size - (x_pad + w)

            # Normalized cx, cy, w, h in [0, 1]
            cx = (x_pad + w / 2.0) / self.img_size
            cy = (y_pad + h / 2.0) / self.img_size
            nw = w / self.img_size
            nh = h / self.img_size

            boxes.append([cx, cy, nw, nh])
            labels.append(0)  # Class 0: Gas Leak

            # Compute LCNR target score
            ann_id = str(ann["id"])
            lcnr_val = float(self.lcnr_cache.get(ann_id, 0.15))
            w_target = float(np.exp(-lcnr_val / self.tau))

            # Map box to 5x5 grid
            gx1 = max(0, int(round((x_pad / self.img_size) * self.grid_size)))
            gy1 = max(0, int(round((y_pad / self.img_size) * self.grid_size)))
            gx2 = min(self.grid_size, int(round(((x_pad + w) / self.img_size) * self.grid_size)))
            gy2 = min(self.grid_size, int(round(((y_pad + h) / self.img_size) * self.grid_size)))

            if gx2 > gx1 and gy2 > gy1:
                lcnr_grid[0, gy1:gy2, gx1:gx2] = np.maximum(
                    lcnr_grid[0, gy1:gy2, gx1:gx2], w_target
                )

        if len(boxes) == 0:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.tensor(labels, dtype=torch.int64)

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor(img_info["id"]),
            "orig_size": torch.tensor([orig_h, orig_w]),
            "lcnr_target": torch.from_numpy(lcnr_grid).float()  # [1, 5, 5]
        }

        return img_tensor, target


def collate_fn(batch):
    images, targets = list(zip(*batch))
    images = torch.stack(images, dim=0)
    return images, list(targets)
