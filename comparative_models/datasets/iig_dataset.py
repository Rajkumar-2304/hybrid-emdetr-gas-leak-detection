"""
IIG Dataset loader for torchvision detection models.
Handles: Faster R-CNN, SSD, FCOS

Key conventions:
  - Images: tensor [3, H, W] in [0, 1] float range
  - Boxes: [x1, y1, x2, y2] absolute pixel coords
  - Labels: 1-indexed (1 = smoke, 0 = background handled by model)
"""

import os
import json
import torch
import numpy as np
import cv2
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class IIGDatasetTV(Dataset):
    """IIG dataset formatted for torchvision detection models."""

    def __init__(self, coco_root, ann_file, img_size=640, is_train=True):
        self.coco_root = coco_root
        self.img_size = img_size
        self.is_train = is_train

        with open(ann_file, "r") as f:
            data = json.load(f)

        self.images = data["images"]
        self.img_id_to_anns = {}
        for ann in data["annotations"]:
            self.img_id_to_anns.setdefault(ann["image_id"], []).append(ann)

    def __len__(self):
        return len(self.images)

    def _resolve_img_path(self, file_name):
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

        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            gray = np.zeros((240, 320), dtype=np.uint8)

        orig_h, orig_w = gray.shape  # 240, 320

        # Resize to target size (letterbox: pad to square first, then resize)
        # Step 1: Pad to square
        pad_top = (max(orig_h, orig_w) - orig_h) // 2
        pad_bottom = max(orig_h, orig_w) - orig_h - pad_top
        pad_left = (max(orig_h, orig_w) - orig_w) // 2
        pad_right = max(orig_h, orig_w) - orig_w - pad_left

        padded = cv2.copyMakeBorder(
            gray, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT, value=128
        )
        square_size = padded.shape[0]  # 320 for native resolution

        # Step 2: Resize to target img_size
        resized = cv2.resize(padded, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        scale = self.img_size / square_size

        # Horizontal flip augmentation
        do_flip = self.is_train and (np.random.rand() > 0.5)
        if do_flip:
            resized = cv2.flip(resized, 1)

        # Convert to 3-channel [0, 1] tensor
        img_f = resized.astype(np.float32) / 255.0
        img_3c = np.stack([img_f, img_f, img_f], axis=0)  # [3, H, W]
        img_tensor = torch.from_numpy(img_3c)

        # Parse annotations → absolute xyxy boxes
        anns = self.img_id_to_anns.get(img_info["id"], [])
        boxes = []
        labels = []

        for ann in anns:
            x, y, w, h = ann["bbox"]  # COCO format: x, y, w, h (absolute, orig image)
            if w <= 0 or h <= 0:
                continue

            # Adjust for padding
            x_pad = x + pad_left
            y_pad = y + pad_top

            # Scale to resized image
            x1 = x_pad * scale
            y1 = y_pad * scale
            x2 = (x_pad + w) * scale
            y2 = (y_pad + h) * scale

            if do_flip:
                x1_new = self.img_size - x2
                x2_new = self.img_size - x1
                x1, x2 = x1_new, x2_new

            # Clamp
            x1 = max(0, min(x1, self.img_size - 1))
            y1 = max(0, min(y1, self.img_size - 1))
            x2 = max(x1 + 1, min(x2, self.img_size))
            y2 = max(y1 + 1, min(y2, self.img_size))

            boxes.append([x1, y1, x2, y2])
            labels.append(1)  # torchvision: 1=smoke (0=background)

        if len(boxes) == 0:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.tensor(labels, dtype=torch.int64)

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": img_info["id"],
            "orig_size": (orig_h, orig_w),
            "area": (boxes_tensor[:, 2] - boxes_tensor[:, 0]) * (boxes_tensor[:, 3] - boxes_tensor[:, 1]) if len(boxes) > 0 else torch.zeros(0),
            "iscrowd": torch.zeros(len(boxes), dtype=torch.int64),
        }

        return img_tensor, target


def collate_fn_tv(batch):
    """Torchvision detection expects list of images and list of targets."""
    images, targets = zip(*batch)
    return list(images), list(targets)
