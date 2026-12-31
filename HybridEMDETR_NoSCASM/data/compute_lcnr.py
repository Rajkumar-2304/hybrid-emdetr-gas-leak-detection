import os
import json
import numpy as np
import cv2
from tqdm import tqdm


def resolve_img_path(coco_root: str, file_name: str) -> str:
    # Handles 'hongwai/bengyoufeng/...' -> 'bengyoufeng/...'
    rel_path = file_name.replace("hongwai/", "").replace("hongwai\\", "")
    full_path = os.path.join(coco_root, rel_path)
    if os.path.exists(full_path):
        return full_path
    # Alternative check
    full_path_direct = os.path.join(coco_root, file_name)
    if os.path.exists(full_path_direct):
        return full_path_direct
    return full_path


def compute_box_lcnr(gray_img: np.ndarray, bbox: list, eta: float = 1.5) -> float:
    """
    Computes physical Local Contrast-to-Noise Ratio (LCNR):
        LCNR = |mu_gas - mu_bg| / (sigma_bg + 1e-6)
    where:
        - mu_gas is mean pixel value inside bbox [x, y, w, h]
        - mu_bg, sigma_bg are computed in an outer ring (eta * [w, h]) excluding inner bbox
    """
    h_img, w_img = gray_img.shape
    x, y, w, h = bbox
    x1, y1 = max(0, int(round(x))), max(0, int(round(y)))
    x2, y2 = min(w_img, int(round(x + w))), min(h_img, int(round(y + h)))

    if x2 <= x1 or y2 <= y1:
        return 0.1  # default fallback

    gas_crop = gray_img[y1:y2, x1:x2].astype(np.float32)
    mu_gas = float(np.mean(gas_crop))

    # Expanded background ring
    w_bg = w * eta
    h_bg = h * eta
    cx, cy = x + w / 2.0, y + h / 2.0

    bx1 = max(0, int(round(cx - w_bg / 2.0)))
    by1 = max(0, int(round(cy - h_bg / 2.0)))
    bx2 = min(w_img, int(round(cx + w_bg / 2.0)))
    by2 = min(h_img, int(round(cy + h_bg / 2.0)))

    bg_mask = np.ones((by2 - by1, bx2 - bx1), dtype=bool)
    # Mask out the inner gas box
    inner_y1 = max(0, y1 - by1)
    inner_y2 = min(by2 - by1, y2 - by1)
    inner_x1 = max(0, x1 - bx1)
    inner_x2 = min(bx2 - bx1, x2 - bx1)
    bg_mask[inner_y1:inner_y2, inner_x1:inner_x2] = False

    bg_crop = gray_img[by1:by2, bx1:bx2].astype(np.float32)
    bg_pixels = bg_crop[bg_mask]

    if len(bg_pixels) < 4:
        # Fallback to outer perimeter border
        sigma_bg = float(np.std(gray_img)) + 1e-6
        mu_bg = float(np.mean(gray_img))
    else:
        mu_bg = float(np.mean(bg_pixels))
        sigma_bg = float(np.std(bg_pixels))

    lcnr = abs(mu_gas - mu_bg) / (sigma_bg + 1e-6)
    return float(lcnr)


def build_lcnr_cache(coco_root: str, ann_paths: list, out_path: str):
    cache = {}

    for ann_file in ann_paths:
        print(f"Processing {ann_file}...")
        with open(ann_file, "r") as f:
            data = json.load(f)

        img_map = {img["id"]: img for img in data["images"]}

        for ann in tqdm(data["annotations"]):
            ann_id = str(ann["id"])
            img_info = img_map.get(ann["image_id"])
            if img_info is None:
                continue

            img_path = resolve_img_path(coco_root, img_info["file_name"])
            if not os.path.exists(img_path):
                cache[ann_id] = 0.1
                continue

            gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                cache[ann_id] = 0.1
                continue

            lcnr = compute_box_lcnr(gray, ann["bbox"])
            cache[ann_id] = round(lcnr, 5)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(cache, f)

    print(f"Cached {len(cache)} LCNR values to {out_path}")


if __name__ == "__main__":
    coco_root = r"d:\IIGDataset\IIGDataset\coco"
    ann_paths = [
        r"d:\IIGDataset\IIGDataset\coco\annotations\all_train.json",
        r"d:\IIGDataset\IIGDataset\coco\annotations\all_test.json"
    ]
    out_cache = r"d:\IIGDataset\HybridEMDETR\data\lcnr_cache.json"
    build_lcnr_cache(coco_root, ann_paths, out_cache)
