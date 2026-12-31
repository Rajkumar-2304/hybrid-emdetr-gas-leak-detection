import os
import time
import yaml
import torch
import numpy as np
import cv2
from PIL import Image
from typing import Dict, List, Tuple, Optional, Generator

# Import HybridEMDETR from local package
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from models.hybrid_em_detr import HybridEMDETR


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.5) -> List[int]:
    """Simple Non-Maximum Suppression for bounding boxes [x1, y1, x2, y2]."""
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)

        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]

    return keep


class HybridEMDETRInferenceEngine:
    """
    High-performance inference engine for HybridEMDETR infrared gas leak detection.
    Supports single-image analysis, batch evaluation, and real-time video stream processing.
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
    ):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        if config_path is None:
            config_path = os.path.join(base_dir, "configs", "config.yaml")
        if checkpoint_path is None:
            checkpoint_path = os.path.join(base_dir, "checkpoints", "checkpoint_last.pth")

        self.config_path = config_path
        self.checkpoint_path = checkpoint_path

        # Determine device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Load config
        with open(self.config_path, "r") as f:
            self.cfg = yaml.safe_load(f)

        self.img_size = self.cfg.get("data", {}).get("img_size", 320)
        self.model = self._load_model()

    def _load_model(self) -> HybridEMDETR:
        cfg = dict(self.cfg)
        cfg["model"]["pretrained_backbone"] = False
        model = HybridEMDETR(cfg)

        if os.path.exists(self.checkpoint_path):
            ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
            state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            model.load_state_dict(state_dict)
            self.trained_epoch = ckpt.get("epoch", "N/A")
            self.checkpoint_stats = ckpt.get("stats", {})
        else:
            self.trained_epoch = "None"
            self.checkpoint_stats = {}

        model.to(self.device)
        model.eval()
        return model

    def preprocess_image(self, img_bgr_or_gray: np.ndarray) -> Tuple[torch.Tensor, Tuple[int, int, int, int]]:
        """
        Preprocesses native infrared image according to model requirements:
        1. Convert to grayscale if 3-channel
        2. Letterbox pad to 320x320 with constant border = 128
        3. Convert to 3-channel float tensor and normalize with ImageNet stats
        Returns:
            tensor: [1, 3, 320, 320]
            padding_info: (orig_h, orig_w, pad_top, pad_left)
        """
        if len(img_bgr_or_gray.shape) == 3:
            gray = cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_BGR2GRAY)
        else:
            gray = img_bgr_or_gray

        orig_h, orig_w = gray.shape

        pad_top = (self.img_size - orig_h) // 2
        pad_bottom = self.img_size - orig_h - pad_top
        pad_left = (self.img_size - orig_w) // 2
        pad_right = self.img_size - orig_w - pad_left

        padded_gray = cv2.copyMakeBorder(
            gray, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT, value=128
        )

        img_norm = padded_gray.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img_3c = np.stack([img_norm, img_norm, img_norm], axis=-1)
        img_3c = (img_3c - mean) / std

        tensor = torch.from_numpy(img_3c).permute(2, 0, 1).unsqueeze(0).float()
        return tensor, (orig_h, orig_w, pad_top, pad_left)

    @torch.no_grad()
    def predict(
        self,
        img_input: np.ndarray,
        conf_threshold: float = 0.20,
        nms_threshold: float = 0.45,
    ) -> Dict:
        """
        Runs full inference on a single image.
        Returns detection dictionary containing:
          - detections: list of dicts with bbox [x1, y1, x2, y2], score, label
          - weak_score_map: 2D numpy array [orig_h, orig_w] in range [0, 1]
          - latency_ms: forward-pass latency in ms
          - orig_shape: (H, W)
        """
        tensor, (orig_h, orig_w, pad_top, pad_left) = self.preprocess_image(img_input)
        tensor = tensor.to(self.device)

        start_t = time.perf_counter()
        if self.device.type == "cuda":
            with torch.amp.autocast("cuda"):
                outputs = self.model(tensor)
        else:
            outputs = self.model(tensor)
        latency_ms = (time.perf_counter() - start_t) * 1000.0

        # Classification logits & predicted boxes
        pred_logits = outputs["pred_logits"].softmax(-1)[0]  # (100, 2)
        pred_boxes = outputs["pred_boxes"][0]                # (100, 4) in (cx, cy, w, h)

        scores = pred_logits[:, 0].cpu().numpy()  # Class 0 = Gas Leak
        boxes = pred_boxes.cpu().numpy()

        raw_boxes = []
        raw_scores = []

        for score_val, box in zip(scores, boxes):
            if score_val < conf_threshold:
                continue

            cx, cy, w, h = box
            cx_px, cy_px = cx * self.img_size, cy * self.img_size
            w_px, h_px = w * self.img_size, h * self.img_size

            x1_pad = cx_px - w_px / 2.0
            y1_pad = cy_px - h_px / 2.0

            x1 = max(0.0, x1_pad - pad_left)
            y1 = max(0.0, y1_pad - pad_top)
            x2 = min(float(orig_w), x1_pad + w_px - pad_left)
            y2 = min(float(orig_h), y1_pad + h_px - pad_top)

            if (x2 - x1) <= 1 or (y2 - y1) <= 1:
                continue

            raw_boxes.append([x1, y1, x2, y2])
            raw_scores.append(float(score_val))

        # Apply NMS
        detections = []
        if len(raw_boxes) > 0:
            boxes_np = np.array(raw_boxes, dtype=np.float32)
            scores_np = np.array(raw_scores, dtype=np.float32)
            keep_indices = nms_boxes(boxes_np, scores_np, iou_threshold=nms_threshold)

            for idx in keep_indices:
                x1, y1, x2, y2 = boxes_np[idx]
                score = float(scores_np[idx])
                box_area = (x2 - x1) * (y2 - y1)
                total_area = orig_h * orig_w
                detections.append({
                    "bbox": [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)],
                    "score": round(score, 4),
                    "label": "Gas Leak Plume",
                    "area_px": round(float(box_area), 1),
                    "area_pct": round(float(box_area / total_area * 100.0), 2),
                })

        # Process Weak Score Map (LCNR attention head)
        weak_map_native = None
        if outputs.get("weak_score_map") is not None:
            w_map = outputs["weak_score_map"][0, 0].cpu().float().numpy()  # [5, 5]
            # Smoothly upsample 5x5 to letterbox size 320x320 using bicubic interpolation
            w_map_up = cv2.resize(w_map, (self.img_size, self.img_size), interpolation=cv2.INTER_CUBIC)
            # Unpad back to native resolution [orig_h, orig_w]
            w_map_crop = w_map_up[pad_top : pad_top + orig_h, pad_left : pad_left + orig_w]
            # Normalize to [0, 1]
            min_v, max_v = w_map_crop.min(), w_map_crop.max()
            if max_v > min_v:
                weak_map_native = (w_map_crop - min_v) / (max_v - min_v)
            else:
                weak_map_native = np.zeros_like(w_map_crop)

        return {
            "detections": detections,
            "weak_score_map": weak_map_native,
            "latency_ms": round(latency_ms, 2),
            "fps": round(1000.0 / max(latency_ms, 1e-4), 1),
            "orig_shape": (orig_h, orig_w),
        }

    def render_visualizations(
        self,
        img_input: np.ndarray,
        pred_result: Dict,
        show_boxes: bool = True,
        show_heatmap: bool = False,
        heatmap_alpha: float = 0.45,
        colormap: int = cv2.COLORMAP_JET,
        box_color: Tuple[int, int, int] = (0, 240, 255),  # Yellow/Gold
    ) -> Dict[str, np.ndarray]:
        """
        Generates annotated visualization images:
          - 'annotated': IR image with bounding boxes & tags
          - 'heatmap': Colored LCNR attention map
          - 'overlay': IR image with blended LCNR attention heatmap & boxes
        """
        orig_h, orig_w = pred_result["orig_shape"]
        if len(img_input.shape) == 2:
            base_bgr = cv2.cvtColor(img_input, cv2.COLOR_GRAY2BGR)
        else:
            base_bgr = img_input.copy()

        # 1. Heatmap rendering
        heatmap_colored = None
        overlay_img = base_bgr.copy()
        if pred_result["weak_score_map"] is not None:
            norm_map = (pred_result["weak_score_map"] * 255.0).astype(np.uint8)
            heatmap_colored = cv2.applyColorMap(norm_map, colormap)
            overlay_img = cv2.addWeighted(heatmap_colored, heatmap_alpha, base_bgr, 1.0 - heatmap_alpha, 0)

        annotated = (overlay_img if show_heatmap else base_bgr).copy()

        # 2. Draw Bounding Boxes & Confidence tags
        if show_boxes:
            for det in pred_result["detections"]:
                x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
                score = det["score"]

                # Bounding box
                cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)

                # Label badge
                label_text = f"Gas Leak: {score:.2f}"
                (txt_w, txt_h), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(
                    annotated,
                    (x1, max(0, y1 - txt_h - 6)),
                    (x1 + txt_w + 6, max(txt_h + 6, y1)),
                    box_color,
                    -1
                )
                cv2.putText(
                    annotated,
                    label_text,
                    (x1 + 3, max(txt_h + 2, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 0),
                    1,
                    cv2.LINE_AA
                )

        return {
            "annotated": annotated,
            "heatmap": heatmap_colored,
            "overlay": overlay_img,
        }

    def process_video_stream(
        self,
        video_path: str,
        conf_threshold: float = 0.20,
        nms_threshold: float = 0.45,
        frame_stride: int = 1,
        show_heatmap: bool = False,
    ) -> Generator[Tuple[int, np.ndarray, Dict], None, None]:
        """
        Generator for reading video frames, running inference, and yielding annotated frames.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Unable to open video: {video_path}")

        frame_idx = 0
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % frame_stride == 0:
                    pred = self.predict(frame, conf_threshold=conf_threshold, nms_threshold=nms_threshold)
                    rendered = self.render_visualizations(
                        frame, pred, show_boxes=True, show_heatmap=show_heatmap
                    )
                    yield (frame_idx, rendered["annotated"], pred)

                frame_idx += 1
        finally:
            cap.release()
