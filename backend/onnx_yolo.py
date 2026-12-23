"""Pure ONNXRuntime + OpenCV YOLOv11/YOLOv8 object detector (zero PyTorch dependency)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import onnxruntime as ort

COCO_NAMES: Dict[int, str] = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane",
    5: "bus", 6: "train", 7: "truck", 8: "boat", 9: "traffic light",
    10: "fire hydrant", 11: "stop sign", 12: "parking meter", 13: "bench",
    14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow",
    20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe", 24: "backpack",
    25: "umbrella", 26: "handbag", 27: "tie", 28: "suitcase", 29: "frisbee",
    30: "skis", 31: "snowboard", 32: "sports ball", 33: "kite", 34: "baseball bat",
    35: "baseball glove", 36: "skateboard", 37: "surfboard", 38: "tennis racket",
    39: "bottle", 40: "wine glass", 41: "cup", 42: "fork", 43: "knife",
    44: "spoon", 45: "bowl", 46: "banana", 47: "apple", 48: "sandwich",
    49: "orange", 50: "broccoli", 51: "carrot", 52: "hot dog", 53: "pizza",
    54: "donut", 55: "cake", 56: "chair", 57: "couch", 58: "potted plant",
    59: "bed", 60: "dining table", 61: "toilet", 62: "tv", 63: "laptop",
    64: "mouse", 65: "remote", 66: "keyboard", 67: "cell phone", 68: "microwave",
    69: "oven", 70: "toaster", 71: "sink", 72: "refrigerator", 73: "book",
    74: "clock", 75: "vase", 76: "scissors", 77: "teddy bear", 78: "hair drier",
    79: "toothbrush",
}


@dataclass
class OnnxBox:
    cls_id: int
    conf: float
    xyxy: List[float]


class OnnxYoloDetector:
    """Runs YOLOv8/YOLOv11 ONNX models via onnxruntime and OpenCV."""

    def __init__(self, onnx_path: Path, names: Dict[int, str] | None = None) -> None:
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        self.img_h = int(shape[2]) if isinstance(shape[2], int) else 640
        self.img_w = int(shape[3]) if isinstance(shape[3], int) else 640
        self.names = names or COCO_NAMES

    def _letterbox(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        h, w = img_bgr.shape[:2]
        scale = min(self.img_w / w, self.img_h / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        pad_w, pad_h = (self.img_w - nw) // 2, (self.img_h - nh) // 2
        canvas = np.full((self.img_h, self.img_w, 3), 114, dtype=np.uint8)
        canvas[pad_h : pad_h + nh, pad_w : pad_w + nw] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]
        return blob, scale, (pad_w, pad_h)

    def predict(self, img_bgr: np.ndarray, conf: float = 0.25, iou: float = 0.45) -> List[OnnxBox]:
        h, w = img_bgr.shape[:2]
        blob, scale, (pad_w, pad_h) = self._letterbox(img_bgr)
        outputs = self.session.run(None, {self.input_name: blob})[0]
        # Output shape: (1, 4 + nc, N) -> transpose to (N, 4 + nc)
        preds = np.squeeze(outputs, axis=0).T

        boxes_xywh = preds[:, :4]
        scores_mat = preds[:, 4:]
        cls_ids = np.argmax(scores_mat, axis=1)
        confs = scores_mat[np.arange(len(cls_ids)), cls_ids]

        mask = confs >= conf
        if not np.any(mask):
            return []

        boxes_xywh = boxes_xywh[mask]
        confs = confs[mask]
        cls_ids = cls_ids[mask]

        # Convert cx, cy, bw, bh -> x1, y1, bw, bh in original image coords
        cx = (boxes_xywh[:, 0] - pad_w) / scale
        cy = (boxes_xywh[:, 1] - pad_h) / scale
        bw = boxes_xywh[:, 2] / scale
        bh = boxes_xywh[:, 3] / scale
        x1 = np.clip(cx - bw / 2, 0, w)
        y1 = np.clip(cy - bh / 2, 0, h)
        x2 = np.clip(cx + bw / 2, 0, w)
        y2 = np.clip(cy + bh / 2, 0, h)

        cv_boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(cv_boxes, confs.tolist(), conf, iou)
        if len(indices) == 0:
            return []

        flat_indices = indices.flatten().tolist() if hasattr(indices, "flatten") else list(indices)
        return [
            OnnxBox(
                cls_id=int(cls_ids[i]),
                conf=float(confs[i]),
                xyxy=[float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])],
            )
            for i in flat_indices
        ]
