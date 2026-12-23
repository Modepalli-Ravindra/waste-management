"""Trained ResNet50-v2 ONNX + L2-SVC 6-class waste classifier for FastAPI inference."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import joblib
import numpy as np
import onnxruntime as ort

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class TrainedWasteClassifier:
    """Extracts 2048-dim ResNet50-v2 ONNX features + color/edge cues and classifies into 6 bins."""

    def __init__(self, onnx_feat_path: Path, clf_joblib_path: Path) -> None:
        self.session = ort.InferenceSession(str(onnx_feat_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        bundle = joblib.load(clf_joblib_path)
        self.model = bundle["model"]
        self.classes = bundle["classes"]
        self.w_extra = bundle.get("w_extra", None)

    def _preprocess(self, img_bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(img_bgr, (224, 224), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - MEAN) / STD
        return np.transpose(norm, (2, 0, 1))

    def _extract_features(self, img_bgr: np.ndarray) -> np.ndarray:
        b0 = self._preprocess(img_bgr)[None, ...]
        b1 = self._preprocess(cv2.flip(img_bgr, 1))[None, ...]
        o0 = self.session.run(None, {self.input_name: b0})[0]
        o1 = self.session.run(None, {self.input_name: b1})[0]
        avg = 0.5 * (o0 + o1)
        deep = avg / (np.linalg.norm(avg, axis=1, keepdims=True) + 1e-8)

        small = cv2.resize(img_bgr, (128, 128))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [4, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
        hist = hist / (hist.sum() + 1e-6)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx**2 + gy**2)
        edge = np.array([mag.mean() / 255.0, mag.std() / 255.0], dtype=np.float32)
        extra = np.concatenate([hist, edge])[None, :]

        if self.w_extra is not None:
            extra = (extra / (np.linalg.norm(extra, axis=1, keepdims=True) + 1e-8)) * float(self.w_extra)

        return np.hstack([deep, extra]).astype(np.float32)

    def predict(self, img_bgr: np.ndarray) -> Tuple[str, float]:
        feats = self._extract_features(img_bgr)
        probs = self.model.predict_proba(feats)[0]
        idx = int(np.argmax(probs))
        return self.classes[idx], float(probs[idx])
