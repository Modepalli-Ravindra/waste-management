"""FastAPI backend for Industrial AI-Based Waste Detection & Segregation."""

from __future__ import annotations

import base64
import csv
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

from database import DetectionStore
from onnx_yolo import OnnxYoloDetector
from waste_classifier import TrainedWasteClassifier
from waste_mapping import COCO_TO_WASTE, WASTE_CATEGORIES, normalize_waste_label

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("ecosort.api")

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
CUSTOM_WEIGHTS_PATH = Path(os.getenv("YOLO_WEIGHTS_PATH", str(BASE_DIR / "weights" / "best.pt")))
ONNX_WEIGHTS_PATH = Path(os.getenv("YOLO_ONNX_PATH", str(BASE_DIR / "weights" / "yolo11n.onnx")))
RESNET_FEAT_PATH = BASE_DIR / "weights" / "resnet50-feat.onnx"
WASTE_CLS_PATH = BASE_DIR / "weights" / "waste_cls.joblib"
PRETRAINED_WEIGHTS_NAME = os.getenv("YOLO_WEIGHTS", "yolo11n.pt")
METRICS_JSON_PATH = PROJECT_ROOT / "ml" / "metrics_summary.json"
TRAIN_RESULTS_CSV = PROJECT_ROOT / "runs" / "detect" / "waste_yolo11" / "results.csv"
DB_PATH = Path(os.getenv("ECOSORT_DB_PATH", str(BASE_DIR / "data" / "detections.db")))

ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "*").split(",")
    if origin.strip()
]

app = FastAPI(
    title="EcoSort AI — Industrial Waste Detection & Segregation API",
    description="YOLO-powered real-time waste classification, segregation routing, and audit logging API",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

store = DetectionStore(DB_PATH)


class DetectionItem(BaseModel):
    id: int
    raw_label: str
    category: str
    category_display: str
    confidence: float
    bbox: List[float]
    bbox_norm: List[float]
    bin_name: str
    bin_color: str
    hex_color: str
    recyclable: bool
    disposal_tip: str


class DetectResponse(BaseModel):
    model_mode: str
    inference_ms: float
    image_width: int
    image_height: int
    total_detections: int
    category_counts: Dict[str, int]
    detections: List[DetectionItem]
    annotated_image: str


class ModelManager:
    """Lazy-loads YOLO weights with custom/pretrained waste priority and COCO fallback."""

    def __init__(self) -> None:
        self.model: Any = None
        self.classifier: Optional[TrainedWasteClassifier] = None
        self.engine: str = "none"
        self.mode: str = "uninitialized"
        self.weights_label: str = ""
        self.load_error: Optional[str] = None
        self.started_at: float = time.time()

    def load(self) -> None:
        if self.model is not None or self.load_error is not None:
            return
        if RESNET_FEAT_PATH.exists() and WASTE_CLS_PATH.exists():
            try:
                self.classifier = TrainedWasteClassifier(RESNET_FEAT_PATH, WASTE_CLS_PATH)
                logger.info("Loaded trained 6-class waste classifier: %s", WASTE_CLS_PATH.name)
            except Exception as cls_exc:
                logger.warning("Could not load trained classifier: %s", cls_exc)

        try:
            if ONNX_WEIGHTS_PATH.exists():
                self.model = OnnxYoloDetector(ONNX_WEIGHTS_PATH)
                self.engine = "onnx"
                self.mode = "trained_waste_onnx" if self.classifier else "pretrained_coco_mapped"
                self.weights_label = "yolo11n.onnx + waste_cls" if self.classifier else ONNX_WEIGHTS_PATH.name
                self.load_error = None
                logger.info("Loaded ONNX YOLOv11 weights: %s", ONNX_WEIGHTS_PATH)
                return
        except Exception as onnx_exc:
            logger.warning("ONNXRuntime load failed (%s); trying Ultralytics fallback.", onnx_exc)

        try:
            from ultralytics import YOLO

            if CUSTOM_WEIGHTS_PATH.exists():
                self.model = YOLO(str(CUSTOM_WEIGHTS_PATH))
                self.engine = "ultralytics"
                self.mode = "pretrained_waste_yolo"
                self.weights_label = CUSTOM_WEIGHTS_PATH.name
                logger.info("Loaded waste detection weights: %s", CUSTOM_WEIGHTS_PATH)
                return
            self.model = YOLO(PRETRAINED_WEIGHTS_NAME)
            self.engine = "ultralytics"
            self.mode = "pretrained_coco_mapped"
            self.weights_label = PRETRAINED_WEIGHTS_NAME
            logger.info("Loaded COCO fallback weights: %s", PRETRAINED_WEIGHTS_NAME)
            return
        except Exception as exc:
            self.load_error = str(exc)
            self.mode = "unavailable"
            logger.error("Failed to load any YOLO model: %s", exc)


model_manager = ModelManager()


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.lstrip("#")
    return (int(cleaned[4:6], 16), int(cleaned[2:4], 16), int(cleaned[0:2], 16))


def _decode_upload_to_bgr(image_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.")
    return img


def _encode_bgr_to_base64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode annotated image.")
    return f"data:image/jpeg;base64,{base64.b64encode(buf.tobytes()).decode('utf-8')}"


def _run_inference(
    img_bgr: np.ndarray,
    conf: float,
    source: str,
    log_to_db: bool,
) -> DetectResponse:
    height, width = img_bgr.shape[:2]
    t0 = time.perf_counter()

    raw_boxes: List[tuple[int, float, List[float]]] = []
    names: Dict[int, str] = {}

    if model_manager.engine == "onnx":
        onnx_boxes = model_manager.model.predict(img_bgr, conf=conf)
        names = model_manager.model.names
        raw_boxes = [(b.cls_id, b.conf, b.xyxy) for b in onnx_boxes]
        # If trained 6-class classifier is loaded, classify detected crops or full frame
        if model_manager.classifier is not None:
            if not raw_boxes:
                cat, score = model_manager.classifier.predict(img_bgr)
                if score >= conf:
                    pad_x, pad_y = width * 0.05, height * 0.05
                    raw_boxes = [(-1, score, [pad_x, pad_y, width - pad_x, height - pad_y])]
                    names = {-1: cat}
            else:
                refined = []
                if len(raw_boxes) == 1:
                    # Single object: keep YOLO localization box, classify full frame to preserve training context
                    cat, score = model_manager.classifier.predict(img_bgr)
                    refined.append((-1, score, raw_boxes[0][2]))
                    names[-1] = cat
                else:
                    for idx, (_, _, xyxy) in enumerate(raw_boxes):
                        x1, y1, x2, y2 = xyxy
                        bw, bh = x2 - x1, y2 - y1
                        pad_x, pad_y = bw * 0.2, bh * 0.2
                        cx1, cy1 = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
                        cx2, cy2 = min(width, int(x2 + pad_x)), min(height, int(y2 + pad_y))
                        crop = img_bgr[cy1:cy2, cx1:cx2]
                        cat, score = model_manager.classifier.predict(crop if crop.size > 0 else img_bgr)
                        neg_id = -(idx + 1)
                        refined.append((neg_id, score, xyxy))
                        names[neg_id] = cat
                raw_boxes = refined
    else:
        results = model_manager.model.predict(source=img_bgr, conf=conf, verbose=False)
        result = results[0]
        names = result.names or {}
        if result.boxes is not None and len(result.boxes) > 0:
            for box in result.boxes:
                raw_boxes.append((
                    int(box.cls[0].item()),
                    float(box.conf[0].item()),
                    [float(v) for v in box.xyxy[0].tolist()],
                ))

    inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    annotated = img_bgr.copy()
    detections: List[DetectionItem] = []
    category_counts: Dict[str, int] = {key: 0 for key in WASTE_CATEGORIES}

    for cls_id, score, xyxy in raw_boxes:
            raw_label = names.get(cls_id, str(cls_id))
            category_key, is_direct = normalize_waste_label(raw_label)

            if model_manager.mode == "pretrained_coco_mapped" and not is_direct:
                if raw_label.strip().lower() not in COCO_TO_WASTE:
                    continue

            info = WASTE_CATEGORIES[category_key]
            x1, y1, x2, y2 = xyxy
            color_bgr = _hex_to_bgr(info.hex_color)
            p1 = (max(0, int(x1)), max(0, int(y1)))
            p2 = (min(width - 1, int(x2)), min(height - 1, int(y2)))
            cv2.rectangle(annotated, p1, p2, color_bgr, 2)

            label_text = (
                f"{info.name} ({raw_label}) {score * 100:.0f}%"
                if raw_label.strip().lower() != category_key
                else f"{info.name} {score * 100:.0f}%"
            )
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            text_y = max(p1[1] - 8, th + 6)
            cv2.rectangle(
                annotated,
                (p1[0], text_y - th - 6),
                (p1[0] + tw + 10, text_y + 4),
                color_bgr,
                -1,
            )
            cv2.putText(
                annotated,
                label_text,
                (p1[0] + 5, text_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            category_counts[category_key] += 1
            detections.append(
                DetectionItem(
                    id=len(detections) + 1,
                    raw_label=raw_label,
                    category=category_key,
                    category_display=info.name,
                    confidence=round(score, 4),
                    bbox=[round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    bbox_norm=[
                        round(x1 / width, 4),
                        round(y1 / height, 4),
                        round(x2 / width, 4),
                        round(y2 / height, 4),
                    ],
                    bin_name=info.bin_name,
                    bin_color=info.bin_color,
                    hex_color=info.hex_color,
                    recyclable=info.recyclable,
                    disposal_tip=info.disposal_tip,
                )
            )

    if log_to_db and detections:
        store.log_batch([d.model_dump() for d in detections], source=source, inference_ms=inference_ms)

    return DetectResponse(
        model_mode=model_manager.mode,
        inference_ms=inference_ms,
        image_width=width,
        image_height=height,
        total_detections=len(detections),
        category_counts=category_counts,
        detections=detections,
        annotated_image=_encode_bgr_to_base64(annotated),
    )


@app.on_event("startup")
def startup_event() -> None:
    model_manager.load()


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    model_manager.load()
    history = store.get_history(limit=1)
    return {
        "status": "ok" if model_manager.model is not None else "degraded",
        "model_mode": model_manager.mode,
        "weights": model_manager.weights_label or None,
        "uptime_seconds": round(time.time() - model_manager.started_at, 1),
        "total_logged_items": history["summary"]["total_items"],
        "error": model_manager.load_error,
        "supported_categories": list(WASTE_CATEGORIES.keys()),
    }


@app.get("/api/classes")
def get_classes() -> Dict[str, Any]:
    return {
        "categories": [
            {
                "key": key,
                "name": info.name,
                "bin_name": info.bin_name,
                "bin_color": info.bin_color,
                "hex_color": info.hex_color,
                "recyclable": info.recyclable,
                "disposal_tip": info.disposal_tip,
            }
            for key, info in WASTE_CATEGORIES.items()
        ]
    }


@app.post("/api/detect", response_model=DetectResponse)
async def detect_waste(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.05, le=0.95),
    source: str = Query("upload"),
    log: bool = Query(True),
) -> DetectResponse:
    model_manager.load()
    if model_manager.model is None:
        raise HTTPException(
            status_code=503,
            detail=f"YOLO model unavailable: {model_manager.load_error or 'not loaded'}",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    img_bgr = _decode_upload_to_bgr(raw_bytes)
    return _run_inference(img_bgr, conf=conf, source=source, log_to_db=log)


@app.post("/api/detect/batch")
async def detect_waste_batch(
    files: List[UploadFile] = File(...),
    conf: float = Query(0.25, ge=0.05, le=0.95),
) -> Dict[str, Any]:
    model_manager.load()
    if model_manager.model is None:
        raise HTTPException(
            status_code=503,
            detail=f"YOLO model unavailable: {model_manager.load_error or 'not loaded'}",
        )

    results = []
    for f in files:
        raw_bytes = await f.read()
        if not raw_bytes:
            continue
        img_bgr = _decode_upload_to_bgr(raw_bytes)
        res = _run_inference(img_bgr, conf=conf, source=f"batch:{f.filename}", log_to_db=True)
        results.append({"filename": f.filename, **res.model_dump()})
    return {"processed": len(results), "results": results}


@app.get("/api/history")
def get_history(limit: int = Query(50, ge=1, le=500)) -> Dict[str, Any]:
    return store.get_history(limit=limit)


@app.delete("/api/history")
def clear_history() -> Dict[str, str]:
    store.clear()
    return {"status": "cleared"}


@app.get("/api/export/csv")
def export_history_csv() -> Response:
    csv_data = store.export_csv()
    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=waste_detection_audit.csv"},
    )


@app.get("/api/metrics")
def get_metrics() -> Dict[str, Any]:
    if METRICS_JSON_PATH.exists():
        try:
            with METRICS_JSON_PATH.open("r", encoding="utf-8") as f:
                data = json.load(f)
            data["source"] = "evaluated"
            return data
        except Exception:
            pass

    if TRAIN_RESULTS_CSV.exists():
        try:
            with TRAIN_RESULTS_CSV.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if rows:
                last = {k.strip(): v.strip() for k, v in rows[-1].items()}
                return {
                    "source": "training_csv",
                    "model": "YOLOv11",
                    "precision": round(float(last.get("metrics/precision(B)", 0.0)), 4),
                    "recall": round(float(last.get("metrics/recall(B)", 0.0)), 4),
                    "map50": round(float(last.get("metrics/mAP50(B)", 0.0)), 4),
                    "map50_95": round(float(last.get("metrics/mAP50-95(B)", 0.0)), 4),
                    "epochs_completed": int(float(last.get("epoch", 0))) + 1,
                    "per_class": [],
                }
        except Exception:
            pass

    return {
        "source": "not_evaluated_yet",
        "model": model_manager.weights_label or "Pretrained Waste YOLO",
        "precision": None,
        "recall": None,
        "map50": None,
        "map50_95": None,
        "message": "Run ml/evaluate.py on datasets/waste to record Precision, Recall, and mAP on your local split.",
        "per_class": [],
    }
