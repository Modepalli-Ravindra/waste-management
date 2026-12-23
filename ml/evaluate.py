"""Evaluate the trained YOLOv11 waste detection model (Precision, Recall, mAP)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    default_weights = project_root / "backend" / "weights" / "best.pt"
    default_data = project_root / "ml" / "data.yaml"
    output_json = project_root / "ml" / "metrics_summary.json"

    parser = argparse.ArgumentParser(description="Evaluate YOLOv11 Waste Detection Model")
    parser.add_argument("--weights", type=Path, default=default_weights, help="Trained .pt weights path")
    parser.add_argument("--data", type=Path, default=default_data, help="Path to data.yaml")
    parser.add_argument("--split", default="val", choices=["val", "test"], help="Dataset split to evaluate")
    parser.add_argument("--imgsz", type=int, default=640, help="Evaluation image size")
    args = parser.parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(
            f"Weights not found at {args.weights}. Run ml/train.py first or pass --weights."
        )

    model = YOLO(str(args.weights))
    metrics = model.val(data=str(args.data), split=args.split, imgsz=args.imgsz)

    box = metrics.box
    per_class = []
    names = model.names or {}
    for idx, cls_idx in enumerate(box.ap_class_index):
        per_class.append(
            {
                "class_id": int(cls_idx),
                "name": names.get(int(cls_idx), str(cls_idx)),
                "precision": round(float(box.p[idx]), 4),
                "recall": round(float(box.r[idx]), 4),
                "map50": round(float(box.ap50[idx]), 4),
                "map50_95": round(float(box.ap[idx]), 4),
            }
        )

    summary = {
        "model": str(args.weights.name),
        "split": args.split,
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "per_class": per_class,
    }

    output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved evaluation metrics to {output_json}")


if __name__ == "__main__":
    main()
