"""Train a YOLOv11 waste detection model on the 6-class waste dataset."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    default_data = project_root / "ml" / "data.yaml"
    weights_dir = project_root / "backend" / "weights"

    parser = argparse.ArgumentParser(description="Train YOLOv11 for Waste Detection")
    parser.add_argument("--model", default="yolo11n.pt", help="Base YOLOv11 weights (yolo11n.pt, yolo11s.pt, etc.)")
    parser.add_argument("--data", type=Path, default=default_data, help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", default="", help="Device ('0', 'cpu', or '' for auto)")
    args = parser.parse_args()

    model = YOLO(args.model)
    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device or None,
        project=str(project_root / "runs" / "detect"),
        name="waste_yolo11",
        exist_ok=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if best_pt.exists():
        weights_dir.mkdir(parents=True, exist_ok=True)
        target = weights_dir / "best.pt"
        shutil.copy2(best_pt, target)
        print(f"Copied best weights to {target}")


if __name__ == "__main__":
    main()
