"""Prepare and validate a YOLO-format waste detection dataset.

Supports:
1. Validating an existing YOLO dataset (train/val/test)
2. Converting a classification-folder dataset (like TrashNet) into YOLO detection
   format with full-image bounding boxes for quick prototyping.
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

CLASSES = ["plastic", "paper", "cardboard", "metal", "glass", "organic"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def convert_classification_dir(
    source_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> None:
    """Convert class-subfolders (e.g. TrashNet) into YOLO train/val/test splits."""
    rng = random.Random(seed)
    samples: list[tuple[Path, int]] = []

    for class_dir in source_dir.iterdir():
        if not class_dir.is_dir():
            continue
        cls_name = class_dir.name.strip().lower()
        # Map common TrashNet 'trash' folder to 'organic' or skip if unknown
        if cls_name == "trash":
            cls_name = "organic"
        if cls_name not in CLASS_TO_ID:
            print(f"[skip] Unknown class folder: {class_dir.name}")
            continue
        cls_id = CLASS_TO_ID[cls_name]
        for img_path in class_dir.rglob("*"):
            if img_path.suffix.lower() in IMAGE_EXTS:
                samples.append((img_path, cls_id))

    if not samples:
        raise FileNotFoundError(f"No images found in {source_dir}")

    rng.shuffle(samples)
    n_total = len(samples)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    splits = {
        "train": samples[:n_train],
        "val": samples[n_train : n_train + n_val],
        "test": samples[n_train + n_val :],
    }

    for split_name, items in splits.items():
        img_out = output_dir / split_name / "images"
        lbl_out = output_dir / split_name / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for idx, (src_img, cls_id) in enumerate(items):
            dst_name = f"{split_name}_{idx:05d}{src_img.suffix.lower()}"
            shutil.copy2(src_img, img_out / dst_name)
            # Full-frame bounding box: class_id x_center y_center width height
            label_path = lbl_out / f"{Path(dst_name).stem}.txt"
            label_path.write_text(f"{cls_id} 0.500000 0.500000 0.900000 0.900000\n", encoding="utf-8")

    print(
        f"Prepared {n_total} images -> "
        f"train: {len(splits['train'])}, val: {len(splits['val'])}, test: {len(splits['test'])}"
    )


def validate_yolo_dataset(dataset_dir: Path) -> None:
    """Verify YOLO train/val/test directory structure and label counts."""
    for split in ("train", "val", "test"):
        img_dir = dataset_dir / split / "images"
        lbl_dir = dataset_dir / split / "labels"
        imgs = list(img_dir.glob("*")) if img_dir.exists() else []
        lbls = list(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []
        print(f"[{split}] images={len(imgs)}, labels={len(lbls)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare waste dataset for YOLOv11")
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Optional classification-folder dataset path (e.g. TrashNet dataset-resized)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "datasets" / "waste",
        help="Target YOLO dataset directory",
    )
    args = parser.parse_args()

    if args.source is not None:
        convert_classification_dir(args.source, args.output)
    validate_yolo_dataset(args.output)


if __name__ == "__main__":
    main()
