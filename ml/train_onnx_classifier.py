"""Train and evaluate a 6-class waste classifier using ResNet50-v2 ONNX embeddings (224x224 batched)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import joblib
import numpy as np
import onnxruntime as ort
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

CLASSES = ["plastic", "paper", "cardboard", "metal", "glass", "organic"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_resnet(img_bgr: np.ndarray) -> np.ndarray:
    resized = cv2.resize(img_bgr, (224, 224), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm = (rgb - MEAN) / STD
    return np.transpose(norm, (2, 0, 1))


def extract_color_edge(img_bgr: np.ndarray) -> np.ndarray:
    small = cv2.resize(img_bgr, (128, 128))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [4, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    hist = hist / (hist.sum() + 1e-6)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)
    edge_stats = np.array([mag.mean() / 255.0, mag.std() / 255.0], dtype=np.float32)
    return np.concatenate([hist, edge_stats]).astype(np.float32)


def load_split(
    session: ort.InferenceSession, dataset_dir: Path, split: str, batch_size: int = 32
) -> Tuple[np.ndarray, np.ndarray]:
    img_dir = dataset_dir / split / "images"
    lbl_dir = dataset_dir / split / "labels"
    inp_name = session.get_inputs()[0].name

    blobs_orig: List[np.ndarray] = []
    blobs_flip: List[np.ndarray] = []
    extra_feats: List[np.ndarray] = []
    labels: List[int] = []

    for img_path in sorted(img_dir.glob("*")):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        cls_id = int(lbl_path.read_text(encoding="utf-8").strip().split()[0])
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        blobs_orig.append(preprocess_resnet(img_bgr))
        blobs_flip.append(preprocess_resnet(cv2.flip(img_bgr, 1)))
        extra_feats.append(extract_color_edge(img_bgr))
        labels.append(cls_id)

    n = len(labels)
    deep_feats: List[np.ndarray] = []
    for i in range(0, n, batch_size):
        b0 = np.stack(blobs_orig[i : i + batch_size], axis=0)
        b1 = np.stack(blobs_flip[i : i + batch_size], axis=0)
        o0 = session.run(None, {inp_name: b0})[0]
        o1 = session.run(None, {inp_name: b1})[0]
        avg = 0.5 * (o0 + o1)
        norms = np.linalg.norm(avg, axis=1, keepdims=True) + 1e-8
        deep_feats.append(avg / norms)

    X_deep = np.vstack(deep_feats)
    X_extra = np.vstack(extra_feats)
    return np.hstack([X_deep, X_extra]).astype(np.float32), np.array(labels, dtype=np.int64)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    dataset_dir = root / "datasets" / "waste"
    onnx_path = root / "backend" / "weights" / "resnet50-feat.onnx"
    out_model = root / "backend" / "weights" / "waste_cls.joblib"
    out_metrics = root / "ml" / "metrics_summary.json"
    cache_path = root / "ml" / "cached_resnet50_features.npz"

    t0 = time.perf_counter()
    if cache_path.exists():
        data = np.load(cache_path)
        X_train, y_train = data["X_train"], data["y_train"]
        X_val, y_val = data["X_val"], data["y_val"]
        X_test, y_test = data["X_test"], data["y_test"]
    else:
        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        print("Extracting batched 2048-dim ResNet50-v2 ONNX TTA features...", flush=True)
        X_train, y_train = load_split(session, dataset_dir, "train")
        X_val, y_val = load_split(session, dataset_dir, "val")
        X_test, y_test = load_split(session, dataset_dir, "test")
        np.savez_compressed(
            cache_path, X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val, X_test=X_test, y_test=y_test
        )
    print(f"Shapes -> train: {X_train.shape}, val: {X_val.shape}, test: {X_test.shape}", flush=True)

    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.05))
    logreg2 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(512, 128), alpha=1e-2, max_iter=500, early_stopping=True, random_state=42),
    )
    svc = make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(kernel="rbf", C=3.0), cv=3))
    ensemble = VotingClassifier(
        estimators=[("mlp", mlp), ("logreg", logreg2), ("svc", svc)],
        voting="soft",
        weights=[2, 2, 2],
    )

    candidates = [
        ("LogReg(C=0.05)", logreg),
        ("LogReg(C=0.1)", logreg2),
        ("MLP(512,128)", mlp),
        ("SVC(RBF,C=3)", svc),
        ("Ensemble", ensemble),
    ]

    best_name = ""
    best_model = None
    best_val_acc = -1.0

    for name, clf in candidates:
        clf.fit(X_train, y_train)
        v_acc = accuracy_score(y_val, clf.predict(X_val))
        t_acc = accuracy_score(y_test, clf.predict(X_test))
        print(f"Model {name:16s} | val_acc={v_acc*100:.2f}% | test_acc={t_acc*100:.2f}%", flush=True)
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            best_name = name
            best_model = clf

    y_val_pred = best_model.predict(X_val)
    y_test_pred = best_model.predict(X_test)
    val_acc = accuracy_score(y_val, y_val_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_test_pred, average="weighted", zero_division=0)

    print(f"\nBest Model: {best_name}", flush=True)
    print(f"Val Accuracy : {val_acc*100:.2f}%", flush=True)
    print(f"Test Accuracy: {test_acc*100:.2f}%", flush=True)
    print(classification_report(y_test, y_test_pred, target_names=CLASSES, digits=4), flush=True)

    joblib.dump({"model": best_model, "classes": CLASSES, "model_name": best_name, "mode": "resnet50_v2"}, out_model)
    summary = {
        "model": f"ResNet50-v2 ONNX + {best_name}",
        "train_samples": int(len(y_train)),
        "val_samples": int(len(y_val)),
        "test_samples": int(len(y_test)),
        "val_accuracy": round(float(val_acc), 4),
        "test_accuracy": round(float(test_acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1), 4),
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    out_metrics.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved model to {out_model} and metrics to {out_metrics}", flush=True)


if __name__ == "__main__":
    main()
