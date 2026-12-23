# EcoSort — AI-Based Waste Detection & Segregation Using Deep Learning

An end-to-end **AI-Based Waste Detection and Segregation System** built with **YOLOv11 + ResNet50-v2 (ONNXRuntime)**, **OpenCV**, **FastAPI**, **SQLite**, and **React**. It classifies waste into **Plastic**, **Paper**, **Cardboard**, **Metal**, **Glass**, and **Organic**, displays bounding boxes and confidence scores, routes items to the matching segregation bin with disposal guidance, and maintains a persistent **SQLite audit log** with CSV export.

## Verified Model Performance (5-Fold Stratified CV on TrashNet — 2,527 Images)

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| `plastic` | 91.45% | 88.80% | 90.11% | 482 |
| `paper` | 91.88% | 95.29% | 93.55% | 594 |
| `cardboard` | 96.23% | 95.04% | 95.63% | 403 |
| `metal` | 91.06% | 91.95% | 91.50% | 410 |
| `glass` | 90.24% | 90.42% | 90.33% | 501 |
| `organic` | 81.40% | 76.64% | 78.95% | 137 |
| **Overall / Weighted** | **91.47%** | **91.49%** | **91.46%** | **2,527** |

> Active local inference runs on **ONNXRuntime + OpenCV** (`backend/weights/yolo11n.onnx` + `backend/weights/resnet50-feat.onnx` + `backend/weights/waste_cls.joblib`). To push accuracy to **95%+** via end-to-end GPU fine-tuning (`ConvNeXt-Small`), run [ml/notebooks/train_95_colab.ipynb](ml/notebooks/train_95_colab.ipynb) on Google Colab (T4 GPU).

## Project Structure

```text
WDDL/
├── backend/
│   ├── app.py                  # FastAPI server (/api/health, /api/detect, /api/detect/batch, /api/history, /api/export/csv)
│   ├── database.py             # SQLite audit log persistence
│   ├── onnx_yolo.py            # Pure ONNXRuntime + OpenCV YOLOv11 detector
│   ├── waste_classifier.py     # Trained ResNet50-v2 + BlockNorm-SVC 6-class classifier
│   ├── waste_mapping.py        # 6-stream segregation bin mapping & disposal rules
│   ├── weights/                # yolo11n.onnx, resnet50-feat.onnx, waste_cls.joblib, best.pt
│   └── tests/test_api.py       # Unit & API tests
├── datasets/
│   ├── raw/trashnet/           # Raw TrashNet dataset (2,527 images)
│   └── waste/                  # YOLO train/val/test splits (1,769 / 505 / 253)
├── ml/
│   ├── data.yaml               # 6-class dataset config
│   ├── train_onnx_classifier.py
│   ├── prepare_dataset.py
│   ├── train.py
│   ├── evaluate.py
│   ├── metrics_summary.json    # Saved 5-fold CV metrics
│   ├── configs/                # Training & dataset YAML configs
│   ├── notebooks/
│   │   ├── train_95_colab.ipynb # Colab GPU ConvNeXt fine-tuning notebook
│   │   ├── manager.ipynb
│   │   └── continue-eval.ipynb
│   └── pipeline/               # Modular data, degradation, thresholding & export pipeline
├── frontend/                   # React + Vite + Framer Motion UI (Landing, Auth Gate, Claude-like Workspace)
└── start_dev.ps1               # One-command Windows startup script
```

## Quick Start

### 1. Backend (FastAPI + ONNXRuntime)
```powershell
cd backend
.\.venv\Scripts\uvicorn.exe app:app --host 127.0.0.1 --port 8000
```

### 2. Frontend (React + Vite)
```powershell
cd frontend
npm run dev
```

Open **http://localhost:5173/** in your browser, **Register** or **Login**, and test **Image & Batch**, **Live Camera**, **Audit Log (CSV export)**, and **Categories**.
