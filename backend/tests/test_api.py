"""Unit and integration tests for EcoSort AI backend components."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app import app  # noqa: E402
from database import DetectionStore  # noqa: E402
from waste_mapping import normalize_waste_label  # noqa: E402


def test_normalize_waste_label_mapping() -> None:
    assert normalize_waste_label("plastic") == ("plastic", True)
    assert normalize_waste_label("biological") == ("organic", True)
    assert normalize_waste_label("brown-glass") == ("glass", True)
    assert normalize_waste_label("bottle") == ("plastic", False)


def test_detection_store_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    store = DetectionStore(db_path)
    store.log_batch(
        [
            {
                "raw_label": "plastic",
                "category": "plastic",
                "bin_name": "Blue Bin (Recyclable Plastics)",
                "recyclable": True,
                "confidence": 0.91,
            }
        ],
        source="pytest",
        inference_ms=14.2,
    )
    history = store.get_history(limit=10)
    assert history["summary"]["total_items"] == 1
    assert history["summary"]["recyclability_rate"] == 100.0
    assert "plastic" in store.export_csv()
    store.clear()
    assert store.get_history(limit=10)["summary"]["total_items"] == 0


def test_api_classes_and_history() -> None:
    client = TestClient(app)
    res_classes = client.get("/api/classes")
    assert res_classes.status_code == 200
    keys = {c["key"] for c in res_classes.json()["categories"]}
    assert keys == {"plastic", "paper", "cardboard", "metal", "glass", "organic"}

    res_metrics = client.get("/api/metrics")
    assert res_metrics.status_code == 200
