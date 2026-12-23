"""SQLite persistence for industrial waste detection audit logs and analytics."""

from __future__ import annotations

import csv
import io
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


class DetectionStore:
    """Thread-safe SQLite store for waste detection events."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    raw_label TEXT NOT NULL,
                    category TEXT NOT NULL,
                    bin_name TEXT NOT NULL,
                    recyclable INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    inference_ms REAL NOT NULL
                )
                """
            )
            conn.commit()

    def log_batch(
        self,
        detections: List[Dict[str, Any]],
        source: str,
        inference_ms: float,
    ) -> None:
        if not detections:
            return
        now = datetime.now(timezone.utc).isoformat()
        rows = [
            (
                now,
                source,
                d["raw_label"],
                d["category"],
                d["bin_name"],
                1 if d["recyclable"] else 0,
                float(d["confidence"]),
                float(inference_ms),
            )
            for d in detections
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO detections (
                    created_at, source, raw_label, category,
                    bin_name, recyclable, confidence, inference_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()

    def get_history(self, limit: int = 50) -> Dict[str, Any]:
        with self._connect() as conn:
            items = [
                dict(row)
                for row in conn.execute(
                    "SELECT * FROM detections ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
            ]
            totals_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_items,
                    SUM(CASE WHEN recyclable = 1 THEN 1 ELSE 0 END) AS recyclable_items,
                    AVG(inference_ms) AS avg_inference_ms,
                    AVG(confidence) AS avg_confidence
                FROM detections
                """
            ).fetchone()
            cat_rows = conn.execute(
                "SELECT category, COUNT(*) AS count FROM detections GROUP BY category"
            ).fetchall()

        by_category = {r["category"]: r["count"] for r in cat_rows}
        total_items = int(totals_row["total_items"] or 0)
        recyclable_items = int(totals_row["recyclable_items"] or 0)
        recyclability_rate = (
            round((recyclable_items / total_items) * 100.0, 1) if total_items > 0 else 0.0
        )

        return {
            "summary": {
                "total_items": total_items,
                "recyclable_items": recyclable_items,
                "recyclability_rate": recyclability_rate,
                "avg_inference_ms": round(float(totals_row["avg_inference_ms"] or 0.0), 2),
                "avg_confidence": round(float(totals_row["avg_confidence"] or 0.0), 4),
                "by_category": by_category,
            },
            "items": items,
        }

    def export_csv(self) -> str:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, created_at, source, raw_label, category, bin_name, recyclable, confidence, inference_ms FROM detections ORDER BY id DESC"
            ).fetchall()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "id",
                "created_at",
                "source",
                "raw_label",
                "category",
                "bin_name",
                "recyclable",
                "confidence",
                "inference_ms",
            ]
        )
        for r in rows:
            writer.writerow(list(r))
        return buf.getvalue()

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM detections")
            conn.commit()
