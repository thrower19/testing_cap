"""SQLite-backed workload persistence and uncoupled ACWR calculations."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from config import ACUTE_WINDOW_PITCHES, CHRONIC_WINDOW_PITCHES, DATABASE_PATH


@dataclass
class WorkloadTracker:
    """Store pitch-level stress metrics and compute workload risk ratios."""

    db_path: str = DATABASE_PATH

    def __post_init__(self) -> None:
        self.conn = sqlite3.connect(self.db_path)
        self._create_table()

    def _create_table(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pitch_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile TEXT NOT NULL,
                peak_acc_g REAL NOT NULL,
                bracing_percent_mvic REAL NOT NULL,
                unprotected_stress_load REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def store_pitch_metrics(self, profile: str, metrics: dict[str, float]) -> None:
        """Persist one pitch summary row for longitudinal workload tracking."""
        self.conn.execute(
            """
            INSERT INTO pitch_metrics (
                profile, peak_acc_g, bracing_percent_mvic, unprotected_stress_load, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                profile,
                float(metrics["peak_acc_g"]),
                float(metrics["bracing_percent_mvic"]),
                float(metrics["unprotected_stress_load"]),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        self.conn.commit()

    def _recent_loads(self, limit: int) -> list[float]:
        rows = self.conn.execute(
            """
            SELECT unprotected_stress_load
            FROM pitch_metrics
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [float(r[0]) for r in rows]

    def compute_uncoupled_acwr(
        self,
        acute_window: int = ACUTE_WINDOW_PITCHES,
        chronic_window: int = CHRONIC_WINDOW_PITCHES,
    ) -> dict[str, Any]:
        """Compute uncoupled ACWR = acute mean / chronic mean (chronic excludes acute set)."""
        loads = self._recent_loads(acute_window + chronic_window)
        acute = loads[:acute_window]
        chronic = loads[acute_window : acute_window + chronic_window]

        acute_mean = sum(acute) / len(acute) if acute else 0.0
        chronic_mean = sum(chronic) / len(chronic) if chronic else 0.0
        acwr = acute_mean / chronic_mean if chronic_mean > 0 else None

        if acwr is None:
            risk = "insufficient_data"
        elif acwr < 0.8:
            risk = "underloaded"
        elif acwr <= 1.3:
            risk = "optimal"
        else:
            risk = "elevated_risk"

        return {
            "acute_mean": acute_mean,
            "chronic_mean": chronic_mean,
            "acwr": acwr,
            "risk_band": risk,
            "sample_size": len(loads),
        }

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self.conn.close()
