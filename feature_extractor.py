"""Feature extraction for elbow-protective bracing and stress proxies."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config import EMD_LOOKBACK_MS, FS_HZ, MVIC_BASELINE_MV


def locate_peak_acceleration(df: pd.DataFrame) -> dict[str, float | int]:
    """Locate peak forearm acceleration and convert mG magnitude to Gs."""
    peak_idx = int(df["acc_mag_lpf"].idxmax())
    peak_mg = float(df.loc[peak_idx, "acc_mag_lpf"])
    return {
        "peak_idx": peak_idx,
        "peak_time_ms": float(df.loc[peak_idx, "timestamp_ms"]),
        "peak_acc_g": peak_mg / 1000.0,
    }


def pre_activation_bracing_percent(
    df: pd.DataFrame,
    peak_idx: int,
    fs: int = FS_HZ,
    lookback_ms: int = EMD_LOOKBACK_MS,
    mvic_baseline_mv: float = MVIC_BASELINE_MV,
) -> float:
    """Sample sEMG envelope 40 ms pre-peak to estimate protective bracing (%MVIC)."""
    lookback_samples = max(1, int(round((lookback_ms / 1000) * fs)))
    brace_idx = max(0, peak_idx - lookback_samples)
    brace_mv = float(df.loc[brace_idx, "semg_rms"])
    return max(0.0, (brace_mv / mvic_baseline_mv) * 100.0)


def unprotected_stress_load(peak_acc_g: float, bracing_percent_mvic: float) -> float:
    """Higher load occurs when high acceleration coincides with low protective bracing."""
    protection = float(np.clip(bracing_percent_mvic / 100.0, 0.0, 1.0))
    return peak_acc_g * (1.0 - protection)


def extract_pitch_features(df: pd.DataFrame) -> dict[str, Any]:
    """Extract clinically intuitive pitch metrics from processed channels."""
    peak = locate_peak_acceleration(df)
    bracing = pre_activation_bracing_percent(df, peak_idx=int(peak["peak_idx"]))
    stress = unprotected_stress_load(float(peak["peak_acc_g"]), bracing)
    return {
        "peak_acc_g": float(peak["peak_acc_g"]),
        "peak_time_ms": float(peak["peak_time_ms"]),
        "bracing_percent_mvic": float(bracing),
        "unprotected_stress_load": float(stress),
    }
