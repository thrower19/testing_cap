"""DSP transforms for forearm IMU and flexor-pronator sEMG channels."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

from config import (
    ACC_LOWPASS_CUTOFF_HZ,
    FILTER_ORDER,
    FS_HZ,
    SEMG_BANDPASS_HIGH_HZ,
    SEMG_BANDPASS_LOW_HZ,
    SEMG_RMS_WINDOW_MS,
)


def _safe_filtfilt(b: np.ndarray, a: np.ndarray, data: np.ndarray) -> np.ndarray:
    """Apply filtfilt with graceful fallback for short signals."""
    min_len = max(len(a), len(b)) * 3
    if data.size <= min_len:
        return data.copy()
    return filtfilt(b, a, data)


def add_acceleration_magnitude(df: pd.DataFrame) -> pd.DataFrame:
    """Compute 3D Euclidean acceleration magnitude from x/y/z IMU axes."""
    out = df.copy()
    out["acc_mag"] = np.sqrt(out["acc_x"] ** 2 + out["acc_y"] ** 2 + out["acc_z"] ** 2)
    return out


def lowpass_acceleration(df: pd.DataFrame, fs: int = FS_HZ) -> pd.DataFrame:
    """Low-pass acceleration magnitude at 10 Hz to suppress high-frequency noise."""
    out = df.copy()
    b, a = butter(FILTER_ORDER, ACC_LOWPASS_CUTOFF_HZ / (0.5 * fs), btype="low")
    out["acc_mag_lpf"] = _safe_filtfilt(b, a, out["acc_mag"].to_numpy())
    return out


def bandpass_semg(df: pd.DataFrame, fs: int = FS_HZ) -> pd.DataFrame:
    """Band-pass raw sEMG (20-45 Hz) to isolate muscle activation content."""
    out = df.copy()
    b, a = butter(
        FILTER_ORDER,
        [SEMG_BANDPASS_LOW_HZ / (0.5 * fs), SEMG_BANDPASS_HIGH_HZ / (0.5 * fs)],
        btype="band",
    )
    out["semg_filtered"] = _safe_filtfilt(b, a, out["semg_raw"].to_numpy())
    return out


def add_semg_rms_envelope(df: pd.DataFrame, fs: int = FS_HZ) -> pd.DataFrame:
    """Create a 50 ms rolling RMS envelope as a bracing-intensity proxy."""
    out = df.copy()
    window_samples = max(1, int(round((SEMG_RMS_WINDOW_MS / 1000) * fs)))
    semg_sq = out["semg_filtered"].pow(2)
    out["semg_rms"] = np.sqrt(semg_sq.rolling(window=window_samples, min_periods=1).mean())
    return out
