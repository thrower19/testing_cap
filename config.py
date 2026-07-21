"""Central configuration for synthetic pitching biomechanics processing."""

from __future__ import annotations

FS_HZ: int = 100
PITCH_DURATION_MS: int = 2000
N_SAMPLES: int = int((PITCH_DURATION_MS / 1000) * FS_HZ)

FILTER_ORDER: int = 2
ACC_LOWPASS_CUTOFF_HZ: float = 10.0
SEMG_BANDPASS_LOW_HZ: float = 20.0
SEMG_BANDPASS_HIGH_HZ: float = 45.0
SEMG_RMS_WINDOW_MS: int = 50

EMD_LOOKBACK_MS: int = 40
MVIC_BASELINE_MV: float = 1000.0

DATABASE_PATH: str = "pitch_workload.db"
ACUTE_WINDOW_PITCHES: int = 3
CHRONIC_WINDOW_PITCHES: int = 10
