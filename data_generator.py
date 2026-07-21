"""Synthetic pitch packet generation for sEMG + forearm IMU development."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from config import FS_HZ, N_SAMPLES, PITCH_DURATION_MS

PitchProfile = Literal["safe", "fatigued"]


@dataclass
class PitchDataGenerator:
    """Generate biomechanics-inspired synthetic pitches.

    Safe pitchers are modeled with earlier/larger flexor-pronator activation,
    while fatigued pitchers are modeled with delayed and lower-amplitude bracing.
    """

    fs_hz: int = FS_HZ
    duration_ms: int = PITCH_DURATION_MS
    seed: int | None = None

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.n_samples = N_SAMPLES

    def generate_pitch(self, profile: PitchProfile = "safe") -> pd.DataFrame:
        """Create one 2-second pitch packet sampled at 100 Hz."""
        t_ms = np.arange(self.n_samples) * (1000 / self.fs_hz)

        semg_noise = self.rng.uniform(0, 50, self.n_samples)
        if profile == "safe":
            semg_center_ms, semg_amp_mv = 1120.0, 820.0
        else:
            semg_center_ms, semg_amp_mv = 1180.0, 560.0

        semg_burst = semg_amp_mv * np.exp(-0.5 * ((t_ms - semg_center_ms) / 55.0) ** 2)
        semg_raw = np.clip(semg_noise + semg_burst, 0.0, 950.0)

        acc_spike = 24000.0 * np.exp(-0.5 * ((t_ms - 1200.0) / 35.0) ** 2)
        acc_x = self.rng.normal(0, 700, self.n_samples) + 0.9 * acc_spike
        acc_y = self.rng.normal(0, 650, self.n_samples) + 0.5 * acc_spike
        acc_z = self.rng.normal(0, 600, self.n_samples) + 0.35 * acc_spike

        gyro_spike = 2600.0 * np.exp(-0.5 * ((t_ms - 1200.0) / 45.0) ** 2)
        gyro_x = self.rng.normal(0, 120, self.n_samples) + 0.7 * gyro_spike
        gyro_y = self.rng.normal(0, 120, self.n_samples) + 0.55 * gyro_spike
        gyro_z = self.rng.normal(0, 120, self.n_samples) + 0.4 * gyro_spike

        return pd.DataFrame(
            {
                "timestamp_ms": t_ms,
                "semg_raw": semg_raw,
                "acc_x": acc_x,
                "acc_y": acc_y,
                "acc_z": acc_z,
                "gyro_x": gyro_x,
                "gyro_y": gyro_y,
                "gyro_z": gyro_z,
            }
        )

    def generate_bullpen_session(self, num_pitches: int = 10) -> list[tuple[str, pd.DataFrame]]:
        """Generate a bullpen session with mixed safe/fatigued pitch states."""
        session: list[tuple[str, pd.DataFrame]] = []
        for idx in range(num_pitches):
            profile: PitchProfile = "fatigued" if idx >= max(1, num_pitches // 2) else "safe"
            session.append((profile, self.generate_pitch(profile=profile)))
        return session
