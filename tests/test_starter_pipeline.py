import os
import tempfile
import unittest

from data_generator import PitchDataGenerator
from database import WorkloadTracker
from dsp_pipeline import (
    add_acceleration_magnitude,
    add_semg_rms_envelope,
    bandpass_semg,
    lowpass_acceleration,
)
from feature_extractor import extract_pitch_features


class StarterPipelineTests(unittest.TestCase):
    def test_generator_packet_shape_and_spikes(self):
        df = PitchDataGenerator(seed=1).generate_pitch(profile="safe")
        self.assertEqual(len(df), 200)
        self.assertGreaterEqual(df["semg_raw"].max(), 500.0)
        self.assertGreater(df[["acc_x", "acc_y", "acc_z"]].max().max(), 20000.0)

    def test_dsp_and_feature_extraction(self):
        df = PitchDataGenerator(seed=7).generate_pitch(profile="fatigued")
        df = add_acceleration_magnitude(df)
        df = lowpass_acceleration(df)
        df = bandpass_semg(df)
        df = add_semg_rms_envelope(df)
        features = extract_pitch_features(df)

        self.assertIn("acc_mag_lpf", df.columns)
        self.assertIn("semg_rms", df.columns)
        self.assertGreater(features["peak_acc_g"], 10.0)
        self.assertGreaterEqual(features["bracing_percent_mvic"], 0.0)
        self.assertGreater(features["unprotected_stress_load"], 0.0)

    def test_workload_tracker_acwr(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "workload.sqlite3")
            tracker = WorkloadTracker(db_path=db_path)
            try:
                for idx in range(15):
                    tracker.store_pitch_metrics(
                        profile="safe",
                        metrics={
                            "peak_acc_g": 22.0,
                            "bracing_percent_mvic": 60.0,
                            "unprotected_stress_load": float(10 + idx),
                        },
                    )
                report = tracker.compute_uncoupled_acwr(acute_window=3, chronic_window=10)
                self.assertIsNotNone(report["acwr"])
                self.assertGreater(report["acwr"], 0.0)
            finally:
                tracker.close()


if __name__ == "__main__":
    unittest.main()
