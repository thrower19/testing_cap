"""Mock bullpen execution: simulate pitches, process signals, and print ACWR risk."""

from __future__ import annotations

from data_generator import PitchDataGenerator
from database import WorkloadTracker
from dsp_pipeline import (
    add_acceleration_magnitude,
    add_semg_rms_envelope,
    bandpass_semg,
    lowpass_acceleration,
)
from feature_extractor import extract_pitch_features


def process_pitch(df):
    """Run the complete DSP chain on one synthetic pitch packet."""
    out = add_acceleration_magnitude(df)
    out = lowpass_acceleration(out)
    out = bandpass_semg(out)
    out = add_semg_rms_envelope(out)
    return out


def main() -> None:
    generator = PitchDataGenerator(seed=19)
    tracker = WorkloadTracker()

    try:
        session = generator.generate_bullpen_session(num_pitches=10)
        for index, (profile, raw_pitch) in enumerate(session, start=1):
            processed = process_pitch(raw_pitch)
            metrics = extract_pitch_features(processed)
            tracker.store_pitch_metrics(profile, metrics)
            print(
                f"Pitch {index:02d} [{profile}] "
                f"peak={metrics['peak_acc_g']:.2f}G "
                f"brace={metrics['bracing_percent_mvic']:.1f}%MVIC "
                f"load={metrics['unprotected_stress_load']:.2f}"
            )

        report = tracker.compute_uncoupled_acwr()
        acwr_value = report["acwr"]
        acwr_text = f"{acwr_value:.2f}" if acwr_value is not None else "N/A"

        print("\n=== Final ACWR Risk Report ===")
        print(f"Acute Mean Load:   {report['acute_mean']:.3f}")
        print(f"Chronic Mean Load: {report['chronic_mean']:.3f}")
        print(f"Uncoupled ACWR:    {acwr_text}")
        print(f"Risk Band:         {report['risk_band']}")
    finally:
        tracker.close()


if __name__ == "__main__":
    main()
