"""Descriptive checks of the raw recordings that motivate the pipeline choices.

Usage: ``python -m src.exploration --protocol-dir data/raw/PAMAP2_Dataset/Protocol
--dev-subjects 101 102 103 104 106 107``
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

from src.data import (
    ACTIVITY_NAMES,
    IMU_LOCATIONS,
    MAX_CLOCK_STEP_S,
    SUBJECT_IDS,
    load_subject,
    split_segments,
)

NOMINAL_STEP_S = 0.01
STANDARD_GRAVITY = 9.80665
WINDOW_S = 5.0
STEP_S = 2.5
BAND_EDGES_HZ = [0.3, 1, 2.5, 5, 10, 12.5, 25, 50]
GAP_BINS_S = [0, 0.015, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, np.inf]


def missing_run_lengths(values: np.ndarray) -> np.ndarray:
    """Return the length, in samples, of every run of consecutive NaN values."""
    padded = np.concatenate([[False], np.isnan(values), [False]]).astype(int)
    changes = np.diff(padded)
    return np.flatnonzero(changes == -1) - np.flatnonzero(changes == 1)


def describe_clock(frame: pd.DataFrame, subject_id: int) -> dict:
    """Summarise the regularity of the common clock."""
    steps = np.diff(frame["timestamp"].to_numpy())
    return {
        "subject": subject_id,
        "rows": len(frame),
        "median_step_s": np.median(steps),
        "min_step_s": steps.min(),
        "max_step_s": steps.max(),
        "irregular_steps": int((np.abs(steps - NOMINAL_STEP_S) > NOMINAL_STEP_S / 2).sum()),
    }


def describe_segments(frame: pd.DataFrame, subject_id: int) -> tuple[list, list, list, list]:
    """Collect durations, missing runs, heart-rate intervals and saturation."""
    durations, gaps, heart_rate_steps, saturation = [], [], [], []
    for segment in split_segments(frame, subject_id, max_time_step_s=MAX_CLOCK_STEP_S):
        data = segment.frame
        activity = ACTIVITY_NAMES[segment.activity_id]
        key = {"subject": subject_id, "activity": activity}
        durations.append({**key, "duration_s": len(data) * NOMINAL_STEP_S})

        for location in IMU_LOCATIONS:
            for sensor in ("acc16", "acc6", "gyro", "mag"):
                runs = missing_run_lengths(data[f"{location}_{sensor}_x"].to_numpy())
                gaps += [
                    {**key, "sensor": f"{location}_{sensor}", "gap_s": run * NOMINAL_STEP_S}
                    for run in runs
                ]
            for sensor, range_g in (("acc6", 6), ("acc16", 16)):
                peak = data[[f"{location}_{sensor}_{axis}" for axis in "xyz"]].abs().max(axis=1)
                saturation.append(
                    {
                        **key,
                        "sensor": f"{location}_{sensor}",
                        "samples": int(peak.notna().sum()),
                        # 1 % margin: per-axis calibration shifts the clipping level.
                        "at_limit": int((peak >= 0.99 * range_g * STANDARD_GRAVITY).sum()),
                    }
                )

        heart_rate_times = data.loc[data["heart_rate"].notna(), "timestamp"].to_numpy()
        heart_rate_steps += [{**key, "step_s": step} for step in np.diff(heart_rate_times)]
    return durations, gaps, heart_rate_steps, saturation


def describe_windows(frame: pd.DataFrame, subject_id: int) -> list[dict]:
    """Count reference windows and those with a missing sample in any kept IMU channel."""
    columns = [f"{loc}_{sensor}_x" for loc in IMU_LOCATIONS for sensor in ("acc16", "gyro")]
    window, step = round(WINDOW_S / NOMINAL_STEP_S), round(STEP_S / NOMINAL_STEP_S)
    rows = []
    for segment in split_segments(frame, subject_id, max_time_step_s=MAX_CLOCK_STEP_S):
        is_missing = segment.frame[columns].isna().any(axis=1).to_numpy()
        starts = range(0, len(is_missing) - window + 1, step)
        rows.append(
            {
                "subject": subject_id,
                "activity": ACTIVITY_NAMES[segment.activity_id],
                "windows": len(starts),
                "incomplete": sum(is_missing[start : start + window].any() for start in starts),
            }
        )
    return rows


def describe_spectrum(frame: pd.DataFrame, subject_id: int) -> list[dict]:
    """Share of the acceleration variance above 0.3 Hz that falls in each band."""
    rows = []
    for segment in split_segments(frame, subject_id, max_time_step_s=MAX_CLOCK_STEP_S):
        if len(segment.frame) * NOMINAL_STEP_S < WINDOW_S:
            continue
        for location in IMU_LOCATIONS:
            columns = [f"{location}_acc16_{axis}" for axis in "xyz"]
            signal = segment.frame[columns].interpolate(limit_direction="both").to_numpy()
            frequency, density = welch(signal, fs=1 / NOMINAL_STEP_S, nperseg=500, axis=0)
            power = density.sum(axis=1)
            total = power[frequency >= BAND_EDGES_HZ[0]].sum()
            row = {
                "subject": subject_id,
                "activity": ACTIVITY_NAMES[segment.activity_id],
                "location": location,
                "rms_ms2": np.sqrt(total * (frequency[1] - frequency[0])),
            }
            for edge in BAND_EDGES_HZ[1:-1]:
                row[f"percent_above_{edge}hz"] = 100 * power[frequency > edge].sum() / total
            rows.append(row)
    return rows


def variance_shares(segment_means: pd.DataFrame, channels: list[str]) -> pd.DataFrame:
    """Share of between-segment variance explained by the subject and by the activity."""
    rows = []
    for channel in channels:
        values = segment_means[channel]
        total = ((values - values.mean()) ** 2).sum()
        row = {"channel": channel}
        for factor in ("subject", "activity"):
            fitted = values.groupby(segment_means[factor]).transform("mean")
            row[f"{factor}_share"] = ((fitted - values.mean()) ** 2).sum() / total
        row["correlation_with_time"] = values.corr(segment_means["mid_time_s"])
        rows.append(row)
    return pd.DataFrame(rows)


def explore_development(protocol_dir: Path, output_dir: Path, subject_ids: list[int]) -> None:
    """Write the signal-content tables, computed on development subjects only."""
    channels = ["heart_rate"] + [
        f"{location}_{name}"
        for location in IMU_LOCATIONS
        for name in ("temperature", "acc16_x", "acc16_y", "acc16_z", "mag_x", "mag_y", "mag_z")
    ]
    spectrum, segment_means = [], []
    for subject_id in subject_ids:
        frame = load_subject(protocol_dir, subject_id)
        spectrum += describe_spectrum(frame, subject_id)
        for segment in split_segments(frame, subject_id, max_time_step_s=MAX_CLOCK_STEP_S):
            means = segment.frame[channels].mean().to_dict()
            means["mid_time_s"] = segment.frame["timestamp"].mean() - frame["timestamp"].iloc[0]
            means |= {"subject": subject_id, "activity": ACTIVITY_NAMES[segment.activity_id]}
            segment_means.append(means)

    output_dir.mkdir(parents=True, exist_ok=True)
    spectrum_table = pd.DataFrame(spectrum).drop(columns="subject")
    spectrum_table.groupby(["location", "activity"]).mean().round(2).to_csv(
        output_dir / "spectral_content_dev.csv"
    )
    mean_table = pd.DataFrame(segment_means)
    variance_shares(mean_table, channels).round(3).to_csv(
        output_dir / "variance_shares_dev.csv", index=False
    )
    mean_table.pivot_table(index="activity", columns="subject", values="heart_rate").round(
        1
    ).to_csv(output_dir / "heart_rate_by_activity_dev.csv")


def explore(protocol_dir: Path, output_dir: Path) -> None:
    """Write the data-quality tables for all subjects to ``output_dir``."""
    clocks, windows, durations, gaps, heart_rate_steps, saturation = [], [], [], [], [], []
    for subject_id in SUBJECT_IDS:
        frame = load_subject(protocol_dir, subject_id)
        clocks.append(describe_clock(frame, subject_id))
        windows += describe_windows(frame, subject_id)
        parts = describe_segments(frame, subject_id)
        for collected, part in zip((durations, gaps, heart_rate_steps, saturation), parts):
            collected += part

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(clocks).to_csv(output_dir / "clock.csv", index=False)

    pd.DataFrame(windows).groupby(["subject", "activity"]).sum().to_csv(
        output_dir / "windows.csv"
    )

    duration_table = pd.DataFrame(durations).pivot_table(
        index="subject", columns="activity", values="duration_s", aggfunc="sum", fill_value=0
    )
    duration_table[list(ACTIVITY_NAMES.values())].round(1).to_csv(
        output_dir / "duration_by_subject_activity.csv"
    )

    gap_frame = pd.DataFrame(gaps)
    gap_frame["bin"] = pd.cut(gap_frame["gap_s"], GAP_BINS_S).astype(str)
    gap_summary = gap_frame.groupby("sensor")["gap_s"].describe(percentiles=[0.5, 0.95, 0.99])
    gap_summary.join(gap_frame.groupby("sensor")["gap_s"].sum().rename("total_s")).to_csv(
        output_dir / "gap_summary.csv"
    )
    pd.crosstab(gap_frame["sensor"], gap_frame["bin"]).to_csv(output_dir / "gap_histogram.csv")
    gap_frame.nlargest(30, "gap_s").to_csv(output_dir / "longest_gaps.csv", index=False)

    pd.DataFrame(heart_rate_steps).groupby("subject")["step_s"].describe(
        percentiles=[0.5, 0.95, 0.99]
    ).to_csv(output_dir / "heart_rate_steps.csv")

    saturation_table = (
        pd.DataFrame(saturation).groupby(["sensor", "activity"])[["samples", "at_limit"]].sum()
    )
    saturation_table["percent"] = 100 * saturation_table["at_limit"] / saturation_table["samples"]
    saturation_table.to_csv(output_dir / "accelerometer_saturation.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/exploration"))
    parser.add_argument("--dev-subjects", type=int, nargs="+", required=True)
    arguments = parser.parse_args()
    explore(arguments.protocol_dir, arguments.output_dir)
    explore_development(arguments.protocol_dir, arguments.output_dir, arguments.dev_subjects)
