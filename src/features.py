"""Fixed-duration windows and features expressed in physical units."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from src.data import IMU_LOCATIONS, Recording
from src.preprocessing import (
    RAW_RATE_HZ,
    align_heart_rate,
    apply_filter,
    butterworth,
    downsample,
    fill_gaps,
    upsample,
)


@dataclass(frozen=True)
class PipelineSettings:
    """All choices that turn a recording into feature rows."""

    rate_hz: int
    window_s: float
    step_s: float
    imputation: str
    max_gap_s: float
    anti_aliasing: dict
    heart_rate_alignment: str | None
    band_edges_hz: tuple
    filter_spec: dict | None = None
    gravity_split: dict | None = None
    upsample_to_hz: int | None = None

    @classmethod
    def from_config(cls, config: dict) -> "PipelineSettings":
        """Build the reference settings from the configuration file."""
        reference = config["reference"]
        return cls(
            rate_hz=reference["sampling_rate_hz"],
            window_s=reference["window_s"],
            step_s=reference["step_s"],
            imputation=reference["imputation"]["method"],
            max_gap_s=reference["imputation"]["max_gap_s"],
            anti_aliasing=reference["anti_aliasing"],
            heart_rate_alignment=reference["heart_rate_alignment"],
            band_edges_hz=tuple(config["features"]["band_edges_hz"]),
        )

    def with_changes(self, **changes) -> "PipelineSettings":
        """Return a copy that differs only by ``changes``."""
        return replace(self, **changes)


@dataclass
class FeatureSet:
    """Feature matrix with the subject, activity and position of each window."""

    X: pd.DataFrame
    windows: pd.DataFrame = field(repr=False)

    @property
    def y(self) -> np.ndarray:
        return self.windows["activity"].to_numpy()

    @property
    def subjects(self) -> np.ndarray:
        return self.windows["subject"].to_numpy()


def window_starts(n_raw_samples: int, window_s: float, step_s: float) -> np.ndarray:
    """Window start times in seconds, derived from the 100 Hz length.

    They do not depend on the sampling rate, so conditions stay paired.
    """
    last_start = n_raw_samples / RAW_RATE_HZ - window_s
    if last_start < 0:
        return np.empty(0)
    return np.arange(int(np.floor(last_start / step_s + 1e-9)) + 1) * step_s


def cut_windows(
    signal: np.ndarray, starts_s: np.ndarray, rate_hz: int, window_s: float
) -> np.ndarray:
    """Stack the samples in [start, start + window) for every window.

    Returns an array of shape (windows, samples, channels).
    """
    first = np.ceil(starts_s * rate_hz - 1e-9).astype(int)
    offsets = np.arange(round(window_s * rate_hz))
    return signal[first[:, None] + offsets[None, :]]


def feature_names(band_edges_hz: tuple, use_heart_rate: bool) -> list[str]:
    """Names of the feature columns, in order."""
    names = []
    for location in IMU_LOCATIONS:
        names += [f"{location}_acc_mean_{axis}" for axis in "xyz"]
        names += [f"{location}_acc_std_{axis}" for axis in "xyz"]
        names += [f"{location}_gyro_mean", f"{location}_gyro_std"]
        names += [f"{location}_acc_dominant_hz", f"{location}_acc_crossings_per_s"]
        names += [
            f"{location}_acc_rms_{low:g}_{high:g}hz"
            for low, high in zip(band_edges_hz[:-1], band_edges_hz[1:])
        ]
    return names + (["heart_rate_mean"] if use_heart_rate else [])


def location_features(
    acceleration: np.ndarray,
    angular_rate: np.ndarray,
    gravity: np.ndarray,
    rate_hz: int,
    band_edges_hz: tuple,
) -> np.ndarray:
    """Compute the 10 + number-of-bands features of one IMU location.

    Args:
        acceleration: windows of shape (windows, samples, 3), in m/s^2.
        angular_rate: windows of shape (windows, samples, 3), in rad/s.
        gravity: windows whose mean describes posture; usually ``acceleration``.
    """
    n_samples = acceleration.shape[1]
    gyro_magnitude = np.linalg.norm(angular_rate, axis=2)
    magnitude = np.linalg.norm(acceleration, axis=2)
    is_above = magnitude > magnitude.mean(axis=1, keepdims=True)
    duration_s = n_samples / rate_hz
    crossings = (np.diff(is_above, axis=1) != 0).sum(axis=1) / duration_s

    taper = np.hanning(n_samples + 1)[:-1]
    centred = acceleration - acceleration.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(centred * taper[None, :, None], axis=1)
    # Scaled so that the bins sum to the variance at any sampling rate.
    power = 2 * (np.abs(spectrum) ** 2).sum(axis=2) / (n_samples * (taper**2).sum())
    frequency = np.fft.rfftfreq(n_samples, 1 / rate_hz)
    below_nyquist = frequency < rate_hz / 2 - 1e-9

    usable = below_nyquist & (frequency >= band_edges_hz[0])
    dominant = frequency[usable][power[:, usable].argmax(axis=1)]
    bands = []
    for low, high in zip(band_edges_hz[:-1], band_edges_hz[1:]):
        # An empty selection gives 0: a band above Nyquist is unobservable.
        in_band = below_nyquist & (frequency >= low - 1e-9) & (frequency < high - 1e-9)
        bands.append(np.sqrt(power[:, in_band].sum(axis=1)))

    return np.column_stack(
        [
            gravity.mean(axis=1),
            acceleration.std(axis=1),
            gyro_magnitude.mean(axis=1),
            gyro_magnitude.std(axis=1),
            dominant,
            crossings,
            *bands,
        ]
    )


def heart_rate_feature(
    recording: Recording, starts_s: np.ndarray, settings: PipelineSettings
) -> np.ndarray:
    """Mean heart rate of each window under the chosen alignment."""
    origin = recording.times[0]
    if settings.heart_rate_alignment == "window_statistics":
        relative = recording.heart_rate_times - origin
        return np.array(
            [
                recording.heart_rate[
                    (relative >= start - 1e-6) & (relative < start + settings.window_s - 1e-6)
                ].mean()
                for start in starts_s
            ]
        )
    grid = recording.times[:: RAW_RATE_HZ // settings.rate_hz]
    aligned = align_heart_rate(
        recording.heart_rate_times, recording.heart_rate, grid, settings.heart_rate_alignment
    )
    windows = cut_windows(aligned[:, None], starts_s, settings.rate_hz, settings.window_s)
    return np.nanmean(windows[:, :, 0], axis=1)


def recording_features(recording: Recording, settings: PipelineSettings) -> np.ndarray:
    """Run the full signal pipeline on one segment and return its feature rows.

    Windows that still contain a missing inertial sample give a row of NaN.
    """
    starts_s = window_starts(len(recording.times), settings.window_s, settings.step_s)
    if len(starts_s) == 0:
        return np.empty((0, 0))

    imu = fill_gaps(recording.imu, settings.imputation, settings.max_gap_s)
    is_incomplete = np.isnan(imu).any(axis=1)
    if is_incomplete.any():
        # Filters would spread NaN; the affected windows are discarded below.
        imu = fill_gaps(imu, "linear", np.inf)
    imu = apply_filter(imu, settings.filter_spec)
    gravity = imu
    if settings.gravity_split is not None:
        split = settings.gravity_split
        gravity = butterworth(
            imu, split["cutoff_hz"], split["order"], zero_phase=split["zero_phase"]
        )
        is_acceleration = np.arange(imu.shape[1]) % 6 < 3
        imu = np.where(is_acceleration, imu - gravity, imu)

    signals = [downsample(part, settings.rate_hz, settings.anti_aliasing) for part in (imu, gravity)]
    rate_hz = settings.rate_hz
    if settings.upsample_to_hz is not None:
        signals = [upsample(part, rate_hz, settings.upsample_to_hz) for part in signals]
        rate_hz = settings.upsample_to_hz
    imu_windows, gravity_windows = (
        cut_windows(part, starts_s, rate_hz, settings.window_s) for part in signals
    )

    columns = [
        location_features(
            imu_windows[:, :, 6 * index : 6 * index + 3],
            imu_windows[:, :, 6 * index + 3 : 6 * index + 6],
            gravity_windows[:, :, 6 * index : 6 * index + 3],
            rate_hz,
            settings.band_edges_hz,
        )
        for index in range(len(IMU_LOCATIONS))
    ]
    if settings.heart_rate_alignment is not None:
        columns.append(heart_rate_feature(recording, starts_s, settings)[:, None])
    rows = np.hstack(columns)

    raw_windows = cut_windows(is_incomplete[:, None], starts_s, RAW_RATE_HZ, settings.window_s)
    rows[raw_windows.any(axis=(1, 2))] = np.nan
    return rows


def build_features(recordings: list[Recording], settings: PipelineSettings) -> FeatureSet:
    """Extract the features of all recordings; incomplete windows are kept as NaN rows."""
    blocks, positions = [], []
    for index, recording in enumerate(recordings):
        rows = recording_features(recording, settings)
        blocks += [rows] if len(rows) else []
        positions += [
            (recording.subject_id, recording.activity_id, index, k * settings.step_s)
            for k in range(len(rows))
        ]
    names = feature_names(settings.band_edges_hz, settings.heart_rate_alignment is not None)
    return FeatureSet(
        X=pd.DataFrame(np.vstack(blocks), columns=names),
        windows=pd.DataFrame(positions, columns=["subject", "activity", "segment", "start_s"]),
    )
