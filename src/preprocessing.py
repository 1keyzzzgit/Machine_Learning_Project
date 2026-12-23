"""Missing values, filtering, resampling and heart-rate alignment.

Every function works on one continuous segment, so nothing leaks between
activities. Signals are arrays of shape (samples, channels).
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import butter, resample_poly, sosfilt, sosfilt_zi, sosfiltfilt

RAW_RATE_HZ = 100


def find_gaps(is_missing: np.ndarray) -> list[tuple[int, int]]:
    """Return the (start, stop) bounds of every run of missing samples."""
    changes = np.diff(np.concatenate([[False], is_missing, [False]]).astype(int))
    return list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))


def fill_gaps(signal: np.ndarray, method: str, max_gap_s: float) -> np.ndarray:
    """Fill the gaps that last at most ``max_gap_s``; longer ones stay NaN.

    Args:
        signal: samples at 100 Hz, shape (samples, channels).
        method: ``none``, ``last_value``, ``linear``, ``pchip`` or ``spline``.
        max_gap_s: longest gap to fill, in seconds.

    A gap touching a segment border has one known side only, so the nearest
    known value is used there whatever the method.
    """
    if method == "none" or not np.isnan(signal).any():
        return signal.copy()

    filled = signal.copy()
    positions = np.arange(len(signal))
    for channel in range(signal.shape[1]):
        column = signal[:, channel]
        is_missing = np.isnan(column)
        if not is_missing.any() or is_missing.all():
            continue
        known, values = positions[~is_missing], column[~is_missing]
        if method == "last_value":
            source = np.searchsorted(known, positions, side="right") - 1
            estimate = values[np.maximum(source, 0)]
        elif method == "linear":
            estimate = np.interp(positions, known, values)
        elif method in ("pchip", "spline"):
            interpolator = PchipInterpolator if method == "pchip" else CubicSpline
            inside = np.clip(positions, known[0], known[-1])
            estimate = interpolator(known, values)(inside)
        else:
            raise ValueError(f"Unknown imputation method: {method}")
        for start, stop in find_gaps(is_missing):
            if (stop - start) / RAW_RATE_HZ <= max_gap_s:
                filled[start:stop, channel] = estimate[start:stop]
    return filled


def butterworth(
    signal: np.ndarray,
    cutoff_hz: float,
    order: int,
    kind: str = "lowpass",
    zero_phase: bool = True,
    rate_hz: float = RAW_RATE_HZ,
) -> np.ndarray:
    """Apply a Butterworth filter, forward-backward or causal.

    The causal version starts from the steady state of the first sample, which
    avoids a start-up transient caused by gravity.
    """
    if not 0 < cutoff_hz < rate_hz / 2:
        raise ValueError(f"Cutoff {cutoff_hz} Hz must lie below Nyquist ({rate_hz / 2} Hz)")
    sections = butter(order, cutoff_hz, btype=kind, fs=rate_hz, output="sos")
    if zero_phase:
        return sosfiltfilt(sections, signal, axis=0)
    initial = sosfilt_zi(sections)[:, :, None] * signal[0][None, None, :]
    return sosfilt(sections, signal, axis=0, zi=initial)[0]


def apply_filter(signal: np.ndarray, spec: dict | None) -> np.ndarray:
    """Apply one of the filters compared in E4 to a 100 Hz signal.

    Args:
        spec: ``None`` or a dict with ``type`` (``lowpass``, ``highpass``,
            ``median`` or ``moving_average``) and the settings of that filter.
    """
    if spec is None:
        return signal
    if spec["type"] in ("lowpass", "highpass"):
        return butterworth(
            signal, spec["cutoff_hz"], spec["order"], spec["type"], spec["zero_phase"]
        )
    size = round(spec["width_s"] * RAW_RATE_HZ)
    if spec["type"] == "median":
        return median_filter(signal, size=(size, 1), mode="nearest")
    if spec["type"] == "moving_average":
        return uniform_filter1d(signal, size=size, axis=0, mode="nearest")
    raise ValueError(f"Unknown filter: {spec['type']}")


def downsample(signal: np.ndarray, rate_hz: int, anti_aliasing: dict) -> np.ndarray:
    """Reduce a 100 Hz signal to ``rate_hz`` by keeping one sample in M.

    With ``anti_aliasing["enabled"]`` a low-pass filter first removes the
    content that decimation would fold below the new Nyquist frequency.
    """
    if RAW_RATE_HZ % rate_hz:
        raise ValueError(f"{rate_hz} Hz does not divide {RAW_RATE_HZ} Hz")
    factor = RAW_RATE_HZ // rate_hz
    if factor == 1:
        return signal
    if anti_aliasing["enabled"]:
        cutoff_hz = anti_aliasing["cutoff_fraction_of_nyquist"] * rate_hz / 2
        signal = butterworth(
            signal, cutoff_hz, anti_aliasing["order"], zero_phase=anti_aliasing["zero_phase"]
        )
    return signal[::factor]


def upsample(signal: np.ndarray, rate_hz: int, target_rate_hz: int) -> np.ndarray:
    """Band-limited interpolation to a multiple of ``rate_hz``; adds no information."""
    return resample_poly(signal, target_rate_hz // rate_hz, 1, axis=0, padtype="line")


def align_heart_rate(
    measure_times: np.ndarray, measures: np.ndarray, query_times: np.ndarray, method: str
) -> np.ndarray:
    """Express sparse heart-rate measures on the inertial time grid.

    ``last_known`` is causal: queries before the first measure return NaN.
    ``nearest`` and ``linear`` may use the next measure.
    """
    if method == "last_known":
        # The tolerance absorbs floating-point noise between equal timestamps.
        source = np.searchsorted(measure_times, query_times + 1e-6, side="right") - 1
        return np.where(source >= 0, measures[np.maximum(source, 0)], np.nan)
    if method == "nearest":
        middles = (measure_times[:-1] + measure_times[1:]) / 2
        return measures[np.searchsorted(middles, query_times)]
    if method == "linear":
        return np.interp(query_times, measure_times, measures)
    raise ValueError(f"Unknown heart-rate alignment: {method}")
