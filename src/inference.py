"""Prediction on raw recordings with a saved model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data import ACTIVITY_NAMES, MAX_CLOCK_STEP_S, Segment, read_raw_file, to_recording
from src.features import feature_names, recording_features, window_starts
from src.preprocessing import RAW_RATE_HZ


def predict_file(artifact: dict, path: str | Path) -> pd.DataFrame:
    """Predict every window of a raw file.

    The recording is cut at clock jumps only: labels are read to display the
    truth and never influence the windows, as in real use.
    """
    frame = read_raw_file(path)
    settings = artifact["settings"]
    names = feature_names(settings.band_edges_hz, settings.heart_rate_alignment is not None)
    jumps = np.flatnonzero(np.diff(frame["timestamp"].to_numpy()) > MAX_CLOCK_STEP_S) + 1
    bounds = [0, *jumps, len(frame)]

    tables = []
    for start, stop in zip(bounds[:-1], bounds[1:]):
        part = frame.iloc[start:stop].reset_index(drop=True)
        rows = recording_features(to_recording(Segment(0, 0, part)), settings)
        if len(rows) == 0:
            continue
        starts_s = window_starts(len(part), settings.window_s, settings.step_s)
        is_complete = ~np.isnan(rows).any(axis=1)
        X = pd.DataFrame(rows[is_complete], columns=names)
        probabilities = artifact["model"].predict_proba(X)
        classes = artifact["model"].classes_[probabilities.argmax(axis=1)]
        tables.append(
            pd.DataFrame(
                {
                    "start_time_s": part["timestamp"].iloc[0] + starts_s[is_complete],
                    "predicted_activity": [artifact["class_names"][c] for c in classes],
                    "score": probabilities.max(axis=1),
                    "true_activity": [
                        window_label(part["activity_id"].to_numpy(), start_s, settings.window_s)
                        for start_s in starts_s[is_complete]
                    ],
                }
            )
        )
    if not tables:
        raise ValueError(f"{path} has no continuous stretch of {settings.window_s:g} s")
    return pd.concat(tables, ignore_index=True)


def window_label(activity: np.ndarray, start_s: float, window_s: float) -> str:
    """Name of the label shared by the whole window, or ``unknown``."""
    first = round(start_s * RAW_RATE_HZ)
    labels = np.unique(activity[first : first + round(window_s * RAW_RATE_HZ)])
    return ACTIVITY_NAMES.get(labels[0], "unknown") if len(labels) == 1 else "unknown"
