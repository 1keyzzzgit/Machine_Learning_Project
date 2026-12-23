"""PAMAP2 download, reading and segmentation into continuous activity bouts."""

from __future__ import annotations

import gzip
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ACTIVITY_NAMES = {
    1: "lying",
    2: "sitting",
    3: "standing",
    4: "walking",
    5: "running",
    6: "cycling",
    7: "nordic_walking",
    12: "ascending_stairs",
    13: "descending_stairs",
    16: "vacuum_cleaning",
    17: "ironing",
    24: "rope_jumping",
}

# One and a half nominal steps: any lost row starts a new segment.
MAX_CLOCK_STEP_S = 0.015

SUBJECT_IDS = tuple(range(101, 110))
IMU_LOCATIONS = ("hand", "chest", "ankle")
_IMU_CHANNELS = (
    ["temperature"]
    + [f"acc16_{axis}" for axis in "xyz"]
    + [f"acc6_{axis}" for axis in "xyz"]
    + [f"gyro_{axis}" for axis in "xyz"]
    + [f"mag_{axis}" for axis in "xyz"]
    + [f"orientation_{index}" for index in range(4)]
)
RAW_COLUMNS = ["timestamp", "activity_id", "heart_rate"] + [
    f"{location}_{channel}" for location in IMU_LOCATIONS for channel in _IMU_CHANNELS
]


@dataclass(frozen=True)
class Segment:
    """Uninterrupted recording of one activity by one subject."""

    subject_id: int
    activity_id: int
    frame: pd.DataFrame


@dataclass(frozen=True)
class Recording:
    """Channels of one continuous segment kept by the pipeline, at 100 Hz.

    ``imu`` holds, for each location, acceleration x, y, z then angular rate x, y, z.
    """

    subject_id: int
    activity_id: int
    times: np.ndarray
    imu: np.ndarray
    heart_rate_times: np.ndarray
    heart_rate: np.ndarray


def download_dataset(url: str, raw_dir: Path) -> Path:
    """Download and extract PAMAP2 if needed; return the ``Protocol`` folder.

    The UCI archive wraps a second zip file that holds the actual recordings.
    """
    protocol_dir = raw_dir / "PAMAP2_Dataset" / "Protocol"
    if all((protocol_dir / f"subject{s}.dat").exists() for s in SUBJECT_IDS):
        return protocol_dir

    raw_dir.mkdir(parents=True, exist_ok=True)
    archive_path = raw_dir / "pamap2.zip"
    if not archive_path.exists():
        # A temporary name keeps an interrupted download from looking complete.
        partial_path = archive_path.with_suffix(".part")
        with urllib.request.urlopen(url) as response, partial_path.open("wb") as output:
            shutil.copyfileobj(response, output)
        partial_path.replace(archive_path)

    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(raw_dir)
    inner_archive = raw_dir / "PAMAP2_Dataset.zip"
    if inner_archive.exists():
        with zipfile.ZipFile(inner_archive) as archive:
            archive.extractall(raw_dir)
    if not protocol_dir.exists():
        raise FileNotFoundError(f"Protocol folder not found after extraction: {protocol_dir}")
    return protocol_dir


def read_raw_file(path: str | Path) -> pd.DataFrame:
    """Read a file in the 54-column PAMAP2 format, compressed or not."""
    frame = pd.read_csv(path, sep=" ", header=None)
    if frame.shape[1] != len(RAW_COLUMNS):
        raise ValueError(f"{path} has {frame.shape[1]} columns, expected {len(RAW_COLUMNS)}")
    frame.columns = RAW_COLUMNS
    frame["activity_id"] = frame["activity_id"].astype(int)
    return frame


def load_subject(protocol_dir: Path, subject_id: int) -> pd.DataFrame:
    """Read all raw columns of one subject, transitions included."""
    return read_raw_file(Path(protocol_dir) / f"subject{subject_id}.dat")


def split_segments(
    frame: pd.DataFrame, subject_id: int, max_time_step_s: float
) -> list[Segment]:
    """Split a recording wherever the activity changes or the clock jumps.

    Rows labelled as transitions (activity 0) are dropped after the cut points
    are located, so two bouts separated by a transition are never joined.
    """
    activity = frame["activity_id"].to_numpy()
    time_step = np.diff(frame["timestamp"].to_numpy())
    is_cut = (np.diff(activity) != 0) | (time_step > max_time_step_s)
    bounds = np.concatenate([[0], np.flatnonzero(is_cut) + 1, [len(frame)]])
    return [
        Segment(subject_id, int(activity[start]), frame.iloc[start:stop].reset_index(drop=True))
        for start, stop in zip(bounds[:-1], bounds[1:])
        if activity[start] in ACTIVITY_NAMES
    ]


def to_recording(segment: Segment) -> Recording:
    """Keep the 16 g accelerometer, the gyroscope and the valid heart-rate measures."""
    columns = [
        f"{location}_{sensor}_{axis}"
        for location in IMU_LOCATIONS
        for sensor in ("acc16", "gyro")
        for axis in "xyz"
    ]
    frame = segment.frame
    has_heart_rate = frame["heart_rate"].notna()
    return Recording(
        subject_id=segment.subject_id,
        activity_id=segment.activity_id,
        times=frame["timestamp"].to_numpy(),
        imu=frame[columns].to_numpy(),
        heart_rate_times=frame.loc[has_heart_rate, "timestamp"].to_numpy(),
        heart_rate=frame.loc[has_heart_rate, "heart_rate"].to_numpy(),
    )


def load_recordings(config: dict, subject_ids: list[int]) -> list[Recording]:
    """Return the segments long enough for one window, downloading data if needed."""
    protocol_dir = download_dataset(config["paths"]["dataset_url"], Path(config["paths"]["raw_dir"]))
    recordings = []
    for subject_id in subject_ids:
        frame = load_subject(protocol_dir, subject_id)
        for segment in split_segments(frame, subject_id, max_time_step_s=MAX_CLOCK_STEP_S):
            if len(segment.frame) >= config["reference"]["window_s"] * 100:
                recordings.append(to_recording(segment))
    return recordings


def load_heart_rate_stream(config: dict, subject_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Return every heart-rate measure of a subject, transitions included."""
    protocol_dir = download_dataset(config["paths"]["dataset_url"], Path(config["paths"]["raw_dir"]))
    frame = load_subject(protocol_dir, subject_id).dropna(subset=["heart_rate"])
    return frame["timestamp"].to_numpy(), frame["heart_rate"].to_numpy()


def write_sample(config: dict) -> Path:
    """Save a short raw excerpt of every activity of a test subject for ``test.py``."""
    options = config["sample"]
    protocol_dir = download_dataset(config["paths"]["dataset_url"], Path(config["paths"]["raw_dir"]))
    path = protocol_dir / f"subject{options['subject']}.dat"
    # Copying the text lines keeps the raw format, NaN included.
    lines = path.read_text().splitlines()
    activity = np.array([int(line.split(" ", 2)[1]) for line in lines])
    length = round(options["seconds_per_activity"] * 100)
    excerpt = []
    for activity_id in ACTIVITY_NAMES:
        rows = np.flatnonzero(activity == activity_id)
        # The middle of the longest bout avoids the start and the end of the activity.
        bout = max(np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1), key=len)
        start = bout[0] + (len(bout) - length) // 2
        excerpt.append((start, lines[start : start + length]))
    output = Path(options["file"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output, "wt", newline="\n") as stream:
        for _, block in sorted(excerpt, key=lambda item: item[0]):
            stream.write("\n".join(block) + "\n")
    return output
