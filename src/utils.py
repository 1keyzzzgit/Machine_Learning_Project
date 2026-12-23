"""Configuration loading and small numerical helpers shared across modules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from scipy import stats


def load_config(path: str | Path) -> dict:
    """Read the YAML configuration."""
    with open(path, encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def confidence_interval(values, level: float) -> tuple[float, float]:
    """Student interval for a mean, with one value per subject."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float("nan"), float("nan")
    half_width = stats.t.ppf((1 + level) / 2, len(values) - 1) * stats.sem(values)
    return values.mean() - half_width, values.mean() + half_width
