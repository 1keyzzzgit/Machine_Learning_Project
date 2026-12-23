"""Subject-level metrics and paired comparisons."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

from src.utils import confidence_interval


def score_subject(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Score one subject over the activities that this subject performed.

    An activity the subject never performed has no defined recall, so it is left
    out of the averages. Predicting it is still an error: it lowers the recall of
    the true activity.
    """
    performed = np.unique(y_true)
    per_class = f1_score(y_true, y_pred, labels=performed, average=None, zero_division=0)
    recalls = recall_score(y_true, y_pred, labels=performed, average=None, zero_division=0)
    scores = {"macro_f1": per_class.mean(), "balanced_accuracy": recalls.mean()}
    return scores | {f"f1_{label}": value for label, value in zip(performed, per_class)}


def summarise(scores: pd.DataFrame, by: list[str], level: float) -> pd.DataFrame:
    """Mean, between-subject standard deviation and interval of the macro-F1."""
    rows = []
    for key, group in scores.groupby(by, sort=False, dropna=False):
        low, high = confidence_interval(group["macro_f1"], level)
        rows.append(
            dict(zip(by, key))
            | {
                "macro_f1": group["macro_f1"].mean(),
                "std": group["macro_f1"].std(),
                "ci_low": low,
                "ci_high": high,
                "balanced_accuracy": group["balanced_accuracy"].mean(),
            }
        )
    return pd.DataFrame(rows)


def paired_differences(
    scores: pd.DataFrame, reference: str, level: float, column: str = "condition"
) -> pd.DataFrame:
    """Compare every condition with ``reference``, subject by subject and per model."""
    rows = []
    for model, group in scores.groupby("model", sort=False):
        table = group.pivot(index="subject", columns=column, values="macro_f1")
        for condition in group[column].unique():
            if condition == reference:
                continue
            difference = table[condition] - table[reference]
            low, high = confidence_interval(difference, level)
            rows.append(
                {
                    "model": model,
                    column: condition,
                    "reference": reference,
                    "mean_difference": difference.mean(),
                    "ci_low": low,
                    "ci_high": high,
                    "subjects_improved": int((difference > 0).sum()),
                    "subjects": len(difference),
                }
            )
    return pd.DataFrame(rows)
