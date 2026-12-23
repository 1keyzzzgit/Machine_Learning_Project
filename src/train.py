"""Leave-one-subject-out fitting and subject-grouped hyperparameter search."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import LeaveOneGroupOut, ParameterGrid

from src.data import ACTIVITY_NAMES, load_recordings
from src.evaluate import score_subject
from src.features import FeatureSet, PipelineSettings, build_features
from src.model import build_model


def fit_predict(
    train: FeatureSet, test: FeatureSet, held_out: int, name: str, params: dict, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Train without ``held_out`` and predict that subject.

    Training skips incomplete windows. At test time they get the label -1, which
    counts as an error: the system gives no answer for them. The same holds for
    every window when no complete training window is left.
    """
    is_train = (train.subjects != held_out) & train.X.notna().all(axis=1).to_numpy()
    is_test = test.subjects == held_out
    X_test = test.X[is_test]
    is_complete = X_test.notna().all(axis=1).to_numpy()
    predictions = np.full(is_test.sum(), -1)
    if is_train.any() and is_complete.any():
        model = build_model(name, params, seed).fit(train.X[is_train], train.y[is_train])
        predictions[is_complete] = model.predict(X_test[is_complete])
    return test.y[is_test], predictions


def _score_candidate(features, outer_subject, inner_subject, name, params, seed) -> dict:
    is_outer_train = features.subjects != outer_subject
    outer_train = FeatureSet(features.X[is_outer_train], features.windows[is_outer_train])
    y_true, y_pred = fit_predict(outer_train, outer_train, inner_subject, name, params, seed)
    return {
        "model": name,
        "outer_subject": outer_subject,
        "inner_subject": inner_subject,
        "macro_f1": score_subject(y_true, y_pred)["macro_f1"],
    }


def tune_per_fold(
    features: FeatureSet, grids: dict, seed: int, n_jobs: int
) -> tuple[pd.DataFrame, dict]:
    """Choose hyperparameters separately inside each outer training set.

    Returns the inner scores of every candidate and the selected parameters,
    indexed as ``selected[model][outer_subject]``.
    """
    subjects = np.unique(features.subjects)
    candidates = {name: list(ParameterGrid(grid)) for name, grid in grids.items()}
    jobs = [
        (outer, inner, name, index)
        for name in grids
        for index in range(len(candidates[name]))
        for outer in subjects
        for inner in subjects
        if inner != outer
    ]
    results = Parallel(n_jobs=n_jobs)(
        delayed(_score_candidate)(features, outer, inner, name, candidates[name][index], seed)
        for outer, inner, name, index in jobs
    )
    scores = pd.DataFrame(results)
    scores["candidate"] = [index for *_, index in jobs]
    scores["params"] = [str(candidates[name][index]) for *_, name, index in jobs]

    means = scores.groupby(["model", "outer_subject", "candidate"])["macro_f1"].mean()
    selected = {
        name: {int(s): candidates[name][means.loc[name, s].idxmax()] for s in subjects}
        for name in grids
    }
    return scores, selected


def tune_on_all(features: FeatureSet, name: str, grid: dict, seed: int, n_jobs: int) -> dict:
    """Choose the parameters of the final model by leave-one-subject-out."""
    candidates = list(ParameterGrid(grid))
    splits = LeaveOneGroupOut().split(features.X, features.y, features.subjects)
    held_out = [features.subjects[test][0] for _, test in splits]

    def score(params, subject):
        y_true, y_pred = fit_predict(features, features, subject, name, params, seed)
        return score_subject(y_true, y_pred)["macro_f1"]

    results = Parallel(n_jobs=n_jobs)(
        delayed(score)(params, subject) for params in candidates for subject in held_out
    )
    means = np.reshape(results, (len(candidates), len(held_out))).mean(axis=1)
    return candidates[int(means.argmax())]


def cross_validate(
    conditions: list[tuple], selected: dict, seed: int, n_jobs: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate conditions by leave-one-subject-out with frozen hyperparameters.

    Args:
        conditions: tuples (condition name, model name, train set, test set).
        selected: parameters returned by :func:`tune_per_fold`.

    Returns the subject-level scores and the window-level predictions.
    """
    jobs = [
        (condition, name, train, test, int(subject))
        for condition, name, train, test in conditions
        for subject in np.unique(test.subjects)
    ]
    outputs = Parallel(n_jobs=n_jobs)(
        delayed(fit_predict)(
            train, test, subject, name, selected.get(name, {}).get(subject, {}), seed
        )
        for _, name, train, test, subject in jobs
    )
    scores, predictions = [], []
    for (condition, name, _, _, subject), (y_true, y_pred) in zip(jobs, outputs):
        key = {"condition": condition, "model": name, "subject": subject}
        scores.append(key | score_subject(y_true, y_pred))
        predictions.append(pd.DataFrame(key | {"y_true": y_true, "y_pred": y_pred}))
    return pd.DataFrame(scores), pd.concat(predictions, ignore_index=True)


def train_final_model(config: dict) -> dict:
    """Tune and fit the retained model on all development subjects, then save it.

    The saved dictionary holds everything inference needs: fitted pipeline,
    preprocessing settings (rate, window, filter), class names and parameters.
    """
    final = config["final"]
    settings = PipelineSettings.from_config(config).with_changes(rate_hz=final["sampling_rate_hz"])
    recordings = load_recordings(config, config["subjects"]["development"])
    features = build_features(recordings, settings)
    grid = config["model_grids"][final["model"]]
    params = tune_on_all(features, final["model"], grid, config["seed"], config["n_jobs"])
    artifact = {
        "model_name": final["model"],
        "params": params,
        "model": build_model(final["model"], params, config["seed"]).fit(features.X, features.y),
        "settings": settings,
        "class_names": ACTIVITY_NAMES,
        "training_subjects": config["subjects"]["development"],
    }
    model_path = Path(config["paths"]["model_file"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)
    return artifact
