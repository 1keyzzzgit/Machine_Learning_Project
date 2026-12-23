"""Comparative studies E1 to E7, all run on development subjects only."""

from __future__ import annotations

import json
import pickle
import time
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.data import (
    ACTIVITY_NAMES,
    IMU_LOCATIONS,
    load_heart_rate_stream,
    load_recordings,
    write_sample,
)
from src.evaluate import paired_differences, score_subject, summarise
from src.features import FeatureSet, PipelineSettings, build_features, recording_features
from src.model import MODEL_NAMES, build_model
from src.plots import draw_figures
from src.preprocessing import RAW_RATE_HZ, downsample, fill_gaps
from src.train import cross_validate, tune_per_fold


class Study:
    """Shared state of the experiments: data, reference settings and frozen parameters."""

    def __init__(self, config: dict):
        self.config = config
        self.options = config["experiments"]
        self.seed = config["seed"]
        self.n_jobs = config["n_jobs"]
        self.level = config["evaluation"]["confidence_level"]
        self.results_dir = Path(config["paths"]["results_dir"])
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.recordings = load_recordings(config, config["subjects"]["development"])
        self.reference = PipelineSettings.from_config(config)
        self._selected = None

    def features(self, recordings=None, **changes) -> FeatureSet:
        """Features of the development subjects under modified settings."""
        recordings = self.recordings if recordings is None else recordings
        return build_features(recordings, self.reference.with_changes(**changes))

    def without_anti_aliasing(self) -> dict:
        """Settings of naive decimation."""
        return self.reference.anti_aliasing | {"enabled": False}

    @property
    def selected(self) -> dict:
        """Hyperparameters frozen per outer fold by :func:`tune`."""
        if self._selected is None:
            path = self.results_dir / "selected_hyperparameters.json"
            stored = json.loads(path.read_text(encoding="utf-8"))
            self._selected = {
                name: {int(subject): params for subject, params in folds.items()}
                for name, folds in stored.items()
            }
        return self._selected

    def save(self, table: pd.DataFrame, name: str) -> None:
        """Write a result table as CSV."""
        table.to_csv(self.results_dir / f"{name}.csv", index=False)

    def compare(self, conditions: list[tuple], name: str, reference: str | None) -> pd.DataFrame:
        """Cross-validate conditions and save scores, summary and paired differences."""
        scores, predictions = cross_validate(conditions, self.selected, self.seed, self.n_jobs)
        self.save(scores, f"{name}_scores")
        self.save(summarise(scores, ["condition", "model"], self.level), f"{name}_summary")
        if reference is not None:
            self.save(paired_differences(scores, reference, self.level), f"{name}_differences")
        return predictions


def tune(study: Study) -> None:
    """Select hyperparameters once per outer fold on the reference configuration."""
    scores, selected = tune_per_fold(
        study.features(), study.config["model_grids"], study.seed, study.n_jobs
    )
    summary = scores.groupby(["model", "params"], sort=False)["macro_f1"].agg(["mean", "std"])
    study.save(summary.reset_index(), "tuning_summary")
    path = study.results_dir / "selected_hyperparameters.json"
    path.write_text(json.dumps(selected, indent=2), encoding="utf-8")


def add_artificial_gaps(recordings: list, duration_s: float, fraction: float, seed: int) -> list:
    """Blank whole IMUs for ``duration_s`` at random places of each segment."""
    generator = np.random.default_rng(seed)
    length = round(duration_s * RAW_RATE_HZ)
    damaged = []
    for recording in recordings:
        imu = recording.imu.copy()
        n_gaps = max(1, round(fraction * len(imu) / length))
        for index in range(len(IMU_LOCATIONS)):
            for start in generator.integers(1, len(imu) - length - 1, n_gaps):
                imu[start : start + length, 6 * index : 6 * index + 6] = np.nan
        damaged.append(replace(recording, imu=imu))
    return damaged


def reconstruction_errors(original: list, damaged: list, method: str, scale: np.ndarray) -> list:
    """Error on the removed samples, in units of each channel's standard deviation."""
    rows = []
    for source, target in zip(original, damaged):
        removed = np.isnan(target.imu) & ~np.isnan(source.imu)
        filled = fill_gaps(target.imu, method, np.inf)
        errors = ((filled - source.imu) / scale)[removed]
        rows.append(
            {
                "activity": ACTIVITY_NAMES[source.activity_id],
                "squared_error": (errors**2).sum(),
                "samples": removed.sum(),
            }
        )
    return rows


def run_missing_values(study: Study) -> None:
    """E1: imputation methods on natural gaps, then on artificial ones."""
    options = study.options["missing_values"]
    models = study.options["contrast_models"]
    methods = options["methods"]

    natural = {"deletion": study.features(imputation="none")}
    natural |= {method: study.features(imputation=method) for method in methods}
    study.compare(
        [(name, model, data, data) for name, data in natural.items() for model in models],
        "e1_natural_gaps",
        "linear",
    )
    # Training on complete windows only, while every test window gets an answer.
    study.compare(
        [
            (name, model, natural[name], natural["linear"])
            for name in ("linear", "deletion")
            for model in models
        ],
        "e1_deletion_in_training_only",
        "linear",
    )
    kept = natural["deletion"].X.notna().all(axis=1)
    coverage = kept.groupby(natural["deletion"].windows["activity"]).agg(["sum", "size"])
    coverage.index = [ACTIVITY_NAMES[activity] for activity in coverage.index]
    study.save(
        coverage.rename(columns={"sum": "complete", "size": "windows"}).reset_index(
            names="activity"
        ),
        "e1_deletion_coverage",
    )

    scale = np.nanstd(np.vstack([recording.imu for recording in study.recordings]), axis=0)
    conditions, errors = [], []
    for duration_s in options["artificial_gap_durations_s"]:
        damaged = add_artificial_gaps(
            study.recordings, duration_s, options["artificial_missing_fraction"], study.seed
        )
        for method in ["deletion", *methods]:
            imputation = "none" if method == "deletion" else method
            data = study.features(damaged, imputation=imputation, max_gap_s=np.inf)
            conditions += [(f"{method}_{duration_s:g}s", model, data, data) for model in models]
            if method != "deletion":
                errors += [
                    row | {"method": method, "gap_s": duration_s}
                    for row in reconstruction_errors(study.recordings, damaged, method, scale)
                ]
    conditions += [("no_artificial_gap", model, natural["linear"], natural["linear"]) for model in models]
    study.compare(conditions, "e1_artificial_gaps", "no_artificial_gap")
    totals = pd.DataFrame(errors).groupby(["method", "gap_s", "activity"], sort=False).sum()
    totals["nrmse"] = np.sqrt(totals["squared_error"] / totals["samples"])
    study.save(totals["nrmse"].reset_index(), "e1_reconstruction_by_activity")
    overall = totals.groupby(["method", "gap_s"], sort=False)[["squared_error", "samples"]].sum()
    overall["nrmse"] = np.sqrt(overall["squared_error"] / overall["samples"])
    study.save(overall["nrmse"].reset_index(), "e1_reconstruction")


def run_sampling_rate(study: Study) -> None:
    """E2: sampling rate, with and without the anti-aliasing filter."""
    rates = study.options["sampling_rates_hz"]
    conditions = []
    for rate_hz in rates:
        data = study.features(rate_hz=rate_hz)
        conditions += [(f"filtered_{rate_hz}hz", model, data, data) for model in MODEL_NAMES]
        if rate_hz == RAW_RATE_HZ:
            conditions.append((f"filtered_{rate_hz}hz", "majority", data, data))
            continue
        naive = study.features(rate_hz=rate_hz, anti_aliasing=study.without_anti_aliasing())
        conditions += [
            (f"naive_{rate_hz}hz", model, naive, naive)
            for model in study.options["contrast_models"]
        ]
    predictions = study.compare(conditions, "e2", f"filtered_{RAW_RATE_HZ}hz")
    predictions.to_csv(study.results_dir / "e2_predictions.csv.gz", index=False)

    scores = pd.read_csv(study.results_dir / "e2_scores.csv")
    differences = [
        paired_differences(
            scores[scores["condition"].isin([f"naive_{rate}hz", f"filtered_{rate}hz"])
                   & scores["model"].isin(study.options["contrast_models"])],
            f"filtered_{rate}hz",
            study.level,
        )
        for rate in rates
        if rate != RAW_RATE_HZ
    ]
    study.save(pd.concat(differences), "e2_naive_minus_filtered")
    study.save(aliased_power(study), "e2_aliased_power")


def aliased_power(study: Study) -> pd.DataFrame:
    """Share of the naively decimated variance that comes from above the new Nyquist."""
    rows = []
    for recording in study.recordings:
        imu = fill_gaps(recording.imu, "linear", np.inf)
        spectrum = np.abs(np.fft.rfft(imu - imu.mean(axis=0), axis=0)) ** 2
        frequency = np.fft.rfftfreq(len(imu), 1 / RAW_RATE_HZ)
        for index, location in enumerate(IMU_LOCATIONS):
            power = spectrum[:, 6 * index : 6 * index + 3].sum(axis=1)
            for rate_hz in study.options["sampling_rates_hz"]:
                rows.append(
                    {
                        "location": location,
                        "activity": ACTIVITY_NAMES[recording.activity_id],
                        "rate_hz": rate_hz,
                        "aliased_percent": 100 * power[frequency > rate_hz / 2].sum() / power.sum(),
                    }
                )
    keys = ["location", "activity", "rate_hz"]
    return pd.DataFrame(rows).groupby(keys, sort=False).mean().reset_index()


def run_heart_rate(study: Study) -> None:
    """E3: alignment of the heart rate and sensitivity to a clock offset."""
    options = study.options["heart_rate"]
    models = study.options["contrast_models"]
    no_heart_rate = study.features(heart_rate_alignment=None)
    aligned = {name: study.features(heart_rate_alignment=name) for name in options["alignments"]}
    data_sets = {"no_heart_rate": no_heart_rate} | aligned
    heart_rate_only = FeatureSet(
        aligned["last_known"].X[["heart_rate_mean"]], aligned["last_known"].windows
    )
    study.compare(
        [(name, model, data, data) for name, data in data_sets.items() for model in models]
        + [("heart_rate_only", "lda", heart_rate_only, heart_rate_only)],
        "e3_alignment",
        "last_known",
    )
    reference_values = aligned["window_statistics"].X["heart_rate_mean"]
    study.save(
        pd.DataFrame(
            [
                {
                    "alignment": name,
                    "mean_abs_difference_bpm": (data.X["heart_rate_mean"] - reference_values)
                    .abs()
                    .mean(),
                    "max_abs_difference_bpm": (data.X["heart_rate_mean"] - reference_values)
                    .abs()
                    .max(),
                }
                for name, data in aligned.items()
            ]
        ),
        "e3_feature_agreement",
    )

    # An offset crosses activity borders, so it needs the uninterrupted stream.
    streams = {s: load_heart_rate_stream(study.config, s) for s in study.config["subjects"]["development"]}
    shifted = {}
    for offset_s in options["offsets_s"]:
        recordings = []
        for recording in study.recordings:
            times, values = streams[recording.subject_id]
            # Holding the first value covers queries made before the first measure.
            times = np.concatenate([[-np.inf], times + offset_s])
            values = np.concatenate([values[:1], values])
            recordings.append(replace(recording, heart_rate_times=times, heart_rate=values))
        shifted[offset_s] = study.features(recordings)
    conditions = []
    for offset_s, data in shifted.items():
        conditions += [(f"train_and_test_{offset_s:+d}s", model, data, data) for model in models]
        conditions += [(f"test_only_{offset_s:+d}s", model, shifted[0], data) for model in models]
    study.compare(conditions, "e3_offset", "train_and_test_+0s")


def run_filtering(study: Study) -> None:
    """E4: noise filters, gravity separation, causality and link with anti-aliasing."""
    options = study.options["filtering"]
    models = study.options["contrast_models"]
    order = options["order"]

    def lowpass(cutoff_hz, zero_phase=True):
        return {
            "filter_spec": {
                "type": "lowpass", "cutoff_hz": cutoff_hz, "order": order, "zero_phase": zero_phase
            }
        }

    gravity_hz = options["gravity_cutoff_hz"]
    causal_hz = options["causal_cutoff_hz"]
    split = {"cutoff_hz": gravity_hz, "order": order}
    changes = {"no_filter": {}}
    changes |= {f"lowpass_{hz}hz": lowpass(hz) for hz in options["lowpass_cutoffs_hz"]}
    changes[f"lowpass_{causal_hz}hz_causal"] = lowpass(causal_hz, zero_phase=False)
    for kind in ("median", "moving_average"):
        for width_s in options["window_widths_s"]:
            changes[f"{kind}_{width_s:g}s"] = {"filter_spec": {"type": kind, "width_s": width_s}}
    changes["gravity_split"] = {"gravity_split": split | {"zero_phase": True}}
    changes["gravity_split_causal"] = {"gravity_split": split | {"zero_phase": False}}
    changes["highpass_gravity_removed"] = {"filter_spec": lowpass(gravity_hz)["filter_spec"] | {"type": "highpass"}}
    changes["lowpass_gravity_only"] = lowpass(gravity_hz)
    data_sets = {name: study.features(**change) for name, change in changes.items()}
    study.compare(
        [(name, model, data, data) for name, data in data_sets.items() for model in models],
        "e4",
        "no_filter",
    )

    # The anti-aliasing filter is applied without decimation, then the reverse.
    rate_hz = options["decomposition_rate_hz"]
    anti_aliasing = study.reference.anti_aliasing
    same_filter = {
        "type": "lowpass",
        "cutoff_hz": anti_aliasing["cutoff_fraction_of_nyquist"] * rate_hz / 2,
        "order": anti_aliasing["order"],
        "zero_phase": anti_aliasing["zero_phase"],
    }
    naive = study.without_anti_aliasing()
    decomposition = {
        "neither": data_sets["no_filter"],
        "filter_only": study.features(filter_spec=same_filter),
        "decimation_only": study.features(rate_hz=rate_hz, anti_aliasing=naive),
        "filter_and_decimation": study.features(rate_hz=rate_hz),
    }
    study.compare(
        [(name, model, data, data) for name, data in decomposition.items() for model in models],
        "e4_decomposition",
        "neither",
    )


def stack_feature_sets(parts: list[FeatureSet]) -> FeatureSet:
    """Concatenate feature sets that share the same columns."""
    return FeatureSet(
        pd.concat([part.X for part in parts], ignore_index=True),
        pd.concat([part.windows for part in parts], ignore_index=True),
    )


def run_rate_mismatch(study: Study) -> None:
    """E5: different training and test rates, and remedies."""
    rates = study.options["sampling_rates_hz"]
    models = study.options["rate_mismatch"]["models"]
    data = {rate: study.features(rate_hz=rate) for rate in rates}
    matrix = [
        (f"train_{a}hz_test_{b}hz", model, data[a], data[b])
        for a in rates
        for b in rates
        for model in models
    ]
    study.compare(matrix, "e5_matrix", None)

    all_rates = stack_feature_sets(list(data.values()))
    remedies = []
    for rate in rates[1:]:
        upsampled = study.features(rate_hz=rate, upsample_to_hz=RAW_RATE_HZ)
        other_rates = stack_feature_sets([data[r] for r in rates if r != rate])
        for model in models:
            remedies += [
                (f"no_remedy_{rate}hz", model, data[RAW_RATE_HZ], data[rate]),
                (f"upsample_test_{rate}hz", model, data[RAW_RATE_HZ], upsampled),
                (f"common_low_rate_{rate}hz", model, data[rate], data[rate]),
                (f"multi_rate_training_{rate}hz", model, all_rates, data[rate]),
                (f"multi_rate_unseen_{rate}hz", model, other_rates, data[rate]),
            ]
    study.compare(remedies, "e5_remedies", None)

    baseline = data[RAW_RATE_HZ].X
    shifts = [
        {
            "feature": feature,
            "rate_hz": rate,
            # Paired shift, in standard deviations of the feature at 100 Hz.
            "standardised_shift": (data[rate].X[feature] - baseline[feature]).mean()
            / baseline[feature].std(),
        }
        for rate in rates[1:]
        for feature in baseline
    ]
    study.save(pd.DataFrame(shifts), "e5_feature_shifts")


def activity_losses(scores: pd.DataFrame, reference_hz: int) -> pd.DataFrame:
    """Mean F1 loss of every activity at every filtered rate, against ``reference_hz``."""
    scores = scores[scores["condition"].str.startswith("filtered_")].copy()
    scores["rate_hz"] = scores["condition"].str.extract(r"_(\d+)hz").astype(int)
    f1_columns = [f"f1_{activity}" for activity in ACTIVITY_NAMES]
    means = scores.groupby(["model", "rate_hz"])[["macro_f1", *f1_columns]].mean()
    reference = means.xs(reference_hz, level="rate_hz")
    losses = reference.reindex(means.index, level="model") - means
    return losses.rename(columns={f"f1_{k}": name for k, name in ACTIVITY_NAMES.items()})


def minimum_rate(losses: pd.DataFrame, criterion: dict) -> pd.DataFrame:
    """Apply the criterion written in the configuration to every model."""
    activities = list(ACTIVITY_NAMES.values())
    table = pd.DataFrame(
        {
            "macro_f1_loss": losses["macro_f1"],
            "worst_activity": losses[activities].idxmax(axis=1),
            "worst_activity_loss": losses[activities].max(axis=1),
        }
    ).reset_index()
    table["passes"] = (table["macro_f1_loss"] <= criterion["max_mean_macro_f1_loss"]) & (
        table["worst_activity_loss"] <= criterion["max_activity_f1_loss"]
    )
    table = table.sort_values(["model", "rate_hz"], ascending=[True, False])
    if criterion["require_all_higher_rates"]:
        table["accepted"] = table.groupby("model")["passes"].cummin()
    else:
        table["accepted"] = table["passes"]
    return table


def median_time_ms(function, repeats: int) -> float:
    """Median wall-clock time of repeated calls, in milliseconds."""
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        durations.append(time.perf_counter() - start)
    return 1000 * float(np.median(durations))


@threadpool_limits.wrap(limits=1)
def run_cost(study: Study) -> None:
    """E6: minimum rate, data volume, computing time and model size.

    Times are measured on one thread of a PC. They rank the options and are not an
    estimate of energy on a wearable device.
    """
    options = study.options["cost"]
    repeats = options["timing_repeats"]
    scores = pd.read_csv(study.results_dir / "e2_scores.csv")
    losses = activity_losses(scores[scores["model"] != "majority"], RAW_RATE_HZ)
    study.save(losses.reset_index(), "e6_activity_losses")
    study.save(minimum_rate(losses, study.options["minimum_rate_criterion"]), "e6_criterion")

    source = study.recordings[0]
    n_window = round(study.reference.window_s * RAW_RATE_HZ)
    n_heart_rate = (source.heart_rate_times < source.times[n_window]).sum()
    one_window = replace(
        source,
        times=source.times[:n_window],
        imu=fill_gaps(source.imu, "linear", np.inf)[:n_window],
        heart_rate_times=source.heart_rate_times[:n_heart_rate],
        heart_rate=source.heart_rate[:n_heart_rate],
    )
    pipeline_rows, model_rows = [], []
    n_channels = source.imu.shape[1]
    for rate_hz in study.options["sampling_rates_hz"]:
        settings = study.reference.with_changes(rate_hz=rate_hz)
        native = settings.with_changes(anti_aliasing=study.without_anti_aliasing())
        bytes_per_s = (
            n_channels * options["bytes_per_imu_value"] * rate_hz
            + options["bytes_per_heart_rate_value"] * options["heart_rate_values_per_s"]
        )
        pipeline_rows.append(
            {
                "rate_hz": rate_hz,
                "bytes_per_s": bytes_per_s,
                "megabytes_per_day": bytes_per_s * 86400 / 1e6,
                "resampling_ms": median_time_ms(
                    lambda: downsample(one_window.imu, rate_hz, settings.anti_aliasing), repeats
                ),
                "features_ms": median_time_ms(
                    lambda: recording_features(one_window, native), repeats
                ),
            }
        )
        data = study.features(rate_hz=rate_hz)
        for name in MODEL_NAMES:
            # One representative parameter set: the choice of the first fold.
            params = next(iter(study.selected[name].values()))
            model = build_model(name, params, study.seed).fit(data.X, data.y)
            row = data.X.iloc[[0]]
            model_rows.append(
                {
                    "rate_hz": rate_hz,
                    "model": name,
                    "inference_ms": median_time_ms(lambda: model.predict(row), repeats),
                    "model_kilobytes": len(pickle.dumps(model)) / 1000,
                }
            )
    study.save(pd.DataFrame(pipeline_rows), "e6_pipeline_cost")
    study.save(pd.DataFrame(model_rows), "e6_model_cost")


def run_importance(study: Study) -> None:
    """Permutation importance on held-out subjects, per feature and per group."""
    data = study.features()
    generator = np.random.default_rng(study.seed)
    groups = {feature: [feature] for feature in data.X}
    for location in IMU_LOCATIONS:
        groups[f"group:{location}"] = [c for c in data.X if c.startswith(location)]
    groups["group:heart_rate"] = ["heart_rate_mean"]
    groups["group:acc_mean"] = [c for c in data.X if "_acc_mean_" in c]
    groups["group:acc_variation"] = [c for c in data.X if "_acc_std_" in c or "_acc_rms_" in c]
    groups["group:acc_rhythm"] = [c for c in data.X if "dominant" in c or "crossings" in c]
    groups["group:gyro"] = [c for c in data.X if "_gyro_" in c]

    rows = []
    for name in study.options["contrast_models"]:
        for subject in np.unique(data.subjects):
            is_train = data.subjects != subject
            params = study.selected[name][int(subject)]
            model = build_model(name, params, study.seed).fit(data.X[is_train], data.y[is_train])
            X, y = data.X[~is_train].reset_index(drop=True), data.y[~is_train]
            baseline = score_subject(y, model.predict(X))["macro_f1"]
            for group, columns in groups.items():
                for _ in range(study.options["permutation_repeats"]):
                    permuted = X.copy()
                    order = generator.permutation(len(X))
                    permuted[columns] = X[columns].to_numpy()[order]
                    score = score_subject(y, model.predict(permuted))["macro_f1"]
                    rows.append(
                        {"model": name, "subject": subject, "group": group, "loss": baseline - score}
                    )
    by_subject = pd.DataFrame(rows).groupby(["model", "group", "subject"])["loss"].mean()
    table = by_subject.groupby(["model", "group"]).agg(["mean", "std"]).reset_index()
    study.save(table.sort_values(["model", "mean"], ascending=[True, False]), "importance")


def run_clustering(study: Study) -> None:
    """E7: K-means on standardised features, labels used only to read the groups."""
    options = study.options["clustering"]
    for rate_hz in (RAW_RATE_HZ, study.config["final"]["sampling_rate_hz"]):
        data = study.features(rate_hz=rate_hz)
        X = StandardScaler().fit_transform(data.X)
        activities = pd.Series(data.y).map(ACTIVITY_NAMES)
        rows = []
        for k in options["k_values"]:
            model = KMeans(k, init="k-means++", n_init=options["n_init"], random_state=study.seed)
            labels = model.fit_predict(X)
            rows.append(
                {"k": k, "inertia": model.inertia_, "silhouette": silhouette_score(X, labels)}
            )
            table = pd.crosstab(activities.rename("activity"), pd.Series(labels, name="cluster"))
            rows[-1]["majority_share"] = table.max().sum() / len(X)
            table.to_csv(study.results_dir / f"e7_contingency_{rate_hz}hz_k{k}.csv")
        study.save(pd.DataFrame(rows), f"e7_selection_{rate_hz}hz")


def save_confusions(study: Study) -> None:
    """Pooled confusion matrices of the filtered conditions of E2."""
    predictions = pd.read_csv(study.results_dir / "e2_predictions.csv.gz")
    labels = list(ACTIVITY_NAMES)
    tables = []
    for (condition, model), group in predictions.groupby(["condition", "model"], sort=False):
        counts = confusion_matrix(group["y_true"], group["y_pred"], labels=labels)
        table = pd.DataFrame(counts, columns=ACTIVITY_NAMES.values())
        table.insert(0, "true_activity", list(ACTIVITY_NAMES.values()))
        table.insert(0, "model", model)
        table.insert(0, "condition", condition)
        tables.append(table)
    study.save(pd.concat(tables), "e2_confusions")


def evaluate_final_model(study: Study) -> None:
    """Single evaluation of the saved model on the subjects never used before."""
    artifact = joblib.load(study.config["paths"]["model_file"])
    recordings = load_recordings(study.config, study.config["subjects"]["test"])
    data = build_features(recordings, artifact["settings"])
    predictions = artifact["model"].predict(data.X)
    rows = []
    for subject in np.unique(data.subjects):
        is_subject = data.subjects == subject
        scores = score_subject(data.y[is_subject], predictions[is_subject])
        scores = {
            ACTIVITY_NAMES[int(key[3:])] if key[3:].isdigit() else key: value
            for key, value in scores.items()
        }
        rows.append({"subject": subject, "windows": is_subject.sum()} | scores)
    study.save(pd.DataFrame(rows), "final_test_scores")
    counts = confusion_matrix(data.y, predictions, labels=list(ACTIVITY_NAMES))
    names = list(ACTIVITY_NAMES.values())
    table = pd.DataFrame(counts, columns=names)
    table.insert(0, "true_activity", names)
    study.save(table, "final_test_confusion")


def diagnose_test_subjects(study: Study) -> None:
    """Describe how the test subjects differ from training; nothing is refitted."""
    artifact = joblib.load(study.config["paths"]["model_file"])
    settings = artifact["settings"]
    test_recordings = load_recordings(study.config, study.config["subjects"]["test"])
    data = stack_feature_sets(
        [build_features(study.recordings, settings), build_features(test_recordings, settings)]
    )
    keys = [data.windows["activity"].map(ACTIVITY_NAMES), data.windows["subject"]]
    means = data.X.groupby(keys).mean()
    study.save(means.reset_index(), "final_feature_means")

    subjects = means.index.get_level_values("subject")
    training = means[subjects.isin(study.config["subjects"]["development"])]
    training = training.groupby("activity").mean()
    scale = artifact["model"][0].scale_
    shifts = {
        f"subject_{subject}": (
            (means.xs(subject, level="subject") - training) / scale
        ).abs().mean()
        for subject in study.config["subjects"]["test"]
    }
    table = pd.DataFrame(shifts).rename_axis("feature").reset_index()
    study.save(table, "final_test_feature_shifts")


EXPERIMENTS = {
    "tune": tune,
    "e1": run_missing_values,
    "e2": run_sampling_rate,
    "confusions": save_confusions,
    "e3": run_heart_rate,
    "e4": run_filtering,
    "e5": run_rate_mismatch,
    "e6": run_cost,
    "importance": run_importance,
    "e7": run_clustering,
    "final_test": evaluate_final_model,
    "diagnosis": diagnose_test_subjects,
    "sample": lambda study: write_sample(study.config),
    "figures": lambda study: draw_figures(study.config, study.recordings),
}
