"""Figures of the report and slides, drawn from the tables in ``results/``."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import welch

from src.data import ACTIVITY_NAMES
from src.preprocessing import RAW_RATE_HZ, downsample, fill_gaps

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, OTHER = "#191919", "#666666", "#e4e4e4", "#b4b4b4"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
MODEL_LABELS = {
    "random_forest": "Random forest",
    "lda": "LDA",
    "logistic_regression": "Logistic regression",
    "knn": "KNN",
    "qda": "QDA",
    "decision_tree": "Decision tree",
    "adaboost": "AdaBoost",
}
HIGHLIGHTED = {"logistic_regression": BLUE, "random_forest": ORANGE, "lda": AQUA}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
    }
)


def label(activity: str) -> str:
    """Readable activity name."""
    return activity.replace("_", " ")


def show_grid(axis, direction: str = "y") -> None:
    """Draw recessive grid lines behind the data."""
    axis.grid(axis=direction, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def draw_aliasing(recordings: list, anti_aliasing: dict, rate_hz: int, path: Path) -> None:
    """Spectra before and after decimation, for a fast and a slow activity."""
    examples = [("cycling", "hand, cycling"), ("walking", "hand, walking")]
    ids = {name: key for key, name in ACTIVITY_NAMES.items()}
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for axis, (activity, title) in zip(axes, examples):
        source = next(r for r in recordings if r.activity_id == ids[activity])
        signal = fill_gaps(source.imu[:, :3], "linear", np.inf)
        versions = [
            ("Original, 100 Hz", signal, RAW_RATE_HZ, OTHER),
            ("Naive decimation", downsample(signal, rate_hz, anti_aliasing | {"enabled": False}), rate_hz, ORANGE),
            ("Filtered decimation", downsample(signal, rate_hz, anti_aliasing), rate_hz, BLUE),
        ]
        for name, values, rate, color in versions:
            frequency, density = welch(values, fs=rate, nperseg=5 * rate, axis=0)
            axis.semilogy(frequency[1:], density.sum(axis=1)[1:], color=color, label=name)
        axis.axvline(rate_hz / 2, color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)))
        axis.set(title=title.capitalize(), xlabel="Frequency (Hz)", xlim=(0, 50), ylim=(1e-4, 1e2))
        axis.text(rate_hz / 2 + 0.8, 40, f"new Nyquist, {rate_hz / 2:g} Hz", color=MUTED, fontsize=8)
        show_grid(axis)
    axes[0].set_ylabel("Acceleration PSD (m²/s⁴/Hz)")
    axes[1].legend(loc="upper right", bbox_to_anchor=(1.0, 0.86), fontsize=8)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def draw_trade_off(results_dir: Path, final_rate_hz: int, path: Path) -> None:
    """Macro-F1 against sampling rate, then against model size at the final rate."""
    summary = pd.read_csv(results_dir / "e2_summary.csv")
    summary = summary[summary["condition"].str.startswith("filtered") & (summary["model"] != "majority")].copy()
    summary["rate_hz"] = summary["condition"].str.extract(r"_(\d+)hz").astype(int)
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.0))

    ordered = [m for m in MODEL_LABELS if m not in HIGHLIGHTED] + list(HIGHLIGHTED)
    for model in ordered:
        group = summary[summary["model"] == model].sort_values("rate_hz")
        color = HIGHLIGHTED.get(model, OTHER)
        left.plot(
            group["rate_hz"], group["macro_f1"], color=color,
            linewidth=2 if model in HIGHLIGHTED else 1.2, marker="o" if model in HIGHLIGHTED else None,
            markersize=6, markeredgecolor="white",
            label=MODEL_LABELS[model] if model in HIGHLIGHTED else None,
        )
    left.plot([], [], color=OTHER, linewidth=1.2, label="KNN, QDA, AdaBoost, tree")
    left.plot([final_rate_hz] * 2, [0.62, 0.93], color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)))
    left.text(final_rate_hz * 1.06, 0.632, f"retained, {final_rate_hz} Hz", color=MUTED, fontsize=8)
    left.set_xscale("log")
    rates = sorted(summary["rate_hz"].unique())
    # 20 and 25 Hz are too close on a log axis to label both.
    left.set_xticks(rates, ["" if rate == 25 else rate for rate in rates])
    left.minorticks_off()
    left.set(title="Seven models, by sampling rate", xlabel="Sampling rate (Hz, log scale)",
             ylabel="Macro-F1 (mean of 6 subjects)", ylim=(0.62, 1.0))
    left.legend(fontsize=7.5, loc="upper left", ncols=2, columnspacing=1.0, handlelength=1.4)
    show_grid(left)

    cost = pd.read_csv(results_dir / "e6_model_cost.csv")
    table = cost[cost["rate_hz"] == final_rate_hz].merge(
        summary[summary["rate_hz"] == final_rate_hz], on="model"
    )
    for row in table.itertuples():
        right.scatter(row.model_kilobytes, row.macro_f1, s=60, zorder=3,
                      color=HIGHLIGHTED.get(row.model, OTHER), edgecolor="white")
        is_right_edge = row.model == "random_forest"
        is_retained = row.model == "logistic_regression"
        right.annotate(
            MODEL_LABELS[row.model].replace(" ", "\n" if is_retained else " "),
            (row.model_kilobytes, row.macro_f1),
            xytext=(4 if is_right_edge else -4 if is_retained else 0, -26 if is_retained else 8),
            textcoords="offset points",
            ha="right" if is_right_edge else "center" if row.model not in ("lda", "logistic_regression") else "left",
            fontsize=8,
        )
    right.set_xscale("log")
    right.set(title=f"Accuracy against model size, {final_rate_hz} Hz", xlabel="Model size (kB, log scale)",
              ylabel="Macro-F1", ylim=(0.62, 1.0), xlim=(6, 90000))
    show_grid(right)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def draw_rate_mismatch(results_dir: Path, models: list[str], path: Path) -> None:
    """Heatmaps of macro-F1 for every pair of training and test rates."""
    summary = pd.read_csv(results_dir / "e5_matrix_summary.csv")
    summary[["train", "test"]] = summary["condition"].str.extract(r"train_(\d+)hz_test_(\d+)hz").astype(int)
    figure, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.3), sharey=True)
    for axis, model in zip(axes, models):
        table = summary[summary["model"] == model].pivot(index="train", columns="test", values="macro_f1")
        axis.imshow(table, cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto", origin="lower")
        for (row, column), value in np.ndenumerate(table.to_numpy()):
            axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=8,
                      color="white" if value > 0.55 else INK)
        axis.set_xticks(range(len(table)), table.columns)
        axis.set_yticks(range(len(table)), table.index)
        axis.set_xticks(np.arange(-0.5, len(table)), minor=True)
        axis.set_yticks(np.arange(-0.5, len(table)), minor=True)
        axis.grid(which="minor", color="white", linewidth=1.5)
        axis.tick_params(which="both", length=0)
        axis.spines[:].set_visible(False)
        axis.set(title=MODEL_LABELS[model], xlabel="Test rate (Hz)")
    axes[0].set_ylabel("Training rate (Hz)")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def draw_remedies(results_dir: Path, model: str, path: Path) -> None:
    """Remedies against a rate mismatch, for one model trained at 100 Hz."""
    summary = pd.read_csv(results_dir / "e5_remedies_summary.csv")
    summary[["remedy", "rate"]] = summary["condition"].str.extract(r"(.+)_(\d+)hz")
    summary["rate"] = summary["rate"].astype(int)
    series = {
        "common_low_rate": ("Common rate", BLUE),
        "multi_rate_training": ("Multi-rate training", ORANGE),
        "no_remedy": ("No remedy", OTHER),
        "upsample_test": ("Upsampled test signal", AQUA),
    }
    figure, axis = plt.subplots(figsize=(5.4, 3.0))
    for remedy, (name, color) in series.items():
        group = summary[(summary["model"] == model) & (summary["remedy"] == remedy)].sort_values("rate")
        axis.plot(group["rate"], group["macro_f1"], color=color, label=name, marker="o",
                  markersize=6, markeredgecolor="white",
                  linestyle=(0, (4, 2)) if remedy == "upsample_test" else "-")
    axis.set_xscale("log")
    rates = sorted(summary["rate"].unique())
    axis.set_xticks(rates, rates)
    axis.minorticks_off()
    axis.set(title=f"{MODEL_LABELS[model]}, model trained at 100 Hz", ylabel="Macro-F1",
             xlabel="Test rate (Hz, log scale)", ylim=(0.4, 1.0))
    axis.legend(fontsize=8, loc="lower right")
    show_grid(axis)
    figure.savefig(path)
    plt.close(figure)


def draw_missing_values(results_dir: Path, path: Path) -> None:
    """Share of windows that survive deletion, per activity."""
    table = pd.read_csv(results_dir / "e1_deletion_coverage.csv")
    table["percent"] = 100 * table["complete"] / table["windows"]
    table = table.sort_values("percent")
    figure, axis = plt.subplots(figsize=(5.4, 3.2))
    axis.barh([label(a) for a in table["activity"]], table["percent"], color=BLUE, height=0.62)
    for row, value in enumerate(table["percent"]):
        axis.text(value + 1.2, row, f"{value:.0f} %", va="center", fontsize=8)
    axis.set(title="Windows kept when incomplete ones are deleted", xlabel="Complete windows (%)", xlim=(0, 100))
    axis.tick_params(axis="y", length=0)
    show_grid(axis, "x")
    figure.savefig(path)
    plt.close(figure)


def draw_test_subjects(results_dir: Path, path: Path) -> None:
    """Test F1 per activity, and the wrist posture that explains the gap."""
    scores = pd.read_csv(results_dir / "final_test_scores.csv").set_index("subject")
    means = pd.read_csv(results_dir / "final_feature_means.csv")
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.5), width_ratios=[1.25, 1])

    activities = list(ACTIVITY_NAMES.values())
    order = scores.loc[108, activities].sort_values(ascending=False).index
    rows = np.arange(len(order))
    colors = {105: BLUE, 108: ORANGE}
    left.hlines(rows, scores.loc[108, order], scores.loc[105, order], color=GRID, linewidth=2.5)
    for subject, color in colors.items():
        left.scatter(scores.loc[subject, order], rows, color=color, s=46, edgecolor="white",
                     zorder=3, label=f"Subject {subject}")
    left.set_yticks(rows, [label(a) for a in order])
    left.invert_yaxis()
    left.tick_params(axis="y", length=0)
    left.set(title="F1 on the two test subjects", xlabel="F1", xlim=(-0.04, 1.04))
    left.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 0.12))
    show_grid(left, "x")

    shown = ["sitting", "standing", "walking", "nordic_walking"]
    for position, activity in enumerate(shown):
        group = means[means["activity"] == activity].set_index("subject")["hand_acc_mean_y"]
        training = group.drop([105, 108])
        right.scatter([position] * len(training), training, color=OTHER, s=36, edgecolor="white",
                      label="Training subjects" if position == 0 else None)
        for subject, color in colors.items():
            right.scatter(position, group[subject], color=color, s=46, edgecolor="white", zorder=3)
    right.axhline(0, color=MUTED, linewidth=1)
    right.set_xticks(range(len(shown)), [label(a).replace(" ", "\n") for a in shown])
    right.set(title="Mean wrist acceleration, y axis", ylabel="m/s²", ylim=(-11, 13), xlim=(-0.5, 3.5))
    right.legend(fontsize=8, loc="upper left")
    show_grid(right)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def draw_clusters(results_dir: Path, rates_hz: list[int], k: int, path: Path) -> None:
    """Distribution of every activity over the K-means groups."""
    figure, axes = plt.subplots(1, len(rates_hz), figsize=(7.2, 3.3), sharey=True)
    for axis, rate_hz in zip(axes, rates_hz):
        table = pd.read_csv(results_dir / f"e7_contingency_{rate_hz}hz_k{k}.csv", index_col=0)
        table = table.loc[list(ACTIVITY_NAMES.values())]
        share = 100 * table.div(table.sum(axis=1), axis=0)
        # Groups follow the activity they mostly contain, to read a diagonal.
        share = share[share.columns[np.argsort(share.to_numpy().argmax(axis=0), kind="stable")]]
        axis.imshow(share, cmap=SEQUENTIAL, vmin=0, vmax=100, aspect="auto")
        for (row, column), value in np.ndenumerate(share.to_numpy()):
            if value >= 10:
                axis.text(column, row, f"{value:.0f}", ha="center", va="center", fontsize=7.5,
                          color="white" if value > 55 else INK)
        axis.set_yticks(range(len(share)), [label(a) for a in share.index])
        axis.set_xticks(range(k), range(1, k + 1))
        axis.tick_params(length=0)
        axis.spines[:].set_visible(False)
        axis.set(title=f"{rate_hz} Hz", xlabel="K-means group")
    figure.suptitle("Share of each activity in each group (%)", x=0.02, ha="left", fontsize=9, color=MUTED)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def draw_figures(config: dict, recordings: list) -> None:
    """Draw every figure into ``results/figures``."""
    results_dir = Path(config["paths"]["results_dir"])
    output_dir = results_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    final_rate_hz = config["final"]["sampling_rate_hz"]
    final_model = config["final"]["model"]
    draw_aliasing(
        recordings, config["reference"]["anti_aliasing"], final_rate_hz, output_dir / "aliasing.png"
    )
    draw_trade_off(results_dir, final_rate_hz, output_dir / "trade_off.png")
    draw_rate_mismatch(results_dir, [final_model, "random_forest"], output_dir / "rate_mismatch.png")
    draw_remedies(results_dir, final_model, output_dir / "remedies.png")
    draw_missing_values(results_dir, output_dir / "missing_values.png")
    draw_test_subjects(results_dir, output_dir / "test_subjects.png")
    draw_clusters(results_dir, [RAW_RATE_HZ, final_rate_hz], 12, output_dir / "clusters.png")
